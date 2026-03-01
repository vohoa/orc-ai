"""
OCR AI - Pattern 5: Hybrid VLM + PyMuPDF Cross-Check

Pipeline:
  Stage 1: PyMuPDF → extract exact table rows with word positions (fast, ~0.1s)
  Stage 2: qwen2.5vl:7b → extract table structure from images (slow, ~300s/page)
  Stage 3: Cross-check → correct VLM digit errors using PyMuPDF ground truth

Why hybrid? VLM gets structure right but misreads digits (7→1).
PyMuPDF reads text directly from PDF with exact positions — 100% accurate.
"""

import base64
import json
import re
from collections import defaultdict
from typing import Dict, Any, List, Set, Tuple

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.patterns.base import BasePattern


# ──────────────────────────────────────────────
# Prompt for VLM (template with {page_no} placeholder)
# ──────────────────────────────────────────────

VLM_PROMPT_TEMPLATE = """\
あなたは「日本語の見積書PDF/画像」に特化したOCR・表抽出AIです。
この画像はPDFの {page_no}ページ目 です。
この画像から、本文の重要項目と、すべての表を漏れなく抽出し、正規化してJSONで返してください。

--- 重要 ---
- 画像内にある表は、見える範囲を全て抽出（見積条件の小表、明細表を含む）。
- 文字化け・誤認識があっても、文脈から自然な日本語へ可能な範囲で補正する。
- 数値・記号（小数点、カンマ、括弧、単位、スラッシュ）は改変しない（例: 145.30 は "145.30" のまま）。
- 消費税別/税込など税区分は必ず抽出する。

--- 出力JSONスキーマ（JSONのみ返す） ---
{{
  "document_type": "見積書|単価見積|その他",
  "recipient_company": "宛先会社名（例: 三谷商事株式会社）",
  "recipient_code": "宛先の括弧内コード等（例: 006915）",
  "document_title": "書類タイトル（例: 5月単価見積（倉取））",
  "document_date": "YYYY-MM-DD（見つからない場合は空文字）",

  "supplier": {{
    "company_name": "発行元会社名（例: Aエネルギー株式会社）",
    "office": "部署/営業所（例: 中部営業所）",
    "contact_person": "担当者名（例: 久保田）",
    "phone": "携帯番号など（マスクされていても見えた通り）"
  }},

  "terms": {{
    "payment_terms": "決済条件",
    "bank_account": "振込先",
    "unit": "表記単位（例: 円／L）",
    "tax": "税区分（例: 消費税別）",
    "delivery": "納期・受渡場所の記載（例: 下記参照）",
    "notes": ["注意事項を箇条書きで全て"]
  }},

  "tables": [
    {{
      "table_name": "表の説明（例: 単価見積（倉取）_Page{page_no}_9号地・四日市）",
      "page": {page_no},
      "source_location": "表の位置説明（任意。上部/下部など）",
      "headers": ["出荷地","商品名","5/1-5/2","5/3-5/7","5/8-5/9"],
      "rows": [
        ["9号地","HG","145.30","145.30","141.20"]
      ]
    }}
  ],

  "extraction_quality": {{
    "uncertain_fields": [
      {{"field":"...", "reason":"判読困難/欠け/表の罫線重なり 等"}}
    ]
  }}
}}

--- 表抽出ルール ---
1) 表のヘッダー正規化:
- "見積期間" 行や "価格" が繰り返し出る場合は、最終的な列は「期間（例: 5/1-5/2）」に対応する値だけを残す。

2) 行の結合:
- 出荷地が空欄で次行に続く場合、直前の出荷地を継承して埋める。
- 商品名が "軽油（課税）" のように括弧付きの場合、そのまま保持する。

3) ★★★ 絶対に行を省略・結合しないこと ★★★:
- 同じ出荷地の下に HG, RG, 灯油, 軽油, 軽油（課税）, AF, LSA など複数の商品行がある場合、
  必ず全ての行を個別に出力すること。一つも省略してはならない。
- 特に AF と LSA は別商品である。絶対に片方を省略しないこと。
- 出力する行数は、画像内の表に見える行数と完全に一致しなければならない。

4) ★★ 数字の正確性 ★★:
- OCRでは "7" と "1" を間違えやすい。数字を読み取る際は特に注意すること。
- 例: "87.00" を "81.00" と読み間違えないよう、画像を慎重に確認すること。

5) 空セル: 値が無いセルは必ず ""（空文字）にする。

6) 期間列: 期間は必ずheadersに同じ順で入れる。

7) ページ番号: この画像は {page_no}ページ目。全てのtableの "page" は {page_no} にすること。

--- 最後に ---
- JSON以外は絶対に出力しない。
- 不明な値は推測で埋めず、"" にし、uncertain_fields に理由を書く。"""


# ──────────────────────────────────────────────
# Stage 1: PyMuPDF position-based text extraction
# ──────────────────────────────────────────────

def _extract_reference_rows_pymupdf(pdf_bytes: bytes) -> Dict[int, List[Dict]]:
    """
    Extract structured table rows from PDF using PyMuPDF word positions.
    
    Uses page.get_text("words") to get every word with its bounding box,
    then groups words into rows by Y-coordinate and columns by X-coordinate.
    
    Returns {page_no: list of {location, product, numbers}} for cross-checking.
    
    Advantages over pdfplumber:
    - No merged cells — every word is independent
    - Exact positions — can distinguish columns precisely
    - 100% accurate for text-based PDFs (no OCR involved)
    """
    import fitz

    ROW_TOLERANCE = 5     # Pixels: words within this Y-range → same row
    WORD_GAP_MERGE = 15   # Pixels: words within this X-gap → merge into one token
    
    # Column boundaries (X positions) — determined from prototype analysis:
    # Location: X < 200, Product: 200 ≤ X < 340, Col1: 340 ≤ X < 400
    # Col2: 400 ≤ X < 460, Col3: X ≥ 460
    COL_BOUNDARIES = [200, 340, 400, 460]

    rows_by_page: Dict[int, List[Dict]] = {}
    
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_no = page_idx + 1
        
        # Get all words: (x0, y0, x1, y1, "text", block_no, line_no, word_no)
        words = page.get_text("words")
        
        # Group words by Y coordinate
        rows_dict = defaultdict(list)
        for w in words:
            x0, y0, x1, y1, text, block_no, line_no, word_no = w
            y_mid = (y0 + y1) / 2
            row_key = round(y_mid / ROW_TOLERANCE) * ROW_TOLERANCE
            rows_dict[row_key].append({
                'x0': x0, 'x1': x1, 'text': text
            })
        
        # Process each row
        parsed_rows = []
        current_location = ""
        
        for y_key in sorted(rows_dict.keys()):
            row_words = sorted(rows_dict[y_key], key=lambda w: w['x0'])
            
            # Merge nearby words (e.g., "11" + "7.50" at close X → "117.50")
            merged_words = _merge_nearby_words(row_words, WORD_GAP_MERGE)
            
            # Assign words to columns based on X position
            columns = _assign_to_columns(merged_words, COL_BOUNDARIES)
            # columns: [location_text, product_text, col1, col2, col3]
            
            location_text = columns[0]
            product_text = columns[1]
            price_values = columns[2:]
            
            # Update current location if this row has one
            if location_text:
                current_location = location_text
            
            # Skip non-data rows (headers, empty)
            if not product_text:
                continue
            if product_text in ('商品名', '見積期間', '価格'):
                continue
            
            # Extract decimal numbers from price columns
            numbers = []
            for val in price_values:
                # Find all decimal numbers in the cell
                matches = re.findall(r'\d+\.\d+', val)
                numbers.extend(matches)
            
            # Validation: must have at least 2 valid price numbers
            # This filters out garbage rows (e.g., header text with stray decimals)
            valid_numbers = [n for n in numbers if _is_valid_price(n)]
            
            if len(valid_numbers) >= 2:
                parsed_rows.append({
                    'location': current_location,
                    'product': product_text,
                    'numbers': valid_numbers
                })
        
        rows_by_page[page_no] = parsed_rows
        print(f"[Pattern5/PyMuPDF] Page {page_no}: {len(parsed_rows)} product rows")
    
    doc.close()
    return rows_by_page


def _is_valid_price(value: str) -> bool:
    """Check if a decimal number looks like a valid fuel price (10-500 yen/L range)."""
    try:
        v = float(value)
        return 10.0 <= v <= 500.0
    except ValueError:
        return False


def _merge_nearby_words(
    words: List[Dict], gap_threshold: float
) -> List[Dict]:
    """
    Merge words that are very close together on the X-axis.
    
    Handles cases like "11" + "7.50" → "117.50" where PyMuPDF splits
    a single number into two words due to kerning/spacing.
    
    Only merges if:
    - Gap between words is < gap_threshold pixels
    - Result looks like a number (both parts are numeric)
    """
    if not words:
        return []
    
    merged = [dict(words[0])]  # Start with copy of first word
    
    for i in range(1, len(words)):
        prev = merged[-1]
        curr = words[i]
        gap = curr['x0'] - prev['x1']
        
        # Check if these should be merged
        if gap < gap_threshold:
            prev_text = prev['text']
            curr_text = curr['text']
            
            # Merge if: both numeric-ish AND result is a valid number
            # e.g., "11" + "7.50" → "117.50", "軽油" + "（課税）" → "軽油（課税）"
            combined = prev_text + curr_text
            
            # Check if it forms a valid decimal number
            if re.match(r'^\d+\.\d+$', combined):
                merged[-1] = {
                    'x0': prev['x0'],
                    'x1': curr['x1'],
                    'text': combined
                }
                continue
            
            # Check if it's a product name merge (e.g., "軽油" + "（課税）")
            if not re.match(r'^\d', prev_text) and not re.match(r'^\d', curr_text):
                merged[-1] = {
                    'x0': prev['x0'],
                    'x1': curr['x1'],
                    'text': combined
                }
                continue
        
        merged.append(dict(curr))
    
    return merged


def _assign_to_columns(
    words: List[Dict], boundaries: List[int]
) -> List[str]:
    """
    Assign words to columns based on their X position.
    
    boundaries = [200, 340, 400, 460]
    → Column 0: x < 200 (location)
    → Column 1: 200 ≤ x < 340 (product name)
    → Column 2: 340 ≤ x < 400 (price 1)
    → Column 3: 400 ≤ x < 460 (price 2)
    → Column 4: x ≥ 460 (price 3)
    """
    n_cols = len(boundaries) + 1
    columns = [''] * n_cols
    
    for w in words:
        x = w['x0']
        col = 0
        for i, boundary in enumerate(boundaries):
            if x >= boundary:
                col = i + 1
            else:
                break
        
        if columns[col]:
            columns[col] += ' ' + w['text']
        else:
            columns[col] = w['text']
    
    return columns


# ──────────────────────────────────────────────
# Stage 3: Cross-check & correct (row-level)
# ──────────────────────────────────────────────

def _cross_check_with_rows(
    vlm_result: Dict[str, Any],
    ref_rows_by_page: Dict[int, List[Dict]],
) -> List[Dict[str, str]]:
    """
    Cross-check VLM rows against PyMuPDF rows using product name matching.
    Corrects VLM digit errors in-place and returns list of corrections.
    
    PyMuPDF reads text directly from PDF → 100% accurate for text-based PDFs.
    When VLM and PyMuPDF disagree, PyMuPDF is always right.
    """
    corrections = []

    for table in vlm_result.get("tables", []):
        page_no = table.get("page", 1)
        ref_rows = ref_rows_by_page.get(page_no, [])

        if not ref_rows:
            continue

        for row_idx, vlm_row in enumerate(table.get("rows", [])):
            if len(vlm_row) < 3:
                continue

            vlm_location = vlm_row[0]
            vlm_product = vlm_row[1]
            vlm_numbers = vlm_row[2:]  # Price columns

            # Find matching PyMuPDF row by product name + location
            ref_match = _find_matching_ref_row(vlm_location, vlm_product, ref_rows)

            if not ref_match:
                continue

            ref_numbers = ref_match['numbers']

            # Compare number by number (positionally)
            for col_offset, vlm_val in enumerate(vlm_numbers):
                if not vlm_val or not re.match(r'^\d+\.\d+$', vlm_val):
                    continue

                if col_offset >= len(ref_numbers):
                    continue

                ref_val = ref_numbers[col_offset]

                if vlm_val == ref_val:
                    continue  # Match — no correction needed

                # Values differ! PyMuPDF is ground truth
                col_idx = col_offset + 2  # Offset by location + product columns
                correction = {
                    "page": page_no,
                    "row": row_idx,
                    "col": col_idx,
                    "location": vlm_location,
                    "product": vlm_product,
                    "vlm_value": vlm_val,
                    "corrected_to": ref_val,
                    "source": "pymupdf"
                }
                corrections.append(correction)
                vlm_row[col_idx] = ref_val
                print(f"[Pattern5/CrossCheck] CORRECTED: {vlm_location}/{vlm_product} "
                      f"col {col_idx}: {vlm_val} → {ref_val}")

    return corrections


def _find_matching_ref_row(
    vlm_location: str, vlm_product: str, ref_rows: List[Dict]
) -> Dict:
    """
    Find the PyMuPDF row matching the VLM row by (location, product).
    """
    # Exact match on product + location
    for ref in ref_rows:
        if ref['product'] == vlm_product and ref['location'] == vlm_location:
            return ref

    # Fallback: match by product only (if location differs)
    matches = [r for r in ref_rows if r['product'] == vlm_product]
    if len(matches) == 1:
        return matches[0]

    return {}


# ──────────────────────────────────────────────
# Stage 3b: Inject missing rows
# ──────────────────────────────────────────────

def _inject_missing_rows(
    vlm_result: Dict[str, Any],
    ref_rows_by_page: Dict[int, List[Dict]],
) -> List[Dict[str, str]]:
    """
    Detect rows present in PyMuPDF but missing from VLM, and inject them.
    
    VLM sometimes skips rows (e.g., 四日市/AF). PyMuPDF has the complete
    list of rows. This function finds missing ones and inserts them at
    the correct position.
    
    Returns list of injected row descriptions.
    """
    injections = []

    for table in vlm_result.get("tables", []):
        page_no = table.get("page", 1)
        ref_rows = ref_rows_by_page.get(page_no, [])
        vlm_rows = table.get("rows", [])

        if not ref_rows:
            continue

        # Build set of (location, product) that VLM already has
        vlm_keys = set()
        for row in vlm_rows:
            if len(row) >= 2:
                vlm_keys.add((row[0], row[1]))

        # Find missing rows
        missing = []
        for ref_idx, ref in enumerate(ref_rows):
            key = (ref['location'], ref['product'])
            if key not in vlm_keys:
                missing.append((ref_idx, ref))

        if not missing:
            continue

        # For each missing row, find the best insertion position
        # by looking at the surrounding ref rows and finding where
        # they appear in VLM
        for ref_idx, ref in missing:
            # Build the row data from PyMuPDF
            num_price_cols = 0
            if vlm_rows:
                num_price_cols = len(vlm_rows[0]) - 2  # Exclude location + product
            
            new_row = [ref['location'], ref['product']]
            for i in range(num_price_cols):
                if i < len(ref['numbers']):
                    new_row.append(ref['numbers'][i])
                else:
                    new_row.append('')

            # Find insertion position: look at the ref row BEFORE this one
            # and find where it is in VLM rows
            insert_pos = _find_insert_position(ref_idx, ref_rows, vlm_rows)
            
            vlm_rows.insert(insert_pos, new_row)
            
            injection = {
                "page": page_no,
                "position": insert_pos,
                "location": ref['location'],
                "product": ref['product'],
                "values": ref['numbers'],
                "source": "pymupdf"
            }
            injections.append(injection)
            print(f"[Pattern5/CrossCheck] INJECTED: {ref['location']}/{ref['product']} "
                  f"at position {insert_pos} with values {ref['numbers']}")

    return injections


def _find_insert_position(
    ref_idx: int,
    ref_rows: List[Dict],
    vlm_rows: List[List[str]]
) -> int:
    """
    Find the correct insertion position in VLM rows for a missing ref row.
    
    Strategy: Look at the ref rows before and after the missing one,
    find their positions in VLM, and insert between them.
    """
    # Look backwards for a ref row that exists in VLM
    for i in range(ref_idx - 1, -1, -1):
        prev_ref = ref_rows[i]
        for vlm_idx, vlm_row in enumerate(vlm_rows):
            if (len(vlm_row) >= 2 and 
                vlm_row[0] == prev_ref['location'] and 
                vlm_row[1] == prev_ref['product']):
                return vlm_idx + 1  # Insert after this row

    # Look forwards for a ref row that exists in VLM
    for i in range(ref_idx + 1, len(ref_rows)):
        next_ref = ref_rows[i]
        for vlm_idx, vlm_row in enumerate(vlm_rows):
            if (len(vlm_row) >= 2 and 
                vlm_row[0] == next_ref['location'] and 
                vlm_row[1] == next_ref['product']):
                return vlm_idx  # Insert before this row

    # Fallback: append at end
    return len(vlm_rows)


# ──────────────────────────────────────────────
# PDF → Images helper
# ──────────────────────────────────────────────

def _pdf_to_images(pdf_bytes: bytes, dpi: int = 400) -> List[bytes]:
    """Convert PDF bytes to list of PNG image bytes, one per page."""
    import fitz

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []

    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)
        img_bytes = pix.tobytes("png")
        images.append(img_bytes)

    doc.close()
    return images


# ──────────────────────────────────────────────
# JSON extraction from VLM response
# ──────────────────────────────────────────────

def _extract_json_from_response(response_text: str) -> Dict[str, Any]:
    """Extract JSON from VLM response, handling markdown code blocks."""
    if not response_text:
        return {}

    text = response_text.strip()

    # Remove markdown code block if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {}


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class Pattern5(BasePattern):
    """
    Pattern 5: Hybrid VLM + PyMuPDF cross-check.

    Pipeline:
      Stage 1: PyMuPDF → exact table rows with word positions (fast)
      Stage 2: qwen2.5vl:7b → table structure from images (slow)
      Stage 3: Cross-check → correct VLM digit errors using PyMuPDF
    """

    name = "pattern5"
    description = "Hybrid VLM+PyMuPDF extraction (VLM structure + PyMuPDF number correction)"
    needs_raw_pdf = True

    def can_handle(self, pages_markdown: list) -> bool:
        return False

    def extract(self, pages_markdown: list) -> Dict[str, Any]:
        return {"supplier": None, "tables": [], "page_results": []}

    async def extract_from_pdf_async(
        self,
        pdf_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        Hybrid pipeline:
          1. PyMuPDF → extract reference rows (fast)
          2. VLM → extract structure (slow)
          3. Cross-check → correct digit errors
        """
        print("[Pattern5] Starting HYBRID extraction (PyMuPDF + VLM)...")

        # ── Stage 1: PyMuPDF reference extraction ──
        print("[Pattern5] Stage 1: Extracting reference rows via PyMuPDF...")
        try:
            ref_rows_by_page = _extract_reference_rows_pymupdf(pdf_bytes)
        except Exception as e:
            print(f"[Pattern5] PyMuPDF extraction failed: {e}")
            ref_rows_by_page = {}

        # ── Stage 2: VLM structure extraction ──
        print("[Pattern5] Stage 2: Extracting structure via VLM...")

        try:
            dpi = settings.pdf_dpi
            images = _pdf_to_images(pdf_bytes, dpi=dpi)
            print(f"[Pattern5] Converted PDF to {len(images)} images at {dpi} DPI")
        except Exception as e:
            print(f"[Pattern5] PDF to image conversion failed: {e}")
            return {
                "supplier": None,
                "document_date": None,
                "tables": [],
                "page_results": [{
                    "page": 1,
                    "success": False,
                    "error": f"PDF conversion failed: {str(e)}",
                    "method": "hybrid",
                    "pattern": self.name
                }]
            }

        model = settings.model_qwen_vl
        all_tables = []
        supplier = None
        document_date = None
        page_results = []

        for page_no, img_bytes in enumerate(images, start=1):
            print(f"[Pattern5] VLM processing page {page_no}/{len(images)} with {model}...")

            try:
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                page_prompt = VLM_PROMPT_TEMPLATE.format(page_no=page_no)

                response = await ollama_client.generate_with_image(
                    model=model,
                    prompt=page_prompt,
                    image_base64=img_b64,
                    stream=True,
                )

                if not response:
                    print(f"[Pattern5] Page {page_no}: VLM returned empty response")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "VLM returned empty response",
                        "method": "hybrid",
                        "pattern": self.name
                    })
                    continue

                parsed = _extract_json_from_response(response)

                if not parsed:
                    print(f"[Pattern5] Page {page_no}: Could not parse JSON")
                    print(f"[Pattern5] Raw response: {response[:500]}")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "Could not parse JSON",
                        "raw_response": response[:1000],
                        "method": "hybrid",
                        "pattern": self.name
                    })
                    continue

                if not supplier and parsed.get("supplier"):
                    supplier = parsed["supplier"]
                if not document_date and parsed.get("document_date"):
                    document_date = parsed["document_date"]

                page_tables = parsed.get("tables", [])
                all_tables.extend(page_tables)

                total_rows = sum(len(t.get("rows", [])) for t in page_tables)
                print(f"[Pattern5] Page {page_no}: {len(page_tables)} tables, "
                      f"{total_rows} rows (before cross-check)")

                page_results.append({
                    "page": page_no,
                    "success": True,
                    "tables_count": len(page_tables),
                    "rows_count": total_rows,
                    "method": "hybrid",
                    "pattern": self.name
                })

            except Exception as e:
                print(f"[Pattern5] Page {page_no}: Error: {e}")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "error": str(e),
                    "method": "hybrid",
                    "pattern": self.name
                })

        # ── Stage 3: Cross-check VLM against PyMuPDF ──
        print("[Pattern5] Stage 3: Cross-checking numbers...")
        
        result = {
            "supplier": supplier,
            "document_date": document_date,
            "tables": all_tables,
            "page_results": page_results
        }

        if ref_rows_by_page:
            # Stage 3a: Correct digit errors
            corrections = _cross_check_with_rows(result, ref_rows_by_page)
            if corrections:
                print(f"[Pattern5] Stage 3a: Applied {len(corrections)} number corrections")
                result["corrections"] = corrections
            else:
                print("[Pattern5] Stage 3a: No number corrections needed")

            # Stage 3b: Inject missing rows
            injections = _inject_missing_rows(result, ref_rows_by_page)
            if injections:
                print(f"[Pattern5] Stage 3b: Injected {len(injections)} missing rows")
                result["injections"] = injections
            else:
                print("[Pattern5] Stage 3b: No missing rows detected")
        else:
            print("[Pattern5] Skipping cross-check (no PyMuPDF data)")

        total_tables = len(all_tables)
        total_rows = sum(len(t.get("rows", [])) for t in all_tables)
        print(f"[Pattern5] Done: {total_tables} tables, {total_rows} rows, "
              f"supplier={supplier}, date={document_date}")

        return result
