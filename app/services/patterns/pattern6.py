"""
OCR AI - Pattern 6: Hybrid VLM + PyMuPDF Cross-Check

Pipeline:
  Stage 1: PyMuPDF → extract table rows with word positions (ground truth)
  Stage 2: qwen2.5vl:7b → extract table structure from images
  Stage 3: Cross-check → correct supplier, headers, numbers, fill locations

Features:
  - PyMuPDF detects 出荷基地/油種 structure + prices
  - VLM prompt distinguishes supplier vs recipient
  - Truncated JSON recovery
  - Quality-gated cross-checking (skip for scanned PDFs)
  - Hyphen normalization & row/header mismatch fix
"""

import base64
import json
import re
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.patterns.base import BasePattern

# ──────────────────────────────────────────────
# VLM Prompt (concise, supplier-aware)
# ──────────────────────────────────────────────

VLM_PROMPT = """あなたはOCRと表データ抽出の専門AIです。
この画像を分析して、すべてのテーブルデータを抽出してください。

重要な区別:
- supplier = 見積書を**発行した会社**（右上に記載、押印あり）
- recipient = 見積書の**宛先**（「御中」「様」が付く、ページ上部に記載）
- この2つを絶対に混同しないでください

以下のJSON形式で返してください:

{
  "supplier": "発行元の会社名",
  "document_date": "YYYY-MM-DD",
  "tables": [
    {
      "table_name": "テーブルの説明",
      "headers": ["列1", "列2", "列3"],
      "rows": [
        ["値1", "値2", "値3"]
      ]
    }
  ]
}

ルール:
- 数値は文字列のまま（例 "86.8"）
- "-" は空文字 "" に変換
- 空欄も ""
- 令和→西暦変換（令和7年=2025年 → "2025-MM-DD"）
- 行を省略・結合しない。全行を個別に出力
- 出荷基地が前行と同じでも空文字 "" にして省略して良い
- ヘッダー名は画像に書かれた通りに忠実に
- JSONのみ返してください。説明は不要です"""


# ──────────────────────────────────────────────
# Stage 1: PyMuPDF text extraction (ground truth)
# ──────────────────────────────────────────────

MIN_VALID_PRICES_FOR_CROSSCHECK = 6


def _extract_pymupdf_data(
    pdf_bytes: bytes,
) -> Tuple[Dict[int, List[Dict]], List[str], Optional[str], bool]:
    """
    Extract structured data from PDF using PyMuPDF.

    Returns:
      (rows_by_page, pymupdf_headers, supplier_name, is_reliable)
    """
    import fitz

    ROW_TOLERANCE = 5
    WORD_GAP_MERGE = 15

    rows_by_page: Dict[int, List[Dict]] = {}
    all_text_lines: List[str] = []
    total_valid_prices = 0
    supplier_name = None
    header_texts: List[str] = []

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_no = page_idx + 1

        # Full text for supplier detection
        page_text = page.get_text("text")
        all_text_lines.extend(page_text.split("\n"))

        words = page.get_text("words")

        # Group words by Y coordinate
        rows_dict = defaultdict(list)
        for w in words:
            x0, y0, x1, y1, text, block_no, line_no, word_no = w
            y_mid = (y0 + y1) / 2
            row_key = round(y_mid / ROW_TOLERANCE) * ROW_TOLERANCE
            rows_dict[row_key].append({
                'x0': x0, 'x1': x1, 'y0': y0, 'y1': y1, 'text': text
            })

        # Process each row — two passes
        # Pass 1: Identify location labels and data rows separately
        data_rows_raw = []  # (y_key, product, numbers)
        location_labels = []  # (y_key, location_text)

        for y_key in sorted(rows_dict.keys()):
            row_words = sorted(rows_dict[y_key], key=lambda w: w['x0'])
            merged_words = _merge_nearby_words(row_words, WORD_GAP_MERGE)

            row_texts = [w['text'] for w in merged_words]

            # Detect header row
            if not header_texts and _is_header_row(row_texts):
                header_texts = row_texts
                print(f"[Pattern6/PyMuPDF] Detected headers: {header_texts}")
                continue

            numbers = []
            product_text = ""
            location_text = ""

            # Known oil type names (fullwidth and halfwidth variants)
            oil_types = {'灯油', '灯\u3000油', '軽油', '軽\u3000油', 'A重油', 'Ａ重油',
                         'LSA重油', 'ＬＳＡ重油', 'LSA', 'ＬＳＡ',
                         'ハイオク', 'レギュラー', 'ガソリン'}

            for w in merged_words:
                x = w['x0']
                text = w['text']

                match = re.search(r'\d+\.\d+', text)
                if match:
                    val = match.group()
                    if _is_valid_price(val):
                        numbers.append(val)
                elif x < 200:
                    # Classify as oil type (product) or location
                    is_oil = text in oil_types or any(ot in text for ot in oil_types)
                    if is_oil:
                        product_text = text
                    elif not location_text:
                        location_text = text
                    elif not product_text:
                        product_text = text

            if len(numbers) >= 2:
                total_valid_prices += len(numbers)
                data_rows_raw.append({
                    'y_key': y_key,
                    'product': product_text,
                    'location_on_row': location_text,  # location text on same row
                    'numbers': numbers
                })
            elif len(numbers) == 0 and location_text and not product_text:
                # Location-only label row
                location_labels.append((y_key, location_text))

        # Pass 2: Assign locations to rows
        # Strategy: each location label covers the rows closest to it
        parsed_rows = []
        
        if location_labels:
            # Assign each data row to nearest location label based on Y distance
            for dr in data_rows_raw:
                # Check for inline location first
                if dr['location_on_row']:
                    location = dr['location_on_row']
                else:
                    # Find nearest location label
                    nearest_loc = min(location_labels, 
                                      key=lambda ll: abs(ll[0] - dr['y_key']))
                    location = nearest_loc[1]
                
                parsed_rows.append({
                    'location': location,
                    'product': dr['product'],
                    'numbers': dr['numbers']
                })
        else:
            # No separate location labels — use inline location with carry-forward
            current_location = ""
            for dr in data_rows_raw:
                if dr['location_on_row']:
                    current_location = dr['location_on_row']
                parsed_rows.append({
                    'location': current_location,
                    'product': dr['product'],
                    'numbers': dr['numbers']
                })

        rows_by_page[page_no] = parsed_rows
        print(f"[Pattern6/PyMuPDF] Page {page_no}: {len(parsed_rows)} product rows, "
              f"{total_valid_prices} valid prices")

    doc.close()

    # Detect supplier
    supplier_name = _detect_supplier_from_text(all_text_lines)

    is_reliable = total_valid_prices >= MIN_VALID_PRICES_FOR_CROSSCHECK
    if not is_reliable:
        print(f"[Pattern6/PyMuPDF] ⚠ Text quality too low ({total_valid_prices} valid prices). "
              "Cross-check will be skipped.")
    else:
        print(f"[Pattern6/PyMuPDF] ✓ Text quality OK ({total_valid_prices} valid prices). "
              "Cross-check enabled.")

    if supplier_name:
        print(f"[Pattern6/PyMuPDF] Detected supplier: {supplier_name}")

    return rows_by_page, header_texts, supplier_name, is_reliable


def _detect_supplier_from_text(lines: List[str]) -> Optional[str]:
    """
    Detect supplier company name from text lines.
    Supplier = the company that ISSUED the document (not the recipient).
    Recipient usually has 御中/様 suffix, supplier does not.
    """
    company_patterns = [
        r'(.+(?:株式会社|有限会社))',
        r'((?:株式会社|有限会社).+)',
    ]

    all_companies = []

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        for pattern in company_patterns:
            match = re.search(pattern, line)
            if match:
                name = match.group(1).strip()
                if len(name) < 4:
                    continue

                is_recipient = False
                if "御中" in line or "様" in line:
                    is_recipient = True
                elif i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if "御中" in next_line or "様" in next_line:
                        is_recipient = True

                all_companies.append({
                    'name': name.replace("御中", "").replace("様", "").strip(),
                    'is_recipient': is_recipient,
                    'line_idx': i
                })

    # Supplier = company NOT the recipient
    suppliers = [c for c in all_companies if not c['is_recipient']]
    if suppliers:
        return suppliers[0]['name']

    # Don't return recipient as fallback — let VLM handle it
    return None


def _is_header_row(row_texts: List[str]) -> bool:
    """Check if a row of PyMuPDF words looks like a table header row."""
    known_headers = {'出荷基地', '油種', '灯油', '軽油', 'A重油', 'LSA重油', 'LSA',
                     '出荷地', '期間', '摘要', '備考', 'HG', 'RG', 'KR', 'GO', 'AFO'}
    matches = sum(1 for t in row_texts if t in known_headers)
    return matches >= 2


def _is_valid_price(value: str) -> bool:
    """Check if a decimal number looks like a valid fuel price (10-500 yen/L)."""
    try:
        v = float(value)
        return 10.0 <= v <= 500.0
    except ValueError:
        return False


def _merge_nearby_words(
    words: List[Dict], gap_threshold: float
) -> List[Dict]:
    """Merge words close on X-axis."""
    if not words:
        return []

    merged = [words[0].copy()]

    for w in words[1:]:
        prev = merged[-1]
        gap = w['x0'] - prev['x1']

        if gap <= gap_threshold:
            prev['text'] += w['text']
            prev['x1'] = w['x1']
            prev['y1'] = max(prev['y1'], w['y1'])
        else:
            merged.append(w.copy())

    return merged


# ──────────────────────────────────────────────
# Stage 3: Cross-check & correct
# ──────────────────────────────────────────────

def _rebuild_table_from_pymupdf(
    vlm_result: Dict[str, Any],
    ref_rows_by_page: Dict[int, List[Dict]],
) -> Dict[str, Any]:
    """
    When VLM output is unreliable, rebuild table rows using PyMuPDF data
    while keeping VLM's headers and metadata.
    Uses positional matching: match VLM data rows to PyMuPDF rows in order.
    """
    corrections = {"number_corrections": [], "location_corrections": [],
                    "row_rebuilds": [], "rows_removed": []}
    
    for table in vlm_result.get("tables", []):
        page_no = table.get("page", 1)
        ref_rows = ref_rows_by_page.get(page_no, [])
        vlm_rows = table.get("rows", [])
        headers = table.get("headers", [])
        
        if not ref_rows:
            continue
        
        num_cols = len(headers) if headers else 8
        
        # Filter VLM rows: separate data rows from empty rows
        vlm_data_rows = []
        vlm_empty_indices = []
        for i, row in enumerate(vlm_rows):
            has_data = any(val and val.strip() for val in row)
            if has_data:
                vlm_data_rows.append((i, row))
            else:
                vlm_empty_indices.append(i)
        
        # Positional matching: align VLM data rows with PyMuPDF rows
        new_rows = []
        ref_idx = 0
        vlm_data_idx = 0
        
        while ref_idx < len(ref_rows):
            ref = ref_rows[ref_idx]
            location = ref.get('location', '')
            product = ref.get('product', '')
            ref_numbers = ref.get('numbers', [])
            
            # Build the corrected row
            corrected_row = [location, product]
            for i in range(num_cols - 2):
                if i < len(ref_numbers):
                    corrected_row.append(ref_numbers[i])
                else:
                    corrected_row.append('')
            
            # Check if VLM had a matching row at this position
            if vlm_data_idx < len(vlm_data_rows):
                orig_idx, vlm_row = vlm_data_rows[vlm_data_idx]
                
                # Check how many numbers differ
                vlm_nums = [v for v in vlm_row if v and re.match(r'^\d+\.?\d*$', v)]
                diff_count = 0
                for j, rn in enumerate(ref_numbers):
                    if j < len(vlm_nums) and vlm_nums[j] != rn:
                        diff_count += 1
                    elif j >= len(vlm_nums):
                        diff_count += 1
                
                if diff_count > 0:
                    corrections["number_corrections"].append({
                        "row": ref_idx, "diffs": diff_count,
                        "vlm_nums": vlm_nums[:6], 
                        "ref_nums": ref_numbers[:6]
                    })
                    print(f"[Pattern6/CrossCheck] ROW {ref_idx} ({product}): "
                          f"{diff_count} numbers corrected via PyMuPDF")
                
                vlm_data_idx += 1
            else:
                corrections["row_rebuilds"].append({
                    "row": ref_idx, "product": product, "location": location
                })
                print(f"[Pattern6/CrossCheck] ROW {ref_idx} REBUILT: "
                      f"{location} {product} (VLM missing)")
            
            new_rows.append(corrected_row)
            ref_idx += 1
        
        # Remove empty rows from output
        for idx in vlm_empty_indices:
            corrections["rows_removed"].append({"original_index": idx})
        
        table["rows"] = new_rows
        print(f"[Pattern6/CrossCheck] Rebuilding complete: {len(new_rows)} rows "
              f"(was {len(vlm_rows)} from VLM)")
    
    return corrections


def _cross_check_headers(
    vlm_result: Dict[str, Any],
    pymupdf_headers: List[str],
) -> List[Dict[str, str]]:
    """Cross-check VLM headers against PyMuPDF-detected headers."""
    if not pymupdf_headers:
        return []

    # Validate PyMuPDF headers - skip if garbled
    known_headers = {'出荷基地', '油種', '灯油', '軽油', 'A重油', 'LSA重油', 'LSA',
                     '出荷地', '期間', '摘要', '備考', 'HG', 'RG', 'KR', 'GO', 'AFO'}
    clean_count = sum(1 for h in pymupdf_headers if h in known_headers)
    if clean_count < 2:
        print(f"[Pattern6/CrossCheck] PyMuPDF headers look garbled, skipping header replacement")
        return []

    corrections = []

    for table in vlm_result.get("tables", []):
        vlm_headers = table.get("headers", [])
        if not vlm_headers:
            continue

        # If PyMuPDF header count matches, replace entirely
        if len(pymupdf_headers) == len(vlm_headers):
            for i, (vlm_h, pymu_h) in enumerate(zip(vlm_headers, pymupdf_headers)):
                if vlm_h != pymu_h:
                    corrections.append({
                        "col": i, "vlm_header": vlm_h,
                        "corrected_to": pymu_h, "source": "pymupdf_direct"
                    })
                    print(f"[Pattern6/CrossCheck] HEADER REPLACED: col {i}: {vlm_h} → {pymu_h}")
            table["headers"] = list(pymupdf_headers)
        else:
            # Counts differ — do per-header known corrections 
            known_corrections = {
                'II G': 'HG', 'IIG': 'HG', 'llG': 'HG',
                'A GO': 'AFO', 'AGO': 'AFO',
                '運行期間': '適用期間', '進口期間': '適用期間',
            }

            for i, vlm_h in enumerate(vlm_headers):
                if vlm_h in known_corrections:
                    corrected = known_corrections[vlm_h]
                    corrections.append({
                        "col": i, "vlm_header": vlm_h,
                        "corrected_to": corrected, "source": "known_correction"
                    })
                    vlm_headers[i] = corrected
                    print(f"[Pattern6/CrossCheck] HEADER CORRECTED: col {i}: {vlm_h} → {corrected}")

    return corrections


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
# JSON extraction (with truncation recovery)
# ──────────────────────────────────────────────

def _extract_json_from_response(response_text: str) -> Dict[str, Any]:
    """Extract JSON from VLM response, handling markdown blocks and truncation."""
    if not response_text:
        return {}

    text = response_text.strip()

    # Remove markdown code block wrapper
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # Try truncation recovery
    if start != -1:
        truncated = text[start:]
        recovered = _recover_truncated_json(truncated)
        if recovered:
            print("[Pattern6/JSON] Recovered truncated JSON successfully")
            return recovered

    return {}


def _recover_truncated_json(text: str) -> Optional[Dict[str, Any]]:
    """Try to recover truncated JSON by closing unclosed brackets."""
    MAX_ATTEMPTS = 20

    # Remove trailing partial string
    text = re.sub(r',\s*"[^"]*$', '', text)
    text = re.sub(r',\s*$', '', text)

    # Count unclosed brackets
    stack = []
    in_string = False
    escape_next = False

    for ch in text:
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch in '{[':
            stack.append(ch)
        elif ch == '}' and stack and stack[-1] == '{':
            stack.pop()
        elif ch == ']' and stack and stack[-1] == '[':
            stack.pop()

    # Close unclosed brackets
    closing = ""
    for opener in reversed(stack):
        if opener == '{':
            closing += '}'
        elif opener == '[':
            closing += ']'

    if len(closing) > MAX_ATTEMPTS:
        return None

    for i in range(min(len(closing) + 1, MAX_ATTEMPTS)):
        candidate = text + closing[:i] if i > 0 else text
        # Also try removing trailing partial elements
        for trim in ['', ',""', ',"', ',']:
            try:
                result = json.loads(candidate.rstrip(trim))
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                continue

    # Final attempt: close all brackets
    try:
        result = json.loads(text + closing)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    return None


# ──────────────────────────────────────────────
# Post-processing: normalize hyphens → ""
# ──────────────────────────────────────────────

def _normalize_hyphens(result: Dict[str, Any]):
    """Replace '-' cell values with '' in table rows."""
    for table in result.get("tables", []):
        for row in table.get("rows", []):
            for i, val in enumerate(row):
                if val in ("-", "ー", "−", "–", "—"):
                    row[i] = ""


def _fix_row_header_mismatch(result: Dict[str, Any]):
    """Trim or pad rows to match header count."""
    for table in result.get("tables", []):
        headers = table.get("headers", [])
        if not headers:
            continue
        num_cols = len(headers)

        for i, row in enumerate(table.get("rows", [])):
            if len(row) > num_cols:
                # Check if trailing cells are empty
                trailing = row[num_cols:]
                if all(not v for v in trailing):
                    table["rows"][i] = row[:num_cols]
                else:
                    # Keep the row but log it
                    print(f"[Pattern6] Row {i} has {len(row)} cols (expected {num_cols})")
            elif len(row) < num_cols:
                table["rows"][i] = row + [""] * (num_cols - len(row))


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class Pattern6(BasePattern):
    """
    Pattern 6: Hybrid VLM + PyMuPDF cross-check.

    Pipeline:
      Stage 1: PyMuPDF → extract reference rows + supplier + headers
      Stage 2: qwen2.5vl:7b → extract table structure from images
      Stage 3: Cross-check → correct errors (if PyMuPDF is reliable)
    """

    name = "pattern6"
    description = "Hybrid VLM + PyMuPDF extraction with cross-check"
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
        HYBRID pipeline:
          1. PyMuPDF → reference data
          2. VLM → extract structure
          3. Cross-check → correct errors (if PyMuPDF is reliable)
        """
        print("[Pattern6] Starting HYBRID extraction (PyMuPDF + VLM)...")

        # ── Stage 1: PyMuPDF ──
        print("[Pattern6] Stage 1: Extracting reference data via PyMuPDF...")
        try:
            ref_rows_by_page, pymupdf_headers, pymupdf_supplier, is_reliable = \
                _extract_pymupdf_data(pdf_bytes)
        except Exception as e:
            print(f"[Pattern6] PyMuPDF extraction failed: {e}")
            ref_rows_by_page = {}
            pymupdf_headers = []
            pymupdf_supplier = None
            is_reliable = False

        # ── Stage 2: VLM ──
        print("[Pattern6] Stage 2: Extracting structure via VLM...")

        try:
            dpi = settings.pdf_dpi
            images = _pdf_to_images(pdf_bytes, dpi=dpi)
            print(f"[Pattern6] Converted PDF to {len(images)} images at {dpi} DPI")
        except Exception as e:
            print(f"[Pattern6] PDF to image conversion failed: {e}")
            return {
                "supplier": pymupdf_supplier,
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
            print(f"[Pattern6] VLM processing page {page_no}/{len(images)} with {model}...")

            try:
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")

                response = await ollama_client.generate_with_image(
                    model=model,
                    prompt=VLM_PROMPT,
                    image_base64=img_b64,
                    stream=True,
                    options={"num_predict": 8192}
                )

                if not response:
                    print(f"[Pattern6] Page {page_no}: VLM returned empty response")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "VLM returned empty response",
                        "method": model,
                        "pattern": self.name
                    })
                    continue

                parsed = _extract_json_from_response(response)

                if not parsed:
                    print(f"[Pattern6] Page {page_no}: Could not parse JSON from response")
                    page_results.append({
                        "page": page_no,
                        "success": False,
                        "error": "Could not parse JSON from VLM response",
                        "method": model,
                        "pattern": self.name
                    })
                    continue

                if not supplier and parsed.get("supplier"):
                    supplier = parsed["supplier"]
                if not document_date and parsed.get("document_date"):
                    document_date = parsed["document_date"]

                page_tables = parsed.get("tables", [])
                for t in page_tables:
                    t["page"] = page_no
                all_tables.extend(page_tables)

                total_rows = sum(len(t.get("rows", [])) for t in page_tables)
                print(f"[Pattern6] Page {page_no}: {len(page_tables)} tables, {total_rows} rows")

                page_results.append({
                    "page": page_no,
                    "success": True,
                    "tables_count": len(page_tables),
                    "rows_count": total_rows,
                    "method": model,
                    "pattern": self.name
                })

            except Exception as e:
                print(f"[Pattern6] Page {page_no}: Error: {e}")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "error": str(e),
                    "method": "hybrid",
                    "pattern": self.name
                })

        # Build VLM result
        vlm_result = {
            "supplier": supplier,
            "document_date": document_date,
            "tables": all_tables,
            "page_results": page_results
        }

        # ── Stage 3: Cross-check ──
        print("[Pattern6] Stage 3: Cross-checking with PyMuPDF ground truth...")

        # 3a: Supplier correction
        corrections_meta = {}
        if pymupdf_supplier and (not supplier or supplier != pymupdf_supplier):
            corrections_meta["supplier_correction"] = {
                "vlm_value": supplier,
                "corrected_to": pymupdf_supplier,
                "source": "pymupdf"
            }
            vlm_result["supplier"] = pymupdf_supplier
            print(f"[Pattern6/CrossCheck] SUPPLIER CORRECTED: {supplier} → {pymupdf_supplier}")

        if is_reliable:
            # 3b: Header cross-check
            header_corrections = _cross_check_headers(vlm_result, pymupdf_headers)
            if header_corrections:
                print(f"[Pattern6] Stage 3b: Applied {len(header_corrections)} header corrections")
                corrections_meta["header_corrections"] = header_corrections
            else:
                print("[Pattern6] Stage 3b: No header corrections needed")

            # 3c: Rebuild table rows from PyMuPDF (positional matching)
            rebuild_corrections = _rebuild_table_from_pymupdf(vlm_result, ref_rows_by_page)
            num_fixes = len(rebuild_corrections.get("number_corrections", []))
            num_rebuilds = len(rebuild_corrections.get("row_rebuilds", []))
            num_removed = len(rebuild_corrections.get("rows_removed", []))
            if num_fixes or num_rebuilds or num_removed:
                print(f"[Pattern6] Stage 3c: {num_fixes} rows corrected, "
                      f"{num_rebuilds} rows rebuilt, {num_removed} empty rows removed")
                corrections_meta.update(rebuild_corrections)
            else:
                print("[Pattern6] Stage 3c: All rows verified correct")

        # Post-processing
        _normalize_hyphens(vlm_result)
        _fix_row_header_mismatch(vlm_result)

        total_rows = sum(len(t.get("rows", [])) for t in vlm_result.get("tables", []))
        print(f"[Pattern6] Done: {len(all_tables)} tables, {total_rows} rows, "
              f"supplier={vlm_result.get('supplier')}, date={vlm_result.get('document_date')}")

        if corrections_meta:
            vlm_result.update(corrections_meta)

        return vlm_result
