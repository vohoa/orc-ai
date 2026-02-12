"""
OCR AI - Pattern 3: Hybrid VLM + PyMuPDF Cross-Check

Pipeline:
  Stage 1: PyMuPDF → extract table rows with word positions (ground truth)
  Stage 2: qwen2.5vl:7b → extract table structure from images
  Stage 3: Cross-check → correct VLM digit/header errors using PyMuPDF
           (only when PyMuPDF text quality is high enough)

Adapts automatically: scanned PDFs skip cross-check, text-based PDFs get it.
"""

import base64
import json
import re
from collections import defaultdict
from typing import Dict, Any, List, Optional, Tuple

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.patterns.base import BasePattern


# ──────────────────────────────────────────────
# Prompt for VLM (improved — supplier vs recipient distinction)
# ──────────────────────────────────────────────

VLM_PROMPT = """この画像の燃料油帳票から全データをJSON形式で抽出してください。

重要ルール:
- supplier = 見積書を**発行した**会社（ページ下部・右側に記載されることが多い）
- recipient = 見積書の**宛先**（「御中」「様」が付く、ページ上部に記載）
- この2つを絶対に混同しないでください
- 数値は文字列のまま（例 "86.8"）
- "-" は空文字 "" に変換
- 空欄も ""
- 令和→西暦変換（令和7年=2025年 → "2025-MM-DD"）
- 行を省略・結合しない。全行を個別に出力
- ヘッダーは画像の文字を正確にコピー（推測しない）
- JSONのみ出力

出力形式:
{
  "supplier": "発行会社名",
  "document_date": "YYYY-MM-DD",
  "tables": [
    {"table_name": "テーブル名", "headers": ["列1","列2"], "rows": [["値1","値2"]]}
  ]
}
"""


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

        # Get full text for supplier detection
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

        # Process each row — also detect header row
        parsed_rows = []
        current_location = ""

        for y_key in sorted(rows_dict.keys()):
            row_words = sorted(rows_dict[y_key], key=lambda w: w['x0'])
            merged_words = _merge_nearby_words(row_words, WORD_GAP_MERGE)

            row_texts = [w['text'] for w in merged_words]

            # Detect header row (contains known fuel abbreviations)
            if not header_texts and _is_header_row(row_texts):
                header_texts = row_texts
                print(f"[Pattern3/PyMuPDF] Detected headers: {header_texts}")
                continue

            numbers = []
            product_text = ""
            location_text = ""

            for w in merged_words:
                x = w['x0']
                text = w['text']

                match = re.search(r'\d+\.\d+', text)
                if match:
                    val = match.group()
                    if _is_valid_price(val):
                        numbers.append(val)
                elif x < 200:
                    if not product_text:
                        product_text = text
                    elif not location_text:
                        location_text = product_text
                        product_text = text

            if len(numbers) >= 2:
                total_valid_prices += len(numbers)

                if not location_text and current_location:
                    location_text = current_location
                elif location_text:
                    current_location = location_text

                parsed_rows.append({
                    'location': location_text or current_location,
                    'product': product_text,
                    'numbers': numbers
                })

        rows_by_page[page_no] = parsed_rows
        print(f"[Pattern3/PyMuPDF] Page {page_no}: {len(parsed_rows)} product rows, "
              f"{total_valid_prices} valid prices")

    doc.close()

    # Detect supplier from text
    supplier_name = _detect_supplier_from_text(all_text_lines)

    is_reliable = total_valid_prices >= MIN_VALID_PRICES_FOR_CROSSCHECK
    if not is_reliable:
        print(f"[Pattern3/PyMuPDF] ⚠ Text quality too low ({total_valid_prices} valid prices). "
              f"Cross-check limited.")
    else:
        print(f"[Pattern3/PyMuPDF] ✓ Text quality OK ({total_valid_prices} valid prices). "
              f"Cross-check enabled.")

    if supplier_name:
        print(f"[Pattern3/PyMuPDF] Detected supplier: {supplier_name}")

    return rows_by_page, header_texts, supplier_name, is_reliable


def _detect_supplier_from_text(lines: List[str]) -> Optional[str]:
    """
    Detect supplier company name from text lines.
    Supplier = the company that ISSUED the document (not the recipient).
    Recipient usually has 御中/様 suffix, supplier does not.
    """
    recipient_line = None
    all_companies = []

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        # Find company names (containing 株式会社)
        if "株式会社" in line:
            is_recipient = False
            # Check if this line or next line has 御中 or 様
            if "御中" in line or "様" in line:
                is_recipient = True
            elif i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if "御中" in next_line or "様" in next_line:
                    is_recipient = True

            all_companies.append({
                'name': line.replace("御中", "").replace("様", "").strip(),
                'is_recipient': is_recipient,
                'line_idx': i
            })

    # Supplier = company that is NOT the recipient
    suppliers = [c for c in all_companies if not c['is_recipient']]
    if suppliers:
        return suppliers[0]['name']

    # Fallback: if only one company found, it might be the supplier
    if len(all_companies) == 1:
        return all_companies[0]['name']

    return None


def _is_header_row(row_texts: List[str]) -> bool:
    """Check if a row of PyMuPDF words looks like a table header row."""
    known_headers = {'HG', 'RG', 'KR', 'GO', 'AFO', 'LSA', '出荷地', '適用期間',
                     '備考', '灯油', '軽油', 'A重油', '納入期間'}
    matches = sum(1 for t in row_texts if t in known_headers)
    return matches >= 3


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

    merged = [dict(words[0])]

    for i in range(1, len(words)):
        prev = merged[-1]
        curr = words[i]
        gap = curr['x0'] - prev['x1']

        if gap < gap_threshold:
            combined = prev['text'] + curr['text']
            if re.match(r'^\d+\.\d+$', combined):
                merged[-1] = {'x0': prev['x0'], 'x1': curr['x1'],
                              'y0': prev['y0'], 'y1': curr['y1'], 'text': combined}
                continue
            if not re.match(r'^\d', prev['text']) and not re.match(r'^\d', curr['text']):
                merged[-1] = {'x0': prev['x0'], 'x1': curr['x1'],
                              'y0': prev['y0'], 'y1': curr['y1'], 'text': combined}
                continue

        merged.append(dict(curr))

    return merged


# ──────────────────────────────────────────────
# Stage 3: Cross-check & correct
# ──────────────────────────────────────────────

def _cross_check_numbers(
    vlm_result: Dict[str, Any],
    ref_rows_by_page: Dict[int, List[Dict]],
) -> List[Dict[str, str]]:
    """Cross-check VLM numeric values against PyMuPDF. Corrects in-place."""
    corrections = []

    for table in vlm_result.get("tables", []):
        page_no = table.get("page", 1)
        ref_rows = ref_rows_by_page.get(page_no, [])

        if not ref_rows:
            continue

        for row_idx, vlm_row in enumerate(table.get("rows", [])):
            if len(vlm_row) < 3:
                continue

            vlm_numbers = []
            vlm_num_indices = []
            for col_idx, val in enumerate(vlm_row):
                if val and re.match(r'^\d+\.?\d*$', val):
                    vlm_numbers.append(val)
                    vlm_num_indices.append(col_idx)

            if not vlm_numbers:
                continue

            ref_match = _find_matching_ref_row(vlm_row, ref_rows)
            if not ref_match:
                continue

            ref_numbers = ref_match['numbers']

            for i, (vlm_val, col_idx) in enumerate(zip(vlm_numbers, vlm_num_indices)):
                if i >= len(ref_numbers):
                    continue

                ref_val = ref_numbers[i]
                if vlm_val == ref_val:
                    continue

                correction = {
                    "page": page_no, "row": row_idx, "col": col_idx,
                    "vlm_value": vlm_val, "corrected_to": ref_val, "source": "pymupdf"
                }
                corrections.append(correction)
                vlm_row[col_idx] = ref_val
                print(f"[Pattern3/CrossCheck] CORRECTED: row {row_idx} "
                      f"col {col_idx}: {vlm_val} → {ref_val}")

    return corrections


def _cross_check_headers(
    vlm_result: Dict[str, Any],
    pymupdf_headers: List[str],
) -> List[Dict[str, str]]:
    """
    Cross-check VLM headers against PyMuPDF-detected headers.
    When PyMuPDF headers are available and count matches, replace entirely.
    """
    if not pymupdf_headers:
        return []

    corrections = []

    for table in vlm_result.get("tables", []):
        vlm_headers = table.get("headers", [])
        if not vlm_headers:
            continue

        # If PyMuPDF header count matches VLM header count, replace entirely
        if len(pymupdf_headers) == len(vlm_headers):
            for i, (vlm_h, pymu_h) in enumerate(zip(vlm_headers, pymupdf_headers)):
                if vlm_h != pymu_h:
                    corrections.append({
                        "col": i, "vlm_header": vlm_h,
                        "corrected_to": pymu_h, "source": "pymupdf_direct"
                    })
                    print(f"[Pattern3/CrossCheck] HEADER REPLACED: col {i}: {vlm_h} → {pymu_h}")
            table["headers"] = list(pymupdf_headers)
        else:
            # Counts differ — do per-header correction with known mappings
            known_corrections = {
                'II G': 'HG', 'IIG': 'HG', 'llG': 'HG', 'IIg': 'HG',
                'A GO': 'AFO', 'AGO': 'AFO',
                '運行期間': '適用期間', '進口期間': '適用期間',
                '納入期間': '適用期間',
            }

            for i, vlm_h in enumerate(vlm_headers):
                if vlm_h in known_corrections:
                    corrected = known_corrections[vlm_h]
                    corrections.append({
                        "col": i, "vlm_header": vlm_h,
                        "corrected_to": corrected, "source": "known_correction"
                    })
                    vlm_headers[i] = corrected
                    print(f"[Pattern3/CrossCheck] HEADER CORRECTED: col {i}: {vlm_h} → {corrected}")

    return corrections


def _find_matching_ref_row(vlm_row: List[str], ref_rows: List[Dict]) -> Optional[Dict]:
    """Find PyMuPDF row matching a VLM row by text content."""
    vlm_texts = []
    for val in vlm_row:
        if val and not re.match(r'^\d+\.?\d*$', val):
            vlm_texts.append(val)
        if len(vlm_texts) >= 2:
            break

    if not vlm_texts:
        return None

    vlm_product = vlm_texts[-1] if len(vlm_texts) > 1 else vlm_texts[0]

    for ref in ref_rows:
        if ref['product'] == vlm_product:
            return ref

    for ref in ref_rows:
        if vlm_product in ref['product'] or ref['product'] in vlm_product:
            return ref

    return None


def _inject_missing_rows(
    vlm_result: Dict[str, Any],
    ref_rows_by_page: Dict[int, List[Dict]],
) -> List[Dict[str, str]]:
    """Detect rows in PyMuPDF but missing from VLM, and inject them.
    Only inject rows that have clean product names (not garbled text)."""
    injections = []

    for table in vlm_result.get("tables", []):
        page_no = table.get("page", 1)
        ref_rows = ref_rows_by_page.get(page_no, [])
        vlm_rows = table.get("rows", [])

        if not ref_rows:
            continue

        vlm_products = set()
        for row in vlm_rows:
            for val in row:
                if val and not re.match(r'^\d+\.?\d*$', val):
                    vlm_products.add(val)

        for ref_idx, ref in enumerate(ref_rows):
            product = ref.get('product', '')
            # Skip injection if product name looks garbled (non-Japanese/ASCII chars)
            if not product or re.search(r'[~|\\]', product) or len(product) < 2:
                continue
            # Skip if product contains only digits/periods
            if re.match(r'^[\d.]+$', product):
                continue

            if product not in vlm_products:
                num_cols = len(vlm_rows[0]) if vlm_rows else len(ref['numbers']) + 2
                new_row = [ref['location'], product]
                for i in range(num_cols - 2):
                    if i < len(ref['numbers']):
                        new_row.append(ref['numbers'][i])
                    else:
                        new_row.append('')

                insert_pos = min(ref_idx, len(vlm_rows))
                vlm_rows.insert(insert_pos, new_row)

                injection = {
                    "page": page_no, "position": insert_pos,
                    "product": ref['product'], "source": "pymupdf"
                }
                injections.append(injection)
                print(f"[Pattern3/CrossCheck] INJECTED: {ref['product']} at pos {insert_pos}")

    return injections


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
        pass

    start = text.find("{")
    if start == -1:
        return {}

    json_text = text[start:]

    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        pass

    recovered = _recover_truncated_json(json_text)
    if recovered:
        print("[Pattern3/JSON] Recovered truncated JSON successfully")
        return recovered

    return {}


def _recover_truncated_json(text: str) -> Optional[Dict[str, Any]]:
    """Try to recover truncated JSON by closing unclosed brackets."""
    last_good = len(text) - 1
    while last_good > 0:
        if text[last_good] in ('}', ']', '"', ','):
            break
        last_good -= 1

    if last_good <= 0:
        return None

    text = text[:last_good + 1].rstrip().rstrip(',')

    stack = []
    in_string = False
    escape = False

    for ch in text:
        if escape:
            escape = False
            continue
        if ch == '\\' and in_string:
            escape = True
            continue
        if ch == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in ('{', '['):
            stack.append(ch)
        elif ch == '}' and stack and stack[-1] == '{':
            stack.pop()
        elif ch == ']' and stack and stack[-1] == '[':
            stack.pop()

    closing = ""
    for opener in reversed(stack):
        closing += '}' if opener == '{' else ']'

    if closing:
        patched = text + closing
        try:
            return json.loads(patched)
        except json.JSONDecodeError:
            for trim_back in range(1, min(200, len(text))):
                trimmed = text[:len(text) - trim_back]
                last_ch = trimmed.rstrip()[-1] if trimmed.rstrip() else ''
                if last_ch in (',', '[', '{'):
                    patched2 = trimmed.rstrip().rstrip(',') + closing
                    try:
                        return json.loads(patched2)
                    except json.JSONDecodeError:
                        continue

    return None


# ──────────────────────────────────────────────
# Post-processing: normalize hyphens → ""
# ──────────────────────────────────────────────

def _normalize_hyphens(result: Dict[str, Any]) -> int:
    """Replace '-' cell values with '' in table rows."""
    count = 0
    for table in result.get("tables", []):
        for row in table.get("rows", []):
            for i, val in enumerate(row):
                if val in ("-", "－", "ー", "—", "–"):
                    row[i] = ""
                    count += 1
    return count


def _fix_row_header_mismatch(result: Dict[str, Any]) -> int:
    """Trim rows to match header count (remove trailing empty columns)."""
    fixes = 0
    for table in result.get("tables", []):
        headers = table.get("headers", [])
        if not headers:
            continue
        num_headers = len(headers)
        for i, row in enumerate(table.get("rows", [])):
            if len(row) > num_headers:
                # Only trim if the excess columns are empty
                excess = row[num_headers:]
                if all(v == "" or v is None for v in excess):
                    table["rows"][i] = row[:num_headers]
                    fixes += 1
    return fixes


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class Pattern3(BasePattern):
    """
    Pattern 3: Hybrid VLM + PyMuPDF cross-check.

    Pipeline:
      Stage 1: PyMuPDF → extract reference rows + supplier + headers
      Stage 2: qwen2.5vl:7b → extract table structure from images
      Stage 3: Cross-check → correct errors using PyMuPDF ground truth
    """

    name = "pattern3"
    description = "Hybrid VLM+PyMuPDF extraction (auto-detects text vs scanned PDF)"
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
          1. PyMuPDF → extract reference data (quality-gated)
          2. VLM → extract structure
          3. Cross-check → correct errors (if PyMuPDF is reliable)
        """
        print("[Pattern3] Starting HYBRID extraction (PyMuPDF + VLM)...")

        # ── Stage 1: PyMuPDF reference extraction ──
        print("[Pattern3] Stage 1: Extracting reference data via PyMuPDF...")
        try:
            ref_rows_by_page, pymupdf_headers, pymupdf_supplier, is_reliable = \
                _extract_pymupdf_data(pdf_bytes)
        except Exception as e:
            print(f"[Pattern3] PyMuPDF extraction failed: {e}")
            ref_rows_by_page = {}
            pymupdf_headers = []
            pymupdf_supplier = None
            is_reliable = False

        # ── Stage 2: VLM structure extraction ──
        print("[Pattern3] Stage 2: Extracting structure via VLM...")

        try:
            dpi = settings.pdf_dpi
            images = _pdf_to_images(pdf_bytes, dpi=dpi)
            print(f"[Pattern3] Converted PDF to {len(images)} images at {dpi} DPI")
        except Exception as e:
            print(f"[Pattern3] PDF to image conversion failed: {e}")
            return {
                "supplier": None, "document_date": None,
                "tables": [], "page_results": [{
                    "page": 1, "success": False,
                    "error": f"PDF conversion failed: {str(e)}",
                    "method": "hybrid", "pattern": self.name
                }]
            }

        model = settings.model_qwen_vl
        all_tables = []
        supplier = None
        document_date = None
        page_results = []

        for page_no, img_bytes in enumerate(images, start=1):
            print(f"[Pattern3] VLM processing page {page_no}/{len(images)} with {model}...")

            try:
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")

                response = await ollama_client.generate_with_image(
                    model=model,
                    prompt=VLM_PROMPT,
                    image_base64=img_b64,
                    stream=True,
                    options={"num_predict": 8192},
                )

                if not response:
                    print(f"[Pattern3] Page {page_no}: VLM returned empty response")
                    page_results.append({
                        "page": page_no, "success": False,
                        "error": "VLM returned empty response",
                        "method": "hybrid", "pattern": self.name
                    })
                    continue

                parsed = _extract_json_from_response(response)

                if not parsed:
                    print(f"[Pattern3] Page {page_no}: Could not parse JSON")
                    print(f"[Pattern3] Raw response (first 500 chars): {response[:500]}")
                    page_results.append({
                        "page": page_no, "success": False,
                        "error": "Could not parse JSON from VLM response",
                        "raw_response": response[:2000],
                        "method": "hybrid", "pattern": self.name
                    })
                    continue

                if not supplier and parsed.get("supplier"):
                    supplier = parsed["supplier"]
                if not document_date and parsed.get("document_date"):
                    document_date = parsed["document_date"]

                page_tables = parsed.get("tables", [])
                for t in page_tables:
                    if "page" not in t:
                        t["page"] = page_no
                all_tables.extend(page_tables)

                total_rows = sum(len(t.get("rows", [])) for t in page_tables)
                print(f"[Pattern3] Page {page_no}: {len(page_tables)} tables, "
                      f"{total_rows} rows")

                page_results.append({
                    "page": page_no, "success": True,
                    "tables_count": len(page_tables),
                    "rows_count": total_rows,
                    "method": "hybrid", "pattern": self.name
                })

            except Exception as e:
                print(f"[Pattern3] Page {page_no}: Error: {e}")
                page_results.append({
                    "page": page_no, "success": False,
                    "error": str(e),
                    "method": "hybrid", "pattern": self.name
                })

        # Build result
        result = {
            "supplier": supplier,
            "document_date": document_date,
            "tables": all_tables,
            "page_results": page_results
        }

        # ── Post-processing: normalize hyphens ──
        hyphen_count = _normalize_hyphens(result)
        if hyphen_count > 0:
            print(f"[Pattern3] Normalized {hyphen_count} hyphen cells → ''")

        # ── Stage 3: Cross-check (only for text-based PDFs) ──
        if is_reliable:
            print("[Pattern3] Stage 3: Cross-checking with PyMuPDF ground truth...")

            # 3a: Correct supplier if PyMuPDF detected one
            if pymupdf_supplier and pymupdf_supplier != supplier:
                print(f"[Pattern3/CrossCheck] SUPPLIER CORRECTED: "
                      f"{supplier} → {pymupdf_supplier}")
                result["supplier"] = pymupdf_supplier
                result["supplier_correction"] = {
                    "vlm_value": supplier,
                    "corrected_to": pymupdf_supplier,
                    "source": "pymupdf"
                }

            # 3b: Correct headers
            header_corrections = _cross_check_headers(result, pymupdf_headers)
            if header_corrections:
                print(f"[Pattern3] Stage 3b: Applied {len(header_corrections)} header corrections")
                result["header_corrections"] = header_corrections
            else:
                print("[Pattern3] Stage 3b: No header corrections needed")

            # 3c: Correct numbers
            num_corrections = _cross_check_numbers(result, ref_rows_by_page)
            if num_corrections:
                print(f"[Pattern3] Stage 3c: Applied {len(num_corrections)} number corrections")
                result["corrections"] = num_corrections
            else:
                print("[Pattern3] Stage 3c: No number corrections needed")

            # 3d: Inject missing rows
            injections = _inject_missing_rows(result, ref_rows_by_page)
            if injections:
                print(f"[Pattern3] Stage 3d: Injected {len(injections)} missing rows")
                result["injections"] = injections
            else:
                print("[Pattern3] Stage 3d: No missing rows detected")
        else:
            print("[Pattern3] Stage 3: Skipped (scanned PDF or insufficient text)")

        # ── Fix row/header mismatch ──
        row_fixes = _fix_row_header_mismatch(result)
        if row_fixes > 0:
            print(f"[Pattern3] Fixed {row_fixes} rows with extra trailing columns")

        total_tables = len(all_tables)
        total_rows = sum(len(t.get("rows", [])) for t in all_tables)
        print(f"[Pattern3] Done: {total_tables} tables, {total_rows} rows, "
              f"supplier={result.get('supplier')}, date={document_date}")

        return result
