"""
OCR AI - Pattern 4: Hybrid VLM + PyMuPDF Cross-Check (Generic)

Pipeline:
  Stage 1: PyMuPDF → extract table rows with word positions (if text-based PDF)
  Stage 2: qwen2.5vl:7b → extract table structure from images
  Stage 3: Cross-check → correct VLM digit errors using PyMuPDF ground truth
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
# Prompt for VLM (compact — qwen2.5vl:7b works best with short prompts)
# ──────────────────────────────────────────────

VLM_PROMPT = """この画像の燃料油帳票から全データをJSON形式で抽出してください。

ルール:
- ページ全体を対象（宛名・日付・タイトル・会社・FAX・すべての表）
- 数値は文字列のまま（例 "86.8"）
- "-" は空文字 "" に変換
- 空欄も ""
- 令和→西暦変換（令和7年=2025年 → "2025-MM-DD"）
- 行を省略・結合しない。全行を個別に出力
- JSONのみ出力

出力形式:
{
  "document_type": "燃料油価格のお知らせ",
  "document_title": "タイトル",
  "document_date": "YYYY-MM-DD",
  "japanese_era_date": "元の日付文字列",
  "recipient": {"person": "", "company": "", "attn": "", "fax": ""},
  "supplier": {"company_name": "", "branch_department": "", "tel": "", "fax": "", "contact_person": ""},
  "terms": {"delivery_date": "", "delivery_place": "", "delivery_method": "", "payment_terms": "", "subsidy_applied": false, "unit": "", "tax": "", "notes": []},
  "tables": [
    {"table_name": "テーブル名", "page": 1, "headers": ["列1","列2"], "rows": [["値1","値2"]]}
  ],
  "extraction_quality": {"uncertain_fields": []}
}
"""


# ──────────────────────────────────────────────
# Stage 1: PyMuPDF position-based text extraction
# ──────────────────────────────────────────────

MIN_VALID_PRICES_FOR_CROSSCHECK = 6


def _extract_reference_rows_pymupdf(
    pdf_bytes: bytes,
) -> Tuple[Dict[int, List[Dict]], bool]:
    """
    Extract structured table rows from PDF using PyMuPDF word positions.

    Returns:
      (rows_by_page, is_reliable) — is_reliable=False for scanned/OCR PDFs
      where the text layer is too noisy to trust.
    """
    import fitz

    ROW_TOLERANCE = 5
    WORD_GAP_MERGE = 15

    rows_by_page: Dict[int, List[Dict]] = {}
    total_valid_prices = 0

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_no = page_idx + 1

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
            merged_words = _merge_nearby_words(row_words, WORD_GAP_MERGE)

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
        print(f"[Pattern4/PyMuPDF] Page {page_no}: {len(parsed_rows)} product rows, "
              f"{total_valid_prices} valid prices")

    doc.close()

    is_reliable = total_valid_prices >= MIN_VALID_PRICES_FOR_CROSSCHECK
    if not is_reliable:
        print(f"[Pattern4/PyMuPDF] ⚠ Text quality too low ({total_valid_prices} valid prices). "
              f"Skipping cross-check (need >= {MIN_VALID_PRICES_FOR_CROSSCHECK}).")
    else:
        print(f"[Pattern4/PyMuPDF] ✓ Text quality OK ({total_valid_prices} valid prices). "
              f"Cross-check enabled.")

    return rows_by_page, is_reliable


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
    """Merge words close on X-axis (e.g., '11' + '7.50' → '117.50')."""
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
                merged[-1] = {'x0': prev['x0'], 'x1': curr['x1'], 'text': combined}
                continue
            if not re.match(r'^\d', prev['text']) and not re.match(r'^\d', curr['text']):
                merged[-1] = {'x0': prev['x0'], 'x1': curr['x1'], 'text': combined}
                continue

        merged.append(dict(curr))

    return merged


# ──────────────────────────────────────────────
# Stage 3: Cross-check & correct
# ──────────────────────────────────────────────

def _cross_check_with_rows(
    vlm_result: Dict[str, Any],
    ref_rows_by_page: Dict[int, List[Dict]],
) -> List[Dict[str, str]]:
    """Cross-check VLM rows against PyMuPDF rows. Corrects in-place."""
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
                print(f"[Pattern4/CrossCheck] CORRECTED: row {row_idx} "
                      f"col {col_idx}: {vlm_val} → {ref_val}")

    return corrections


def _find_matching_ref_row(vlm_row: List[str], ref_rows: List[Dict]) -> Optional[Dict]:
    """Find the PyMuPDF row matching a VLM row by product name."""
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
    """Detect rows in PyMuPDF but missing from VLM, and inject them."""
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

        missing = []
        for ref_idx, ref in enumerate(ref_rows):
            if ref['product'] not in vlm_products:
                missing.append((ref_idx, ref))

        if not missing:
            continue

        for ref_idx, ref in missing:
            num_price_cols = 0
            if vlm_rows:
                for val in vlm_rows[0]:
                    if val and re.match(r'^\d+\.?\d*$', val):
                        num_price_cols += 1

            new_row = [ref['location'], ref['product']]
            for i in range(num_price_cols):
                if i < len(ref['numbers']):
                    new_row.append(ref['numbers'][i])
                else:
                    new_row.append('')

            insert_pos = _find_insert_position(ref_idx, ref_rows, vlm_rows)
            vlm_rows.insert(insert_pos, new_row)

            injection = {
                "page": page_no, "position": insert_pos,
                "location": ref['location'], "product": ref['product'],
                "values": ref['numbers'], "source": "pymupdf"
            }
            injections.append(injection)
            print(f"[Pattern4/CrossCheck] INJECTED: {ref['location']}/{ref['product']} "
                  f"at position {insert_pos}")

    return injections


def _find_insert_position(
    ref_idx: int, ref_rows: List[Dict], vlm_rows: List[List[str]]
) -> int:
    """Find correct insertion position for a missing row."""
    for i in range(ref_idx - 1, -1, -1):
        prev_ref = ref_rows[i]
        for vlm_idx, vlm_row in enumerate(vlm_rows):
            if prev_ref['product'] in vlm_row:
                return vlm_idx + 1

    for i in range(ref_idx + 1, len(ref_rows)):
        next_ref = ref_rows[i]
        for vlm_idx, vlm_row in enumerate(vlm_rows):
            if next_ref['product'] in vlm_row:
                return vlm_idx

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
# JSON extraction from VLM response (with truncation recovery)
# ──────────────────────────────────────────────

def _extract_json_from_response(response_text: str) -> Dict[str, Any]:
    """Extract JSON from VLM response, handling markdown blocks and truncation."""
    if not response_text:
        return {}

    text = response_text.strip()

    # Remove markdown code block if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]  # Remove opening ```json
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in the text
    start = text.find("{")
    if start == -1:
        return {}

    json_text = text[start:]

    # Try direct parse of extracted JSON
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        pass

    # Attempt to recover truncated JSON by closing unclosed brackets
    recovered = _recover_truncated_json(json_text)
    if recovered:
        print("[Pattern4/JSON] Recovered truncated JSON successfully")
        return recovered

    return {}


def _recover_truncated_json(text: str) -> Optional[Dict[str, Any]]:
    """Try to recover a truncated JSON by closing unclosed brackets/braces."""
    # Walk back to find last valid JSON element boundary
    last_good = len(text) - 1
    while last_good > 0:
        ch = text[last_good]
        if ch in ('}', ']', '"', ','):
            break
        last_good -= 1

    if last_good <= 0:
        return None

    text = text[:last_good + 1]
    text = text.rstrip().rstrip(',')

    # Count unclosed brackets/braces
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
        elif ch == '}':
            if stack and stack[-1] == '{':
                stack.pop()
        elif ch == ']':
            if stack and stack[-1] == '[':
                stack.pop()

    # Close unclosed brackets/braces in reverse order
    closing = ""
    for opener in reversed(stack):
        if opener == '{':
            closing += '}'
        elif opener == '[':
            closing += ']'

    if closing:
        patched = text + closing
        try:
            return json.loads(patched)
        except json.JSONDecodeError:
            # Try aggressive truncation: remove last partial element
            for trim_back in range(1, min(200, len(text))):
                trimmed = text[:len(text) - trim_back]
                last_ch = trimmed.rstrip()[-1] if trimmed.rstrip() else ''
                if last_ch in (',', '[', '{'):
                    trimmed = trimmed.rstrip().rstrip(',')
                    patched2 = trimmed + closing
                    try:
                        return json.loads(patched2)
                    except json.JSONDecodeError:
                        continue

    return None


# ──────────────────────────────────────────────
# Post-processing: normalize hyphens → ""
# ──────────────────────────────────────────────

def _normalize_hyphens(result: Dict[str, Any]) -> int:
    """Replace all '-' cell values with '' in table rows. Returns count of fixes."""
    count = 0
    for table in result.get("tables", []):
        for row in table.get("rows", []):
            for i, val in enumerate(row):
                if val in ("-", "－", "ー", "—", "–"):
                    row[i] = ""
                    count += 1
    return count


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class Pattern4(BasePattern):
    """
    Pattern 4: Hybrid VLM + PyMuPDF cross-check (Generic).

    Pipeline:
      Stage 1: PyMuPDF → extract reference rows (if text quality is high)
      Stage 2: qwen2.5vl:7b → extract table structure from images
      Stage 3: Cross-check → correct VLM digit errors using PyMuPDF
               (only for text-based PDFs; scanned PDFs skip this)
    """

    name = "pattern4"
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
          1. PyMuPDF → extract reference rows (quality-gated)
          2. VLM → extract structure
          3. Cross-check → correct digit errors (if PyMuPDF is reliable)
        """
        print("[Pattern4] Starting HYBRID extraction (PyMuPDF + VLM)...")

        # ── Stage 1: PyMuPDF reference extraction ──
        print("[Pattern4] Stage 1: Extracting reference rows via PyMuPDF...")
        try:
            ref_rows_by_page, is_reliable = _extract_reference_rows_pymupdf(pdf_bytes)
        except Exception as e:
            print(f"[Pattern4] PyMuPDF extraction failed: {e}")
            ref_rows_by_page = {}
            is_reliable = False

        # ── Stage 2: VLM structure extraction ──
        print("[Pattern4] Stage 2: Extracting structure via VLM...")

        try:
            dpi = settings.pdf_dpi
            images = _pdf_to_images(pdf_bytes, dpi=dpi)
            print(f"[Pattern4] Converted PDF to {len(images)} images at {dpi} DPI")
        except Exception as e:
            print(f"[Pattern4] PDF to image conversion failed: {e}")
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
        full_parsed = {}

        for page_no, img_bytes in enumerate(images, start=1):
            print(f"[Pattern4] VLM processing page {page_no}/{len(images)} with {model}...")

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
                    print(f"[Pattern4] Page {page_no}: VLM returned empty response")
                    page_results.append({
                        "page": page_no, "success": False,
                        "error": "VLM returned empty response",
                        "method": "hybrid", "pattern": self.name
                    })
                    continue

                parsed = _extract_json_from_response(response)

                if not parsed:
                    print(f"[Pattern4] Page {page_no}: Could not parse JSON")
                    print(f"[Pattern4] Raw response (first 500 chars): {response[:500]}")
                    page_results.append({
                        "page": page_no, "success": False,
                        "error": "Could not parse JSON from VLM response",
                        "raw_response": response[:2000],
                        "method": "hybrid", "pattern": self.name
                    })
                    continue

                # Merge parsed data into full result
                if not full_parsed:
                    full_parsed = parsed

                if not supplier:
                    sup = parsed.get("supplier")
                    if isinstance(sup, dict):
                        supplier = sup.get("company_name", "")
                    elif isinstance(sup, str):
                        supplier = sup
                if not document_date and parsed.get("document_date"):
                    document_date = parsed["document_date"]

                page_tables = parsed.get("tables", [])
                for t in page_tables:
                    if "page" not in t:
                        t["page"] = page_no
                all_tables.extend(page_tables)

                total_rows = sum(len(t.get("rows", [])) for t in page_tables)
                print(f"[Pattern4] Page {page_no}: {len(page_tables)} tables, "
                      f"{total_rows} rows")

                page_results.append({
                    "page": page_no, "success": True,
                    "tables_count": len(page_tables),
                    "rows_count": total_rows,
                    "method": "hybrid", "pattern": self.name
                })

            except Exception as e:
                print(f"[Pattern4] Page {page_no}: Error: {e}")
                page_results.append({
                    "page": page_no, "success": False,
                    "error": str(e),
                    "method": "hybrid", "pattern": self.name
                })

        # Build result — use full parsed structure if available
        if full_parsed:
            result = full_parsed
            result["tables"] = all_tables
        else:
            result = {"tables": all_tables}

        result["supplier"] = result.get("supplier", supplier)
        result["document_date"] = result.get("document_date", document_date)
        result["page_results"] = page_results

        # ── Post-processing: normalize hyphens ──
        hyphen_count = _normalize_hyphens(result)
        if hyphen_count > 0:
            print(f"[Pattern4] Normalized {hyphen_count} hyphen cells → ''")

        # ── Stage 3: Cross-check (only for text-based PDFs) ──
        if is_reliable and ref_rows_by_page:
            print("[Pattern4] Stage 3: Cross-checking numbers (text-based PDF)...")

            corrections = _cross_check_with_rows(result, ref_rows_by_page)
            if corrections:
                print(f"[Pattern4] Stage 3a: Applied {len(corrections)} number corrections")
                result["corrections"] = corrections
            else:
                print("[Pattern4] Stage 3a: No number corrections needed")

            injections = _inject_missing_rows(result, ref_rows_by_page)
            if injections:
                print(f"[Pattern4] Stage 3b: Injected {len(injections)} missing rows")
                result["injections"] = injections
            else:
                print("[Pattern4] Stage 3b: No missing rows detected")
        else:
            print("[Pattern4] Stage 3: Skipped (scanned PDF or no PyMuPDF data)")

        total_tables = len(all_tables)
        total_rows = sum(len(t.get("rows", [])) for t in all_tables)
        print(f"[Pattern4] Done: {total_tables} tables, {total_rows} rows, "
              f"supplier={supplier}, date={document_date}")

        return result
