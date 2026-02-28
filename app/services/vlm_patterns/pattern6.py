"""
OCR AI - VLM Pattern 6: Items-Based Price Extraction (test6 format)

Pipeline: PDF → Images (400 DPI) → VLM → Items JSON

Designed for fuel price documents with:
- 出荷基地 (location): e.g. 富山(油), 金沢, 福井
- 油種 (product): 灯油, 軽油, A重油, LSA重油
- Date-range columns: 1~2, 3~4, 5~9, 10~11, 12~16, 17~18
- Each location has multiple product rows underneath

Output: flat items array (same as pattern1-5)
No PyMuPDF. No cross-checking. Pure VLM extraction.
"""

import base64
import json
import re
from typing import Dict, Any, List, Optional

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.vlm_patterns.base import BaseVLMPattern


# ──────────────────────────────────────────────
# Prompt for VLM
# ──────────────────────────────────────────────

JSON_EXTRACTION_PROMPT = """Extract ALL data from this fuel price document image into JSON.

This document has a price table with:
- 出荷基地 (location/base) column: e.g. 富山(油), 金沢, 福井
  Each location has multiple product rows underneath
- 油種 (product/fuel type) column: e.g. 灯油, 軽油, A重油, LSA重油
- Date-range columns as headers: e.g. 1〜2, 3〜4, 5〜9, 10〜11, 12〜16, 17〜18
  These represent day ranges within a month
- Each cell contains a unit price (e.g. 96.1)

OUTPUT FORMAT:
{
  "supplier": "supplier/sender company name (the company that ISSUED this document, NOT the recipient with 御中/様/殿)",
  "document_date": "YYYY-MM-DD",
  "items": [
    {
      "location": "出荷基地 name",
      "product_name": "油種 name",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 96.1
    }
  ]
}

RULES:
1. Create ONE item for EACH cell that has a numeric price
2. Date-range conversion (example for April 2025):
   - "1〜2" or "1~2" → period_from="2025-04-01", period_to="2025-04-02"
   - "3〜4" or "3~4" → period_from="2025-04-03", period_to="2025-04-04"
   - "5〜9" → period_from="2025-04-05", period_to="2025-04-09"
   - "10〜11" → period_from="2025-04-10", period_to="2025-04-11"
   - "12〜16" → period_from="2025-04-12", period_to="2025-04-16"
   - "17〜18" → period_from="2025-04-17", period_to="2025-04-18"
3. Extract YEAR and MONTH from document context (令和7年=2025年, 令和6年=2024年)
4. "unit_price": numeric value only (not string)
5. Skip empty cells or "-" — do NOT create items for them
6. Each 出荷基地 spans multiple 油種 rows — carry the location down
7. Do NOT merge or skip any rows. Every product row must be extracted individually.
8. supplier = the company that ISSUED this document (often with stamp/印)
   NOT the recipient (with 御中/様/殿)
9. Normalize fullwidth characters: Ａ重油→A重油, ＬＳＡ→LSA (use halfwidth in product_name)
10. Remove ideographic spaces in product names: 灯　油→灯油

Return JSON only:"""


# ──────────────────────────────────────────────
# PDF → Images
# ──────────────────────────────────────────────

def _pdf_to_images(pdf_bytes: bytes, dpi: int = 400) -> List[bytes]:
    """Convert PDF bytes to list of PNG image bytes, one per page."""
    import fitz  # PyMuPDF — used ONLY for rendering, not text extraction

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

def _extract_json_from_response(response_text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON from VLM response, handling markdown code blocks and truncation."""
    if not response_text:
        return None

    text = response_text.strip()

    # Remove markdown code block if present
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

    # Try to find complete JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # Try truncation recovery
    return _recover_truncated_json(text)


def _recover_truncated_json(text: str) -> Optional[Dict]:
    """Recover truncated JSON by cutting back to the last complete item."""
    start = text.find("{")
    if start == -1:
        return None

    json_text = text[start:]

    closing_positions = []
    in_string = False
    escape_next = False

    for i, ch in enumerate(json_text):
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == '}':
            closing_positions.append(i)

    if not closing_positions:
        return None

    for cut_pos in reversed(closing_positions):
        candidate = json_text[:cut_pos + 1].rstrip()
        if candidate.endswith(","):
            candidate = candidate[:-1]

        stack = []
        in_str = False
        esc = False
        for ch in candidate:
            if esc:
                esc = False
                continue
            if ch == '\\' and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch in ('{', '['):
                stack.append(ch)
            elif ch == '}' and stack and stack[-1] == '{':
                stack.pop()
            elif ch == ']' and stack and stack[-1] == '[':
                stack.pop()

        closing = ""
        for opener in reversed(stack):
            closing += "}" if opener == "{" else "]"

        try:
            result = json.loads(candidate + closing)
            items_count = len(result.get("items", []))
            print(f"[VLM/pattern6] Recovered truncated JSON: {items_count} items")
            return result
        except json.JSONDecodeError:
            continue

    return None


# ──────────────────────────────────────────────
# Per-page VLM processing
# ──────────────────────────────────────────────

async def _process_page_to_json(
    img_base64: str,
    model: str,
    page_no: int = 1,
) -> Dict[str, Any]:
    """Process a single page image to JSON via VLM."""
    try:
        response = await ollama_client.generate_with_image(
            model=model,
            prompt=JSON_EXTRACTION_PROMPT,
            image_base64=img_base64,
            stream=True,
            options={"num_predict": 8192}
        )

        if not response:
            return {"success": False, "error": "VLM returned empty response"}

        json_data = _extract_json_from_response(response)
        if json_data:
            return {"success": True, "data": json_data}

        print(f"[VLM/pattern6] Page {page_no}: Could not parse JSON")
        print(f"[VLM/pattern6] Raw response (first 500 chars): {response[:500]}")
        return {
            "success": False,
            "error": "No valid JSON in VLM response",
            "raw_response": response[:1000],
        }

    except Exception as e:
        return {"success": False, "error": str(e)}


# ──────────────────────────────────────────────
# Post-processing: sanitize items
# ──────────────────────────────────────────────

UNICODE_FIXES = {
    "\u039d": "\uff2e",
    "\u039f": "\uff2f",
    "\u03a1": "\uff30",
    "\u03a4": "\uff34",
    "\u03a7": "\uff38",
    "\u03a5": "\uff39",
    "\u0396": "\uff3a",
}

CHAR_FIXES = {
    "轻油": "軽油",
    "经济": "経済",
}

# Fullwidth → halfwidth for product names
FULLWIDTH_MAP = {
    "Ａ": "A", "Ｂ": "B", "Ｃ": "C", "Ｄ": "D", "Ｅ": "E",
    "Ｆ": "F", "Ｇ": "G", "Ｈ": "H", "Ｉ": "I", "Ｊ": "J",
    "Ｋ": "K", "Ｌ": "L", "Ｍ": "M", "Ｎ": "N", "Ｏ": "O",
    "Ｐ": "P", "Ｑ": "Q", "Ｒ": "R", "Ｓ": "S", "Ｔ": "T",
    "Ｕ": "U", "Ｖ": "V", "Ｗ": "W", "Ｘ": "X", "Ｙ": "Y",
    "Ｚ": "Z",
}


def _fix_unicode(text: str) -> str:
    for wrong, correct in UNICODE_FIXES.items():
        text = text.replace(wrong, correct)
    return text


def _fix_chars(text: str) -> str:
    for wrong, correct in CHAR_FIXES.items():
        text = text.replace(wrong, correct)
    return text


def _normalize_product_name(name: str) -> str:
    """Normalize product name: fullwidth→halfwidth, remove ideographic spaces."""
    # Fullwidth Latin → halfwidth
    for fw, hw in FULLWIDTH_MAP.items():
        name = name.replace(fw, hw)
    # Remove ideographic space (U+3000)
    name = name.replace("\u3000", "")
    # Normalize regular whitespace
    name = " ".join(name.split())
    return name.strip()


def _sanitize_items(data: Dict[str, Any]) -> Dict[str, Any]:
    """Post-process VLM extraction results."""
    if "items" not in data or not isinstance(data["items"], list):
        return data

    cleaned_items = []
    removed_count = 0

    for item in data["items"]:
        if not isinstance(item, dict):
            removed_count += 1
            continue

        if item.get("unit_price") is None:
            removed_count += 1
            continue

        # Convert string unit_price to float
        if isinstance(item.get("unit_price"), str):
            try:
                cleaned = (item["unit_price"]
                           .replace(",", "")
                           .replace("¥", "")
                           .replace("円", "")
                           .strip())
                if cleaned in ("-", "–", "―", "ー", ""):
                    removed_count += 1
                    continue
                item["unit_price"] = float(cleaned)
            except (ValueError, TypeError):
                removed_count += 1
                continue

        # Fix Unicode + whitespace in location
        if "location" in item and isinstance(item["location"], str):
            item["location"] = _fix_unicode(item["location"]).strip()
            # Normalize fullwidth parentheses in location
            item["location"] = (item["location"]
                                .replace("（", "(")
                                .replace("）", ")"))

        # Normalize product_name
        if "product_name" in item and isinstance(item["product_name"], str):
            item["product_name"] = _normalize_product_name(
                _fix_chars(_fix_unicode(item["product_name"]))
            )

        # Strip whitespace
        for field in ("location", "product_name", "period_from", "period_to"):
            if field in item and isinstance(item[field], str):
                item[field] = item[field].strip()

        # Validate/fix date format
        for date_field in ("period_from", "period_to"):
            val = item.get(date_field, "")
            if val and not re.match(r'^\d{4}-\d{2}-\d{2}$', val):
                fixed = val.replace("/", "-")
                if re.match(r'^\d{4}-\d{1,2}-\d{1,2}$', fixed):
                    parts = fixed.split("-")
                    item[date_field] = f"{parts[0]}-{parts[1]:0>2}-{parts[2]:0>2}"

        cleaned_items.append(item)

    if removed_count > 0:
        print(f"[VLM/pattern6] Sanitize: removed {removed_count} invalid items")

    data["items"] = cleaned_items
    return data


# ──────────────────────────────────────────────
# Pattern Class
# ──────────────────────────────────────────────

class VLMPattern6(BaseVLMPattern):
    """
    VLM Pattern 6: Items-based extraction for 出荷基地+油種 tables.

    Pipeline: PDF → Images (400 DPI) → VLM → Items JSON

    Designed for documents with:
    - 出荷基地 (location) spanning product rows
    - 油種 column: 灯油, 軽油, A重油, LSA重油
    - Date-range columns: 1~2, 3~4, 5~9, 10~11, etc.
    """

    name = "pattern6"
    description = "VLM items extraction (出荷基地 + 油種 + date-range columns)"

    async def extract(
        self,
        pdf_bytes: bytes,
        model: str = None,
    ) -> Dict[str, Any]:
        model = model or settings.model_qwen_vl
        print(f"[VLM/pattern6] Starting VLM items extraction with {model}...")

        # Step 1: PDF → Images
        try:
            dpi = settings.pdf_dpi
            images = _pdf_to_images(pdf_bytes, dpi=dpi)
            print(f"[VLM/pattern6] Converted PDF to {len(images)} images at {dpi} DPI")
        except Exception as e:
            print(f"[VLM/pattern6] PDF to image conversion failed: {e}")
            return {
                "supplier": None,
                "document_date": None,
                "items": [],
                "page_results": [{
                    "page": 1,
                    "success": False,
                    "error": f"PDF conversion failed: {str(e)}",
                    "method": model,
                    "pattern": "vlm_pattern6"
                }]
            }

        # Step 2: Process each page through VLM
        all_items = []
        supplier = None
        document_date = None
        page_results = []

        for page_no, img_bytes in enumerate(images, start=1):
            print(f"[VLM/pattern6] Processing page {page_no}/{len(images)} "
                  f"with {model}...")

            img_b64 = base64.b64encode(img_bytes).decode("utf-8")

            result = await _process_page_to_json(
                img_base64=img_b64,
                model=model,
                page_no=page_no,
            )

            if result["success"]:
                page_data = result["data"]

                if not supplier and page_data.get("supplier"):
                    supplier = page_data["supplier"]
                if not document_date and page_data.get("document_date"):
                    document_date = page_data["document_date"]

                page_items = page_data.get("items", [])
                all_items.extend(page_items)

                print(f"[VLM/pattern6] Page {page_no}: "
                      f"{len(page_items)} items extracted")

                page_results.append({
                    "page": page_no,
                    "success": True,
                    "items_count": len(page_items),
                    "method": model,
                    "pattern": "vlm_pattern6"
                })
            else:
                print(f"[VLM/pattern6] Page {page_no}: {result['error']}")
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "error": result["error"],
                    "raw_response": result.get("raw_response"),
                    "method": model,
                    "pattern": "vlm_pattern6"
                })

        # Step 3: Build combined result
        combined = {
            "supplier": supplier,
            "document_date": document_date,
            "items": all_items,
            "page_results": page_results,
        }

        # Step 4: Sanitize items
        combined = _sanitize_items(combined)

        total_items = len(combined["items"])
        print(f"[VLM/pattern6] Done: {total_items} items, "
              f"supplier={supplier}, date={document_date}")

        return combined
