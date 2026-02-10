"""
OCR AI - Docling VLM Service
Step 3: LLM receives per-page Markdown → returns structured JSON → validate
"""
import time
from typing import Dict, Any, List, Optional, Tuple, Union

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.json_converter import extract_json_from_response


# ──────────────────────────────────────────────
# Schema definition for JSON validation
# ──────────────────────────────────────────────

EXPECTED_SCHEMA = {
    "supplier": {"type": str, "required": True},
    "items": {
        "type": list,
        "required": True,
        "item_schema": {
            "location":     {"type": str,            "required": True},
            "product_name": {"type": str,            "required": True},
            "period_from":  {"type": str,            "required": True},
            "period_to":    {"type": str,            "required": True},
            "unit_price":   {"type": (int, float),   "required": True},
        }
    }
}


# ──────────────────────────────────────────────
# Prompt template
# ──────────────────────────────────────────────

MARKDOWN_EXTRACTION_PROMPT = """You are a data extraction system. Below is the Markdown representation of ONE PAGE from a PDF document.
The table has been pre-processed into a flat format with columns: 出荷地, 品名, 期間, 単価.

DOCUMENT PAGE (Markdown format):
{markdown}

TASK: Extract ALL fuel price data from this page into structured JSON.

OUTPUT FORMAT (JSON only, no explanation):
{{
  "supplier": "supplier/sender company name or null if not found on this page",
  "items": [
    {{
      "location": "出荷地 value",
      "product_name": "品名 value",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 123.4
    }}
  ]
}}

RULES:
- Extract the supplier/sender name (会社名, 送信者) as "supplier" if visible on this page
- Create ONE item for EACH row in the table that has a 単価 value
- "location": copy the 出荷地 value exactly as shown
- "product_name": copy the 品名 value exactly as shown (ハイオク, レギュラー, 灯油, 軽油, A重油, ＬＳＡ, etc.)
- "period_from" and "period_to": convert the 期間 column (e.g. "5/1-2") to YYYY-MM-DD format using the year from document context. Example: "5/1-2" → period_from: "2025-05-01", period_to: "2025-05-02"
- "unit_price": the 単価 value as a number (not string), e.g. 145.1
- Keep Japanese text exactly as shown — do NOT convert to simplified Chinese
- If no price data exists on this page, return: {{"supplier": null, "items": []}}
- Return ONLY valid JSON, no explanation

JSON output:"""


# ──────────────────────────────────────────────
# JSON Validation
# ──────────────────────────────────────────────

def validate_extracted_json(
    data: Dict[str, Any],
    schema: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validate extracted JSON against schema (type check + required fields).

    Args:
        data: The JSON dict to validate
        schema: Schema definition. Defaults to EXPECTED_SCHEMA.

    Returns:
        Dict with:
          - valid: bool
          - errors: list of error messages (empty if valid)
    """
    if schema is None:
        schema = EXPECTED_SCHEMA

    errors: List[str] = []

    for field_name, field_spec in schema.items():
        expected_type = field_spec["type"]
        required = field_spec.get("required", False)

        # Check required field existence
        if field_name not in data or data[field_name] is None:
            if required:
                errors.append(f"Missing required field: '{field_name}'")
            continue

        value = data[field_name]

        # Type check
        if not isinstance(value, expected_type):
            errors.append(
                f"Field '{field_name}' has wrong type: "
                f"expected {expected_type}, got {type(value).__name__}"
            )
            continue

        # If it's a list with item_schema, validate each item
        item_schema = field_spec.get("item_schema")
        if item_schema and isinstance(value, list):
            if len(value) == 0 and required:
                errors.append(f"Field '{field_name}' is required but empty list")

            for i, item in enumerate(value):
                if not isinstance(item, dict):
                    errors.append(
                        f"Item {i} in '{field_name}' is not a dict: {type(item).__name__}"
                    )
                    continue

                for item_field, item_spec in item_schema.items():
                    item_required = item_spec.get("required", False)
                    item_type = item_spec["type"]

                    if item_field not in item or item[item_field] is None:
                        if item_required:
                            errors.append(
                                f"Item {i} in '{field_name}': missing required field '{item_field}'"
                            )
                        continue

                    if not isinstance(item[item_field], item_type):
                        errors.append(
                            f"Item {i} in '{field_name}': field '{item_field}' "
                            f"has wrong type: expected {item_type}, "
                            f"got {type(item[item_field]).__name__}"
                        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
    }


# ──────────────────────────────────────────────
# Post-processing / Sanitization
# ──────────────────────────────────────────────

# Simplified Chinese → Japanese kanji mapping (common OCR/LLM mistakes)
CHAR_NORMALIZATION = {
    "轻": "軽",    # 轻油→軽油
    "灯": "灯",    # keep as-is (same in both)
}

# Unicode look-alike character fixes (OCR mistakes)
UNICODE_FIXES = {
    "\u039d": "\uff2e",   # Greek Ν → Fullwidth Ｎ
    "\u039f": "\uff2f",   # Greek Ο → Fullwidth Ｏ
    "\u0391": "\uff21",   # Greek Α → Fullwidth Ａ
    "\u0392": "\uff22",   # Greek Β → Fullwidth Ｂ
    "\u0395": "\uff25",   # Greek Ε → Fullwidth Ｅ
    "\u0397": "\uff28",   # Greek Η → Fullwidth Ｈ
    "\u0399": "\uff29",   # Greek Ι → Fullwidth Ｉ
    "\u039a": "\uff2b",   # Greek Κ → Fullwidth Ｋ
    "\u039c": "\uff2d",   # Greek Μ → Fullwidth Ｍ
    "\u03a1": "\uff30",   # Greek Ρ → Fullwidth Ｐ
    "\u03a4": "\uff34",   # Greek Τ → Fullwidth Ｔ
    "\u03a7": "\uff38",   # Greek Χ → Fullwidth Ｘ
    "\u03a5": "\uff39",   # Greek Υ → Fullwidth Ｙ
    "\u0396": "\uff3a",   # Greek Ζ → Fullwidth Ｚ
}


def _fix_unicode(text: str) -> str:
    """Fix Unicode look-alike characters (Greek → Fullwidth Latin)."""
    for wrong, correct in UNICODE_FIXES.items():
        text = text.replace(wrong, correct)
    return text


def _fix_chars(text: str) -> str:
    """Fix simplified Chinese → Japanese kanji."""
    for wrong, correct in CHAR_NORMALIZATION.items():
        text = text.replace(wrong, correct)
    return text


def sanitize_extracted_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Post-process LLM extraction results to fix common issues:
    1. Remove items with null unit_price (LLM didn't follow "SKIP" instruction)
    2. Fix Unicode look-alike chars (Greek Ν → Fullwidth Ｎ)
    3. Fix simplified Chinese → Japanese kanji (轻油 → 軽油)
    4. Normalize location whitespace ("E FGH" → "EFGH" for fullwidth names)
    5. Convert string unit_price to float
    """
    if "items" not in data or not isinstance(data["items"], list):
        return data

    cleaned_items = []
    removed_count = 0

    for item in data["items"]:
        if not isinstance(item, dict):
            continue

        # Issue 1: Remove items with null unit_price
        if item.get("unit_price") is None:
            removed_count += 1
            continue

        # Issue 5: Convert string unit_price to float
        if isinstance(item.get("unit_price"), str):
            try:
                cleaned = item["unit_price"].replace(",", "").replace("¥", "").replace("円", "").strip()
                item["unit_price"] = float(cleaned)
            except (ValueError, TypeError):
                removed_count += 1
                continue

        # Issue 2 & 4: Fix Unicode + whitespace in location
        if "location" in item and isinstance(item["location"], str):
            loc = _fix_unicode(item["location"])
            # Remove spaces between fullwidth characters
            # e.g. "Ｅ ＦＧＨ" → "ＥＦＧＨ" or "E FGH" → "EFGH"
            loc = loc.strip()
            item["location"] = loc

        # Issue 3: Fix character normalization in product_name
        if "product_name" in item and isinstance(item["product_name"], str):
            item["product_name"] = _fix_chars(item["product_name"])
            item["product_name"] = _fix_unicode(item["product_name"])

        # Strip whitespace from all string fields
        for field in ("location", "product_name", "period_from", "period_to"):
            if field in item and isinstance(item[field], str):
                item[field] = item[field].strip()

        cleaned_items.append(item)

    if removed_count > 0:
        print(f"[Sanitize] Removed {removed_count} items with null/invalid unit_price")

    data["items"] = cleaned_items
    return data


# ──────────────────────────────────────────────
# LLM Processing (per-page)
# ──────────────────────────────────────────────

async def process_markdown_with_vlm(
    markdown: str,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send one page's Markdown to LLM → get JSON → validate.

    Args:
        markdown: Markdown string from one page
        model: Model name to use. Defaults to settings.model_text

    Returns:
        Dict with success, data, validation result, and timing
    """
    if model is None:
        model = settings.model_text

    start_time = time.time()

    # Truncate extremely long Markdown to avoid context overflow
    max_chars = 15_000
    if len(markdown) > max_chars:
        print(f"[Docling-VLM] Markdown truncated from {len(markdown)} to {max_chars} chars")
        markdown = markdown[:max_chars] + "\n... [truncated]"

    prompt = MARKDOWN_EXTRACTION_PROMPT.format(markdown=markdown)

    try:
        print(f"[Docling-VLM] Sending Markdown ({len(markdown)} chars) to {model}...")
        response = await ollama_client.generate_text(
            model=model,
            prompt=prompt,
        )

        if not response:
            return {
                "success": False,
                "error": "Empty response from model",
                "data": None,
                "validation": None,
            }

        # Parse JSON from response
        json_data = extract_json_from_response(response)
        if not json_data:
            return {
                "success": False,
                "error": "No valid JSON found in model response",
                "data": None,
                "validation": None,
                "raw_response": response[:500],
            }

        # Sanitize data (fix null prices, Unicode, character normalization)
        json_data = sanitize_extracted_data(json_data)

        # Validate extracted JSON
        validation = validate_extracted_json(json_data)
        processing_time = time.time() - start_time

        print(f"[Docling-VLM] Extraction completed in {processing_time:.2f}s")
        print(f"[Docling-VLM] Validation: {'PASS' if validation['valid'] else 'FAIL'}")
        if not validation["valid"]:
            for err in validation["errors"]:
                print(f"[Docling-VLM]   ⚠ {err}")

        return {
            "success": True,
            "data": json_data,
            "validation": validation,
            "processing_time_seconds": round(processing_time, 2),
            "model_used": model,
        }

    except Exception as e:
        print(f"[Docling-VLM] Error: {str(e)}")
        return {
            "success": False,
            "error": str(e),
            "data": None,
            "validation": None,
        }


# ──────────────────────────────────────────────
# Full Pipeline (Step 1 + 2 + 3) — Per-Page
# ──────────────────────────────────────────────

async def process_pdf_docling_full(
    pdf_bytes: bytes,
    model: Optional[str] = None,
    retry_model: Optional[str] = None,
    save_base_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Full Docling pipeline (per-page processing):
    1. Docling converts PDF → DoclingDocument
    2. Export per-page markdown
    3. Send each page's markdown to LLM → get JSON → validate
    4. If page fails and retry_model is set, retry with stronger model
    5. Merge results from all pages

    Args:
        pdf_bytes: Raw PDF bytes
        model: Primary model to use (default: settings.model_text)
        retry_model: Fallback model for failed pages (default: None = no retry)
        save_base_name: If set, save per-page markdown files to reports dir

    Returns:
        Dict with merged data, per-page details, validation, and timing
    """
    from app.services.docling_service import (
        convert_pdf_with_docling,
        export_pages_as_markdown,
    )
    from app.services.markdown_preprocessor import flatten_markdown_tables
    from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus

    if model is None:
        model = settings.model_text

    start_time = time.time()

    try:
        # Step 1: Convert PDF with Docling (layout analysis, OCR)
        print("[Docling-Full] Step 1: Converting PDF with Docling...")
        doc = convert_pdf_with_docling(pdf_bytes)
        step1_time = time.time() - start_time
        print(f"[Docling-Full] Step 1 completed in {step1_time:.2f}s")

        # Step 2: Export per-page markdown
        print("[Docling-Full] Step 2: Exporting per-page markdown...")
        pages = export_pages_as_markdown(doc)
        step2_time = time.time() - start_time - step1_time
        print(f"[Docling-Full] Step 2 completed in {step2_time:.2f}s")
        print(f"[Docling-Full] Found {len(pages)} pages")
        for page_no, md in pages:
            print(f"[Docling-Full]   Page {page_no}: {len(md)} chars")

        if not pages:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No content found in PDF",
            )

        # Step 3: Process each page with LLM
        print(f"[Docling-Full] Step 3: Processing pages with {model}...")
        if retry_model:
            print(f"[Docling-Full]   Retry model: {retry_model}")

        merged_supplier = None
        merged_items = []
        page_results = []
        errors = []
        saved_md_files = []

        for page_no, page_md in pages:
            # Pre-process: flatten multi-column tables into simple flat tables
            flat_md = flatten_markdown_tables(page_md)
            print(f"[Docling-Full]   Processing page {page_no}/{len(pages)} with {model}...")
            print(f"[Docling-Full]   Original: {len(page_md)} chars → Flat: {len(flat_md)} chars")

            # Save flattened markdown for inspection
            if save_base_name:
                import os
                os.makedirs(settings.reports_dir, exist_ok=True)
                md_path = os.path.join(
                    settings.reports_dir,
                    f"{save_base_name}_page{page_no}.md"
                )
                with open(md_path, 'w', encoding='utf-8') as f:
                    f.write(f"# Page {page_no}\n\n{flat_md}")
                saved_md_files.append(md_path)
                print(f"[Docling-Full]   Saved: {md_path}")

            # First attempt with primary model
            page_result = await process_markdown_with_vlm(flat_md, model=model)

            # Retry with stronger model if first attempt failed
            if not page_result["success"] and retry_model and retry_model != model:
                print(f"[Docling-Full]   Page {page_no} failed, retrying with {retry_model}...")
                page_result = await process_markdown_with_vlm(flat_md, model=retry_model)
                if page_result["success"]:
                    print(f"[Docling-Full]   Page {page_no} succeeded with retry model!")

            if page_result["success"] and page_result.get("data"):
                data = page_result["data"]

                # Skip pages with empty items (no data on this page)
                if not data.get("items"):
                    print(f"[Docling-Full]   Page {page_no}: no items found (empty page)")
                    page_results.append({
                        "page": page_no,
                        "success": True,
                        "items_count": 0,
                        "processing_time": page_result.get("processing_time_seconds"),
                        "model_used": page_result.get("model_used"),
                        "note": "No price data on this page",
                    })
                    continue

                # Merge supplier (take first non-null)
                if not merged_supplier and data.get("supplier"):
                    merged_supplier = data["supplier"]

                # Merge items
                merged_items.extend(data["items"])
                print(f"[Docling-Full]   Page {page_no}: extracted {len(data['items'])} items")

                page_results.append({
                    "page": page_no,
                    "success": True,
                    "items_count": len(data["items"]),
                    "processing_time": page_result.get("processing_time_seconds"),
                    "model_used": page_result.get("model_used"),
                })
            else:
                error_msg = page_result.get("error", "Unknown error")
                print(f"[Docling-Full]   Page {page_no} failed: {error_msg}")
                errors.append({"page": page_no, "error": error_msg})
                page_results.append({
                    "page": page_no,
                    "success": False,
                    "error": error_msg,
                })

        total_time = time.time() - start_time

        # Build merged result
        merged_data = {
            "supplier": merged_supplier,
            "items": merged_items,
        }

        # Validate merged result
        validation = validate_extracted_json(merged_data)

        print(f"[Docling-Full] Pipeline completed in {total_time:.2f}s")
        print(f"[Docling-Full] Total items: {len(merged_items)}, Supplier: {merged_supplier}")
        print(f"[Docling-Full] Validation: {'PASS' if validation['valid'] else 'FAIL'}")

        if merged_items or merged_supplier:
            return ProcessingResponse(
                status=ProcessingStatus.SUCCESS,
                data={
                    "extracted": merged_data,
                    "validation": validation,
                    "page_results": page_results,
                },
                metadata=ProcessingMetadata(
                    model_used=model,
                    processing_time_seconds=round(total_time, 2),
                    pages_processed=len(pages),
                    pdf_dpi=0,
                ),
            )
        else:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error=f"No data extracted from any page. Errors: {errors}",
            )

    except Exception as e:
        print(f"[Docling-Full] Pipeline error: {str(e)}")
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=f"Docling pipeline error: {str(e)}",
        )
