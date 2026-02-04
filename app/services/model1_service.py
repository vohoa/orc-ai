"""
OCR AI - Model 1 Service (Two-Step: PDFPlumber + Qwen3-VL)
Step 1: PDFPlumber extracts text from PDF
Step 2: Qwen3-VL converts text to structured JSON
"""
import time
import pdfplumber
from io import BytesIO
from typing import Dict, Any, List, Set

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.json_converter import extract_json_from_response, markdown_to_json
from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus


# Valid products (exact match required)
VALID_PRODUCTS: Set[str] = {"ハイオク", "レギュラー", "灯油", "軽油", "A重油", "ＬＳＡ"}

# Valid period columns
VALID_PERIODS: Set[str] = {"5/1-2", "5/3-7", "5/8-9"}


# JSON Schema for Ollama structured outputs
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "supplier": {
            "type": "string",
            "description": "Sender company/branch name"
        },
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "product_name": {"type": "string"},
                    "period_from": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                    "period_to": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                    "unit_price": {"type": "number"}
                },
                "required": ["location", "product_name", "period_from", "period_to", "unit_price"]
            }
        }
    },
    "required": ["supplier", "items"]
}


# Conversion Prompt for Qwen3-VL (Text to JSON)
CONVERSION_PROMPT = """You are an extraction engine. Return ONLY a valid JSON object (RFC 8259). No markdown, no explanations, no extra text, no code fences.

Input Text:
{text}

Task:
1) Extract the supplier name (the sender company/branch) into supplier.
- Use the sender name from the header/top area (sender side).
- If multiple candidates exist, prefer the most complete name containing "株式会社" and/or a branch like "支店".
- If you cannot determine it confidently, set supplier to an empty string "".
- Do NOT use the recipient name (御中 indicates recipient, not sender).

2) Extract the price tables into items using these rules:
- Create one record per: (location = 出荷地) x (product) x (period column).
- Allowed products (exactly these): ハイオク, レギュラー, 灯油, 軽油, A重油, ＬＳＡ.
- Allowed periods (exactly these columns): 5/1-2, 5/3-7, 5/8-9.
- Do not assign prices across different locations; only take prices from the same row as the location name.
- If you are uncertain about alignment, skip the item.

3) Normalize dates:
- Determine year from the document date formatted like YYYY年M月D日 (e.g., 2025年5月7日 => year=2025).
- Convert each period column into ISO dates:
  - 5/1-2 => period_from = "YYYY-05-01", period_to = "YYYY-05-02"
  - 5/3-7 => period_from = "YYYY-05-03", period_to = "YYYY-05-07"
  - 5/8-9 => period_from = "YYYY-05-08", period_to = "YYYY-05-09"

4) Prices:
- unit_price must be a JSON number (e.g., 145.7), not a string.
- If the price cell is blank, missing, unreadable, or equals "-", SKIP that record (do not output an item).
- Do not guess or infer missing values.

Output constraints:
- Output must match the schema exactly; do not add any extra keys.
- items must be a flat array (do not nest/group by location or product).

Required JSON shape:
{{
  "supplier": "string",
  "items": [
    {{
      "location": "string",
      "product_name": "string",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 0
    }}
  ]
}}

Now perform the extraction from the provided text and return the JSON object only."""


def validate_extracted_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate extracted data and filter invalid items.

    Returns:
        Dict with validated data and validation issues
    """
    issues = []
    valid_items = []

    # Check supplier - reject if contains "御中" (recipient marker)
    supplier = data.get("supplier", "")
    if "御中" in supplier:
        issues.append({
            "type": "InvalidSupplier",
            "detail": f"Supplier contains '御中' (recipient marker): {supplier}"
        })
        supplier = ""  # Clear invalid supplier

    items = data.get("items", [])

    for i, item in enumerate(items):
        item_issues = []

        # Validate product_name
        product_name = item.get("product_name", "")
        if product_name not in VALID_PRODUCTS:
            item_issues.append(f"Invalid product_name: {product_name}")

        # Validate unit_price is a number (not null, not string)
        unit_price = item.get("unit_price")
        if unit_price is None:
            item_issues.append("unit_price is null")
        elif not isinstance(unit_price, (int, float)):
            item_issues.append(f"unit_price is not a number: {type(unit_price)}")

        # Validate location exists
        location = item.get("location", "")
        if not location:
            item_issues.append("location is empty")

        # Validate date format
        period_from = item.get("period_from", "")
        period_to = item.get("period_to", "")
        if not period_from or len(period_from) != 10:
            item_issues.append(f"Invalid period_from: {period_from}")
        if not period_to or len(period_to) != 10:
            item_issues.append(f"Invalid period_to: {period_to}")

        if item_issues:
            issues.append({
                "type": "InvalidItem",
                "index": i,
                "detail": "; ".join(item_issues),
                "item": item
            })
        else:
            valid_items.append(item)

    return {
        "supplier": supplier,
        "items": valid_items,
        "validation_issues": issues,
        "original_count": len(items),
        "valid_count": len(valid_items)
    }


def extract_text_from_pdf(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Extract text from PDF using pdfplumber.

    Returns:
        List of dicts with page_number and text for each page
    """
    pages_text = []
    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            # Also try to extract tables
            tables = page.extract_tables() or []
            table_text = ""
            for table in tables:
                for row in table:
                    if row:
                        table_text += " | ".join([str(cell) if cell else "" for cell in row]) + "\n"

            combined_text = text
            if table_text:
                combined_text += "\n\n[Tables]\n" + table_text

            pages_text.append({
                "page_number": i + 1,
                "text": combined_text,
                "text_length": len(combined_text)
            })
    return pages_text


async def process_page_with_llm(text: str, page_num: int) -> Dict[str, Any]:
    """
    Process extracted text with Qwen3-VL to convert to structured JSON.
    """
    try:
        if not text or len(text.strip()) < 10:
            return {"success": False, "error": "No text extracted from page"}

        print(f"[Model1] Page {page_num} - Converting text to JSON with {settings.model_qwen}...")
        conversion_prompt = CONVERSION_PROMPT.format(text=text)
        json_response = await ollama_client.generate_text(
            model=settings.model_qwen,
            prompt=conversion_prompt
            # Note: format parameter removed - qwen3-vl doesn't support structured output for text-only
        )

        if json_response:
            json_data = extract_json_from_response(json_response)
            if json_data:
                # Validate the extracted data
                validated = validate_extracted_data(json_data)
                validated["page_number"] = page_num
                validated["extraction_method"] = "pdfplumber_llm"
                validated["text_length"] = len(text)
                validated["raw_response_length"] = len(json_response)

                return {"success": True, "data": validated}
            else:
                # Fallback: save raw response
                return {
                    "success": True,
                    "data": {
                        "page_number": page_num,
                        "raw_response": json_response,
                        "extracted_text": text[:500],
                        "parsed": markdown_to_json(json_response),
                        "extraction_method": "pdfplumber_llm",
                        "validation_issues": [{"type": "ParseError", "detail": "Could not parse JSON from response"}]
                    }
                }

        return {"success": False, "error": "No JSON response from LLM"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_pdf_model1(pdf_bytes: bytes) -> ProcessingResponse:
    """
    Process PDF using two-step approach:
    1. PDFPlumber extracts text from PDF
    2. Qwen3-VL converts text to structured JSON
    3. Validate extracted data

    Args:
        pdf_bytes: PDF file content

    Returns:
        ProcessingResponse with extracted and validated data
    """
    start_time = time.time()

    try:
        # Step 1: Extract text from PDF using pdfplumber
        print(f"[Model1] Step 1: Extracting text from PDF with pdfplumber...")
        pages = extract_text_from_pdf(pdf_bytes)

        if not pages:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No pages found in PDF"
            )

        print(f"[Model1] Found {len(pages)} page(s). Processing with {settings.model_qwen}...")

        all_extracted_data = []
        total_valid_items = 0
        total_issues = 0

        # Step 2: Process each page with LLM
        for page_info in pages:
            page_num = page_info["page_number"]
            text = page_info["text"]
            print(f"[Model1] Processing page {page_num}/{len(pages)} ({page_info['text_length']} chars)...")

            result = await process_page_with_llm(text, page_num)

            if result["success"]:
                data = result["data"]
                all_extracted_data.append(data)
                total_valid_items += data.get("valid_count", 0)
                total_issues += len(data.get("validation_issues", []))
                print(f"[Model1] Page {page_num} completed - valid items: {data.get('valid_count', 0)}")
            else:
                print(f"[Model1] Page {page_num} failed: {result.get('error')} - skipping")
                all_extracted_data.append({
                    "page_number": page_num,
                    "error": result.get("error")
                })

        processing_time = time.time() - start_time

        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data={
                "pages": all_extracted_data,
                "total_pages": len(all_extracted_data),
                "total_valid_items": total_valid_items,
                "total_validation_issues": total_issues,
                "extraction_method": "pdfplumber_llm"
            },
            metadata=ProcessingMetadata(
                model_used=settings.model_qwen,
                processing_time_seconds=round(processing_time, 2),
                pages_processed=len(all_extracted_data),
                pdf_dpi=0  # Not using images
            )
        )

    except TimeoutError as e:
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=str(e),
            metadata=ProcessingMetadata(
                model_used=settings.model_qwen,
                processing_time_seconds=round(time.time() - start_time, 2),
                pages_processed=0,
                pdf_dpi=0
            )
        )
    except Exception as e:
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=f"Processing error: {str(e)}"
        )
