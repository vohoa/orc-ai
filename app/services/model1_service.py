"""
OCR AI - Model 1 Service (Two-Step: DeepSeek-OCR + Qwen3-VL)
Step 1: DeepSeek-OCR extracts text from image to Markdown
Step 2: Qwen3-VL converts Markdown to structured JSON
"""
import time
import asyncio
from typing import Dict, Any, List, Set

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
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


# Step 1: OCR Prompt for DeepSeek-OCR (extract text to Markdown)
OCR_PROMPT = """Extract all text from this document image into Markdown format.
Preserve the structure including:
- Tables (use Markdown table syntax with | separators)
- Headers and sections
- All numbers and prices exactly as shown
- Date formats (YYYY年M月D日)
- Company names and addresses

Output clean Markdown text only. No explanations."""


# Step 2: Conversion Prompt for Qwen3-VL (Markdown to JSON)
CONVERSION_PROMPT = """You are an extraction engine. Return ONLY a valid JSON object (RFC 8259). No markdown, no explanations, no extra text, no code fences.

Input Markdown:
{markdown_text}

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
{
  "supplier": "string",
  "items": [
    {
      "location": "string",
      "product_name": "string",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 0
    }
  ]
}

Now perform the extraction from the provided Markdown and return the JSON object only."""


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


async def process_with_two_step(img_base64: str, page_num: int) -> Dict[str, Any]:
    """
    Process image with two-step approach:
    Step 1: DeepSeek-OCR extracts text to Markdown
    Step 2: Qwen3-VL converts Markdown to structured JSON
    """
    try:
        # Step 1: OCR with DeepSeek-OCR
        print(f"[Model1] Page {page_num} - Step 1: OCR with {settings.model_deepseek_ocr}...")
        ocr_response = await ollama_client.generate_with_image(
            model=settings.model_deepseek_ocr,
            prompt=OCR_PROMPT,
            image_base64=img_base64
        )

        if not ocr_response:
            return {"success": False, "error": "Step 1 failed: No OCR response"}

        print(f"[Model1] Page {page_num} - Step 1 complete: {len(ocr_response)} chars extracted")

        # Step 2: Convert Markdown to JSON with Qwen3-VL
        print(f"[Model1] Page {page_num} - Step 2: Convert to JSON with {settings.model_qwen}...")
        conversion_prompt = CONVERSION_PROMPT.format(markdown_text=ocr_response)
        json_response = await ollama_client.generate_text(
            model=settings.model_qwen,
            prompt=conversion_prompt,
            format=OUTPUT_SCHEMA
        )

        if json_response:
            json_data = extract_json_from_response(json_response)
            if json_data:
                # Validate the extracted data
                validated = validate_extracted_data(json_data)
                validated["page_number"] = page_num
                validated["extraction_method"] = "two_step"
                validated["ocr_text_length"] = len(ocr_response)
                validated["raw_response_length"] = len(json_response)

                return {"success": True, "data": validated}
            else:
                # Fallback: save raw response
                return {
                    "success": True,
                    "data": {
                        "page_number": page_num,
                        "raw_response": json_response,
                        "ocr_text": ocr_response[:500],  # First 500 chars for debugging
                        "parsed": markdown_to_json(json_response),
                        "extraction_method": "two_step",
                        "validation_issues": [{"type": "ParseError", "detail": "Could not parse JSON from response"}]
                    }
                }

        return {"success": False, "error": "Step 2 failed: No JSON response"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_pdf_model1(pdf_bytes: bytes) -> ProcessingResponse:
    """
    Process PDF using two-step approach:
    1. Convert each PDF page to PNG
    2. Step 1: DeepSeek-OCR extracts Markdown from image
    3. Step 2: Qwen3-VL converts Markdown to structured JSON
    4. Validate extracted data

    Args:
        pdf_bytes: PDF file content

    Returns:
        ProcessingResponse with extracted and validated data
    """
    start_time = time.time()

    try:
        # Convert PDF to images
        print(f"[Model1] Converting PDF to images at {settings.pdf_dpi} DPI...")
        images = pdf_to_images(pdf_bytes)

        if not images:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No pages found in PDF"
            )

        print(f"[Model1] Found {len(images)} page(s). Processing with two-step approach...")
        print(f"[Model1] Step 1: {settings.model_deepseek_ocr} | Step 2: {settings.model_qwen}")

        all_extracted_data = []
        total_valid_items = 0
        total_issues = 0

        # Process each page with two-step approach
        for i, (_, img_base64) in enumerate(images):
            page_num = i + 1
            print(f"[Model1] Processing page {page_num}/{len(images)}...")

            # Retry logic for stability
            max_retries = 3
            result = {"success": False, "error": "No attempts made"}

            for attempt in range(max_retries):
                result = await process_with_two_step(img_base64, page_num)

                if result["success"]:
                    # Check if we got valid items
                    valid_count = result.get("data", {}).get("valid_count", 0)
                    if valid_count > 0 or attempt == max_retries - 1:
                        break
                    else:
                        print(f"[Model1] Page {page_num} attempt {attempt + 1}: No valid items, retrying...")

                print(f"[Model1] Page {page_num} attempt {attempt + 1} failed: {result.get('error')}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(5)

            if result["success"]:
                data = result["data"]
                all_extracted_data.append(data)
                total_valid_items += data.get("valid_count", 0)
                total_issues += len(data.get("validation_issues", []))
            else:
                all_extracted_data.append({
                    "page_number": page_num,
                    "error": result.get("error")
                })

            print(f"[Model1] Page {page_num} completed - valid items: {result.get('data', {}).get('valid_count', 0)}")

            # Delay between pages to avoid connection overload
            if i < len(images) - 1:
                await asyncio.sleep(2)

        processing_time = time.time() - start_time

        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data={
                "pages": all_extracted_data,
                "total_pages": len(all_extracted_data),
                "total_valid_items": total_valid_items,
                "total_validation_issues": total_issues,
                "extraction_method": "two_step"
            },
            metadata=ProcessingMetadata(
                model_used=f"{settings.model_deepseek_ocr} + {settings.model_qwen}",
                processing_time_seconds=round(processing_time, 2),
                pages_processed=len(all_extracted_data),
                pdf_dpi=settings.pdf_dpi
            )
        )

    except TimeoutError as e:
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=str(e),
            metadata=ProcessingMetadata(
                model_used=f"{settings.model_deepseek_ocr} + {settings.model_qwen}",
                processing_time_seconds=round(time.time() - start_time, 2),
                pages_processed=0,
                pdf_dpi=settings.pdf_dpi
            )
        )
    except Exception as e:
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=f"Processing error: {str(e)}"
        )
