"""
OCR AI - VLM JSON Extraction Service
Extract structured JSON from PDF pages using Vision Language Models
"""
import time
from typing import Dict, Any, List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response


# Prompt for JSON extraction
JSON_EXTRACTION_PROMPT = """Extract ALL data from this document image into JSON.

OUTPUT FORMAT:
{
  "supplier": "supplier/sender company name",
  "items": [
    {
      "location": "出荷地 name",
      "product_name": "product name (ハイオク, レギュラー, 灯油, 軽油, etc.)",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 123.4
    }
  ]
}

RULES:
- Extract supplier/sender name as "supplier"
- Create ONE item for EACH unique location + product + price period combination
- "period_from" and "period_to": date range in YYYY-MM-DD format
- "unit_price": numeric value only (not string)
- Keep Japanese text exactly as shown

Return JSON only:"""


async def process_page_to_json(
    img_base64: str,
    model: str,
    prompt: str = JSON_EXTRACTION_PROMPT
) -> Dict[str, Any]:
    """
    Process a single image to JSON

    Args:
        img_base64: Base64 encoded image
        model: Model name to use
        prompt: Prompt for JSON extraction

    Returns:
        Dict with success status and extracted data
    """
    try:
        response = await ollama_client.generate_with_image(
            model=model,
            prompt=prompt,
            image_base64=img_base64
        )

        if response:
            json_data = extract_json_from_response(response)
            if json_data:
                return {"success": True, "data": json_data}
            return {"success": False, "error": "No valid JSON in response"}

        return {"success": False, "error": "No response from model"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_pdf_to_json(
    pdf_bytes: bytes,
    model: str
) -> Dict[str, Any]:
    """
    Process PDF to structured JSON using specified VLM model

    Args:
        pdf_bytes: PDF file content
        model: Model name (e.g., 'qwen3-vl:latest')

    Returns:
        Dict with merged JSON data and metadata
    """
    start_time = time.time()

    # Convert PDF to images
    images = pdf_to_images(pdf_bytes)

    if not images:
        return {
            "success": False,
            "error": "No pages found in PDF",
            "data": {"supplier": None, "items": []},
            "errors": []
        }

    # Process each page and merge results
    merged_result = {"supplier": None, "items": []}
    errors = []

    for i, (img_bytes, img_base64) in enumerate(images):
        page_num = i + 1
        print(f"[VLM-JSON] Processing page {page_num}/{len(images)} with {model}...")

        result = await process_page_to_json(img_base64, model)

        if result["success"]:
            page_data = result["data"]
            # Take supplier from first page that has it
            if not merged_result["supplier"] and page_data.get("supplier"):
                merged_result["supplier"] = page_data["supplier"]
            # Merge items from all pages
            if page_data.get("items"):
                merged_result["items"].extend(page_data["items"])
            print(f"[VLM-JSON] Page {page_num} completed")
        else:
            errors.append({"page": page_num, "error": result.get("error")})
            print(f"[VLM-JSON] Page {page_num} failed: {result.get('error')}")

    processing_time = time.time() - start_time

    return {
        "success": len(errors) == 0,
        "data": merged_result,
        "errors": errors if errors else None,
        "total_pages": len(images),
        "model_used": model,
        "processing_time_seconds": round(processing_time, 2)
    }
