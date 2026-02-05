"""
OCR AI - Two-Step OCR Service
Step 1: Qwen3-VL converts image to Markdown
Step 2: DeepSeek-OCR/Text LLM converts Markdown to structured JSON
"""
import time
from typing import Dict, Any

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response


# Prompt for Markdown extraction (Step 1)
MARKDOWN_PROMPT = "Convert this document image to markdown format. Preserve all text, tables, and structure exactly as shown. Output markdown only."

# Prompt for JSON extraction from Markdown (Step 2)
JSON_FROM_MARKDOWN_PROMPT = """You are a data extraction system. Convert the following Markdown text into structured JSON.

MARKDOWN TEXT:
{markdown}

TASK: Extract fuel price data from the document.

OUTPUT FORMAT (JSON only, no explanation):
{{
  "supplier": "supplier/sender company name",
  "items": [
    {{
      "location": "出荷地 name",
      "product_name": "product name (ハイオク, レギュラー, 灯油, 軽油, etc.)",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 123.4
    }}
  ]
}}

RULES:
- Extract the supplier/sender name (会社名, 送信者) as "supplier"
- Create ONE item for EACH unique combination of location + product + price period
- "location": the 出荷地 or delivery location name
- "product_name": fuel type (ハイオク, レギュラー, 灯油, 軽油, etc.)
- "period_from" and "period_to": date range in YYYY-MM-DD format
- "unit_price": numeric value only (not string), e.g. 145.1
- Keep Japanese text exactly as shown
- Return ONLY valid JSON, no explanation

JSON output:"""


async def process_image_to_markdown(img_base64: str, model: str) -> Dict[str, Any]:
    """
    Step 1: Convert image to Markdown using VLM
    """
    try:
        response = await ollama_client.generate_with_image(
            model=model,
            prompt=MARKDOWN_PROMPT,
            image_base64=img_base64
        )

        if response:
            return {"success": True, "markdown": response}

        return {"success": False, "error": "No response from VLM"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_markdown_to_json(markdown: str, model: str) -> Dict[str, Any]:
    """
    Step 2: Convert Markdown to JSON using text LLM
    """
    prompt = JSON_FROM_MARKDOWN_PROMPT.format(markdown=markdown)

    try:
        response = await ollama_client.generate_text(
            model=model,
            prompt=prompt
        )

        if response:
            json_data = extract_json_from_response(response)
            if json_data:
                return {"success": True, "data": json_data}
            return {"success": False, "error": "No valid JSON in response"}

        return {"success": False, "error": "No response from LLM"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_pdf_two_step(
    pdf_bytes: bytes,
    vlm_model: str,
    text_model: str
) -> Dict[str, Any]:
    """
    Two-step PDF processing:
    1. VLM (Qwen3-VL) converts each page to Markdown
    2. Text LLM (DeepSeek-OCR) converts all Markdown to JSON

    Args:
        pdf_bytes: PDF file content
        vlm_model: Model for image to markdown (e.g., qwen3-vl:latest)
        text_model: Model for markdown to JSON (e.g., deepseek-ocr:3b)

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
            "all_markdown": ""
        }

    # Step 1: Convert each page to Markdown
    all_markdown = ""
    page_results = []

    for i, (img_bytes, img_base64) in enumerate(images):
        page_num = i + 1
        print(f"[Two-Step] Step 1: Converting page {page_num}/{len(images)} to Markdown with {vlm_model}...")

        result = await process_image_to_markdown(img_base64, vlm_model)

        if result["success"]:
            page_markdown = result["markdown"]
            all_markdown += f"\n\n<!-- Page {page_num} -->\n\n{page_markdown}"
            page_results.append({"page": page_num, "success": True})
            print(f"[Two-Step] Page {page_num} Markdown extraction completed")
        else:
            page_results.append({"page": page_num, "success": False, "error": result.get("error")})
            print(f"[Two-Step] Page {page_num} failed: {result.get('error')}")

    if not all_markdown.strip():
        return {
            "success": False,
            "error": "No markdown extracted from any page",
            "data": {"supplier": None, "items": []},
            "all_markdown": ""
        }

    # Step 2: Convert all Markdown to JSON
    print(f"[Two-Step] Step 2: Converting Markdown to JSON with {text_model}...")
    json_result = await process_markdown_to_json(all_markdown.strip(), text_model)

    processing_time = time.time() - start_time

    if json_result["success"]:
        print("[Two-Step] JSON extraction completed successfully")
        return {
            "success": True,
            "data": json_result["data"],
            "all_markdown": all_markdown,
            "total_pages": len(images),
            "page_results": page_results,
            "processing_time_seconds": round(processing_time, 2),
            "vlm_model": vlm_model,
            "text_model": text_model
        }
    else:
        print(f"[Two-Step] JSON extraction failed: {json_result.get('error')}")
        return {
            "success": False,
            "error": json_result.get("error"),
            "data": {"supplier": None, "items": []},
            "all_markdown": all_markdown,
            "total_pages": len(images),
            "page_results": page_results,
            "processing_time_seconds": round(processing_time, 2)
        }
