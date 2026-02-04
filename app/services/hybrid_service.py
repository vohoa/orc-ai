"""
OCR AI - Hybrid PDF Extraction Service
Tries text extraction first, falls back to VLM if needed
"""
import time
import pdfplumber
from io import BytesIO
from typing import Dict, Any, List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response
from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus


# Prompt for text-only LLM to structure extracted text
STRUCTURE_TEXT_PROMPT = """You are a data extraction system. Convert the following raw text extracted from a PDF into structured JSON.

RAW TEXT:
{text}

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


# Prompt for VLM (fallback)
VLM_EXTRACTION_PROMPT = """Extract ALL data from this document image into JSON.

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


def extract_text_from_pdf(pdf_bytes: bytes) -> Dict[str, Any]:
    """
    Extract text and tables from PDF using pdfplumber

    Returns:
        Dict with pages data and whether text was found
    """
    pages_data = []
    total_text = ""

    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                tables = page.extract_tables() or []

                page_data = {
                    "page_number": i + 1,
                    "text": page_text,
                    "tables": tables
                }
                pages_data.append(page_data)
                total_text += page_text + "\n"

        # Check if meaningful text was extracted
        has_text = len(total_text.strip()) > 50

        return {
            "success": True,
            "has_text": has_text,
            "pages": pages_data,
            "total_text": total_text.strip()
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "has_text": False,
            "pages": [],
            "total_text": ""
        }


async def process_with_text_llm(text: str) -> Dict[str, Any]:
    """
    Process extracted text with text-only LLM
    """
    prompt = STRUCTURE_TEXT_PROMPT.format(text=text)

    try:
        response = await ollama_client.generate_text(
            model=settings.model_text,
            prompt=prompt
        )

        if response:
            json_data = extract_json_from_response(response)
            if json_data:
                return {"success": True, "data": json_data}

        return {"success": False, "error": "No valid JSON in response"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_with_vlm(img_base64: str) -> Dict[str, Any]:
    """
    Process image with VLM (fallback method)
    """
    try:
        response = await ollama_client.generate_with_image(
            model=settings.model_qwen,
            prompt=VLM_EXTRACTION_PROMPT,
            image_base64=img_base64
        )

        if response:
            json_data = extract_json_from_response(response)
            if json_data:
                return {"success": True, "data": json_data}

        return {"success": False, "error": "No valid JSON from VLM"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_pdf_hybrid(pdf_bytes: bytes) -> ProcessingResponse:
    """
    Hybrid PDF processing:
    1. Try text extraction first (fast, no GPU needed)
    2. If text found, use text LLM to structure it
    3. If no text (scanned PDF), fallback to VLM

    Args:
        pdf_bytes: PDF file content

    Returns:
        ProcessingResponse with extracted data as unified JSON
    """
    start_time = time.time()

    try:
        # Step 1: Try PDF text extraction
        print("[Hybrid] Step 1: Extracting text from PDF...")
        text_result = extract_text_from_pdf(pdf_bytes)

        extraction_method = "unknown"
        merged_result = {"supplier": None, "items": []}

        if text_result["has_text"]:
            # Text found! Use text LLM (faster, no image needed)
            print(f"[Hybrid] Text found ({len(text_result['total_text'])} chars). Using text LLM...")
            extraction_method = "text_llm"

            # Combine all pages text into one
            all_text = ""
            for page_data in text_result["pages"]:
                page_text = page_data["text"]

                # Include table data as text
                for table in page_data.get("tables", []):
                    if table:
                        table_text = "\n".join([" | ".join(str(cell) if cell else "" for cell in row) for row in table])
                        page_text += f"\n\nTABLE:\n{table_text}"

                all_text += page_text + "\n\n"

            # Process all text at once
            print("[Hybrid] Processing all pages text with LLM...")
            result = await process_with_text_llm(all_text.strip())

            if result["success"]:
                merged_result = result["data"]
                print("[Hybrid] Text extraction completed successfully")
            else:
                print(f"[Hybrid] Text LLM failed: {result.get('error')}")

        else:
            # No text found - likely a scanned PDF, use VLM
            print("[Hybrid] No text found (scanned PDF?). Falling back to VLM...")
            extraction_method = "vlm"

            images = pdf_to_images(pdf_bytes)

            if not images:
                return ProcessingResponse(
                    status=ProcessingStatus.ERROR,
                    error="No pages found in PDF"
                )

            # Process each page with VLM and merge results
            for i, (img_bytes, img_base64) in enumerate(images):
                page_num = i + 1
                print(f"[Hybrid] Processing page {page_num} with VLM...")

                result = await process_with_vlm(img_base64)

                if result["success"]:
                    page_data = result["data"]
                    # Take supplier from first page that has it
                    if not merged_result["supplier"] and page_data.get("supplier"):
                        merged_result["supplier"] = page_data["supplier"]
                    # Merge items from all pages
                    if page_data.get("items"):
                        merged_result["items"].extend(page_data["items"])
                    print(f"[Hybrid] Page {page_num} completed successfully")
                else:
                    print(f"[Hybrid] Page {page_num} failed: {result.get('error')} - skipping")

        processing_time = time.time() - start_time

        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data=merged_result,
            metadata=ProcessingMetadata(
                model_used=settings.model_text if extraction_method == "text_llm" else settings.model_qwen,
                processing_time_seconds=round(processing_time, 2),
                pages_processed=len(text_result["pages"]) if text_result["has_text"] else len(images),
                pdf_dpi=settings.pdf_dpi
            )
        )

    except Exception as e:
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=f"Hybrid processing error: {str(e)}"
        )
