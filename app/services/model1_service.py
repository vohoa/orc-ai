"""
OCR AI - Model 1 Service (VLM-only)
Converts PDF pages to PNG (300 DPI) and processes with VLM for accurate OCR
"""
import time
import asyncio
from typing import Dict, Any, List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response, markdown_to_json
from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus


# Prompt for VLM extraction
VLM_EXTRACTION_PROMPT = """You are an extraction engine. Return ONLY valid JSON (no markdown, no comments).
Extract supplier name (the sender company/branch) into supplier.
Extract the price tables into items.
For each location (出荷地) and each product (ハイオク, レギュラー, 灯油, 軽油, A重油, ＬＳＡ), create one item per period column (5/1-2, 5/3-7, 5/8-9).
Convert periods to period_from / period_to in YYYY-MM-DD using the document year (e.g., 2025年5月7日 ⇒ year=2025).
unit_price must be a number (e.g., 145.7).
If a cell is blank or “-”, do not output an item for that cell.
JSON schema:
{ "supplier": string, "items": [{ "location": string, "product_name": string, "period_from": "YYYY-MM-DD", "period_to": "YYYY-MM-DD", "unit_price": number }] }"""


async def process_with_vlm(img_base64: str, page_num: int) -> Dict[str, Any]:
    """
    Process image with VLM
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
                json_data["page_number"] = page_num
                json_data["extraction_method"] = "vlm"
                return {"success": True, "data": json_data}
            else:
                # Fallback: save raw response
                return {
                    "success": True,
                    "data": {
                        "page_number": page_num,
                        "raw_response": response,
                        "parsed": markdown_to_json(response),
                        "extraction_method": "vlm"
                    }
                }

        return {"success": False, "error": "No response from VLM"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_pdf_model1(pdf_bytes: bytes) -> ProcessingResponse:
    """
    Process PDF using VLM-only approach

    1. Convert each PDF page to PNG (300 DPI)
    2. Send to Ollama VLM for extraction

    Args:
        pdf_bytes: PDF file content

    Returns:
        ProcessingResponse with extracted data
    """
    start_time = time.time()

    try:
        # Convert PDF to images (300 DPI from config)
        print(f"[Model1-VLM] Converting PDF to images at {settings.pdf_dpi} DPI...")
        images = pdf_to_images(pdf_bytes)

        if not images:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No pages found in PDF"
            )

        print(f"[Model1-VLM] Found {len(images)} page(s). Processing with VLM...")

        all_extracted_data = []

        # Process each page with VLM
        for i, (_, img_base64) in enumerate(images):
            page_num = i + 1
            print(f"[Model1-VLM] Processing page {page_num}/{len(images)}...")

            # Retry logic for VLM stability
            max_retries = 3
            result = {"success": False, "error": "No attempts made"}

            for attempt in range(max_retries):
                result = await process_with_vlm(img_base64, page_num)

                if result["success"]:
                    break

                print(f"[Model1-VLM] Page {page_num} attempt {attempt + 1} failed: {result.get('error')}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(5)

            if result["success"]:
                all_extracted_data.append(result["data"])
            else:
                all_extracted_data.append({
                    "page_number": page_num,
                    "error": result.get("error")
                })

            print(f"[Model1-VLM] Page {page_num} completed")

            # Delay between pages to avoid connection overload
            if i < len(images) - 1:
                await asyncio.sleep(2)

        processing_time = time.time() - start_time

        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data={
                "pages": all_extracted_data,
                "total_pages": len(all_extracted_data),
                "extraction_method": "vlm"
            },
            metadata=ProcessingMetadata(
                model_used=settings.model_qwen,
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
                model_used=settings.model_qwen,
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
