"""
OCR AI - Model 1 Service
Qwen2.5-VL only: PDF → images → JSON directly
"""
import time
from typing import Dict, Any

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response, markdown_to_json
from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus

# from app.prompts.extraction_prompts import MODEL1_EXTRACTION_PROMPT

# # Use imported prompt
# EXTRACTION_PROMPT = MODEL1_EXTRACTION_PROMPT
# Prompt for Qwen2.5-VL to extract structured data
EXTRACTION_PROMPT = """You are a precise OCR data extraction system.

TASK: Extract ALL fuel price data from this Japanese document image.

DOCUMENT STRUCTURE:
- This is a price list (価格のご案内) with tables
- Tables have locations (出荷地) as row groups
- Each location has multiple products (ハイオク, レギュラー, 灯油, 軽油, A重油, LSA)
- Column headers are date periods (like 5/1-2, 5/3-7, 5/8-9)
- Cells contain numeric prices

YOUR OUTPUT MUST:
1. Extract document_info: date, sender, recipient from the header
2. Extract EVERY location (出荷地) shown in the table
3. For EACH location, extract ALL products and their prices
4. Read the ACTUAL numbers from cells - do not make up values

JSON FORMAT:
{
  "document_info": {"date": "...", "sender": "...", "recipient": "..."},
  "locations": [
    {
      "location_name": "actual location name from table",
      "products": [
        {"name": "product name", "prices": {"period1": price1, "period2": price2, ...}}
      ]
    }
  ]
}

IMPORTANT:
- Extract ALL locations, not just one example
- Extract ALL products under each location
- Use null for empty cells
- Keep Japanese text exactly as shown
- Return ONLY valid JSON, no explanation

Begin extraction:"""


import asyncio


async def process_pdf_model1(pdf_bytes: bytes) -> ProcessingResponse:
    """
    Process PDF using Model 1 (Qwen2.5-VL only)
    
    Args:
        pdf_bytes: PDF file content
        
    Returns:
        ProcessingResponse with extracted data
    """
    start_time = time.time()
    
    try:
        # Convert PDF to images
        images = pdf_to_images(pdf_bytes)
        
        if not images:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No pages found in PDF"
            )
        
        all_extracted_data = []
        
        # Process each page SEQUENTIALLY with delay
        for i, (img_bytes, img_base64) in enumerate(images):
            page_num = i + 1
            print(f"[Model1] Processing page {page_num}/{len(images)}...")
            
            # Retry logic for stability
            max_retries = 3
            response = None
            last_error = None
            
            for attempt in range(max_retries):
                try:
                    # Call Qwen2.5-VL with image
                    response = await ollama_client.generate_with_image(
                        model=settings.model_qwen,
                        prompt=EXTRACTION_PROMPT,
                        image_base64=img_base64
                    )
                    
                    if response:
                        break  # Success, exit retry loop
                        
                except Exception as e:
                    last_error = str(e)
                    print(f"[Model1] Page {page_num} attempt {attempt + 1} failed: {last_error}")
                    
                    if attempt < max_retries - 1:
                        # Wait before retry
                        await asyncio.sleep(5)
            
            if response:
                # Try to extract JSON from response
                json_data = extract_json_from_response(response)
                
                if json_data:
                    json_data["page_number"] = page_num
                    all_extracted_data.append(json_data)
                else:
                    # Fallback: save raw response
                    all_extracted_data.append({
                        "page_number": page_num,
                        "raw_response": response,
                        "parsed": markdown_to_json(response)
                    })
                    
                print(f"[Model1] Page {page_num} completed")
            else:
                # Page failed after all retries
                all_extracted_data.append({
                    "page_number": page_num,
                    "error": last_error or "No response from model"
                })
                print(f"[Model1] Page {page_num} failed: {last_error}")
            
            # Delay between pages to avoid connection overload
            if i < len(images) - 1:
                await asyncio.sleep(2)
        
        processing_time = time.time() - start_time
        
        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data={
                "pages": all_extracted_data,
                "total_pages": len(images)
            },
            metadata=ProcessingMetadata(
                model_used=settings.model_qwen,
                processing_time_seconds=round(processing_time, 2),
                pages_processed=len(images),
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

