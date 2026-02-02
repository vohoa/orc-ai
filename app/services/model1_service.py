"""
OCR AI - Model 1 Service (Hybrid)
Tries text extraction first, falls back to Qwen2.5-VL if needed
"""
import time
import asyncio
import pdfplumber
from io import BytesIO
from typing import Dict, Any, List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response, markdown_to_json
from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus


# Prompt for text-only LLM to structure extracted text
STRUCTURE_TEXT_PROMPT = """You are a precise OCR data extraction system.

TASK: Extract ALL fuel price data from this Japanese document text.

RAW TEXT:
{text}

DOCUMENT STRUCTURE:
- This is a price list (価格のご案内) with tables
- Tables have locations (出荷地) as row groups
- Each location has multiple products (ハイオク, レギュラー, 灯油, 軽油, A重油, LSA)
- Column headers are date periods (like 5/1-2, 5/3-7, 5/8-9)
- Cells contain numeric prices

JSON FORMAT:
{{
  "document_info": {{"date": "...", "sender": "...", "recipient": "..."}},
  "locations": [
    {{
      "location_name": "actual location name from table",
      "products": [
        {{"name": "product name", "prices": {{"period1": price1, "period2": price2, ...}}}}
      ]
    }}
  ]
}}

IMPORTANT:
- Extract ALL locations, not just one example
- Extract ALL products under each location
- Use null for empty cells
- Keep Japanese text exactly as shown
- Return ONLY valid JSON, no explanation

JSON output:"""


# Prompt for VLM (fallback for scanned PDFs)
VLM_EXTRACTION_PROMPT = """You are a precise OCR data extraction system.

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
        
        # Check if meaningful text was extracted (threshold: 50 chars)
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


async def process_with_text_llm(text: str, page_num: int = 1) -> Dict[str, Any]:
    """
    Process extracted text with text-only LLM (faster, no image needed)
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
                json_data["page_number"] = page_num
                json_data["extraction_method"] = "text_llm"
                return {"success": True, "data": json_data}
        
        return {"success": False, "error": "No valid JSON in response"}
        
    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_with_vlm(img_base64: str, page_num: int) -> Dict[str, Any]:
    """
    Process image with VLM (fallback for scanned PDFs)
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
    Process PDF using Model 1 (Hybrid: Text LLM first, VLM fallback)
    
    1. Try text extraction with pdfplumber (fast, local)
    2. If text found, use text LLM to structure it (no GPU needed for images)
    3. If no text (scanned PDF), fallback to VLM with images
    
    Args:
        pdf_bytes: PDF file content
        
    Returns:
        ProcessingResponse with extracted data
    """
    start_time = time.time()
    
    try:
        # Step 1: Try PDF text extraction first
        print("[Model1-Hybrid] Step 1: Extracting text from PDF...")
        text_result = extract_text_from_pdf(pdf_bytes)
        
        all_extracted_data = []
        extraction_method = "unknown"
        
        if text_result["has_text"]:
            # Text found! Use text LLM (faster, no image processing needed)
            print(f"[Model1-Hybrid] Text found ({len(text_result['total_text'])} chars). Using text LLM...")
            extraction_method = "text_llm"
            
            # Process each page's text
            for page_data in text_result["pages"]:
                page_num = page_data["page_number"]
                page_text = page_data["text"]
                
                # Include table data as text
                for table in page_data.get("tables", []):
                    if table:
                        table_text = "\n".join([" | ".join(str(cell) if cell else "" for cell in row) for row in table])
                        page_text += f"\n\nTABLE:\n{table_text}"
                
                if page_text.strip():
                    print(f"[Model1-Hybrid] Processing page {page_num} with text LLM...")
                    result = await process_with_text_llm(page_text, page_num)
                    
                    if result["success"]:
                        all_extracted_data.append(result["data"])
                    else:
                        all_extracted_data.append({
                            "page_number": page_num,
                            "error": result.get("error"),
                            "raw_text": page_text[:500]  # Include some raw text for debugging
                        })
                    
                    # Small delay between pages
                    await asyncio.sleep(1)
        
        else:
            # No text found - likely a scanned PDF, use VLM
            print("[Model1-Hybrid] No text found (scanned PDF?). Falling back to VLM...")
            extraction_method = "vlm"
            
            images = pdf_to_images(pdf_bytes)
            
            if not images:
                return ProcessingResponse(
                    status=ProcessingStatus.ERROR,
                    error="No pages found in PDF"
                )
            
            # Process each page with VLM
            for i, (img_bytes, img_base64) in enumerate(images):
                page_num = i + 1
                print(f"[Model1-Hybrid] Processing page {page_num}/{len(images)} with VLM...")
                
                # Retry logic for VLM stability
                max_retries = 3
                result = {"success": False, "error": "No attempts made"}
                
                for attempt in range(max_retries):
                    result = await process_with_vlm(img_base64, page_num)
                    
                    if result["success"]:
                        break
                    
                    print(f"[Model1-Hybrid] Page {page_num} attempt {attempt + 1} failed: {result.get('error')}")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(5)
                
                if result["success"]:
                    all_extracted_data.append(result["data"])
                else:
                    all_extracted_data.append({
                        "page_number": page_num,
                        "error": result.get("error")
                    })
                
                print(f"[Model1-Hybrid] Page {page_num} completed")
                
                # Delay between pages to avoid connection overload
                if i < len(images) - 1:
                    await asyncio.sleep(2)
        
        processing_time = time.time() - start_time
        
        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data={
                "pages": all_extracted_data,
                "total_pages": len(all_extracted_data),
                "extraction_method": extraction_method
            },
            metadata=ProcessingMetadata(
                model_used=settings.model_text if extraction_method == "text_llm" else settings.model_qwen,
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
