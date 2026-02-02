"""
OCR AI - Model 2 Service (Hybrid)
DeepSeek-OCR + Qwen2.5-VL with text extraction optimization
Tries text extraction first, falls back to image-based OCR if needed
"""
import time
import asyncio
import pdfplumber
from io import BytesIO
from typing import Dict, Any, List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response
from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus


# Prompt for text-only LLM to structure extracted text (when PDF has text)
STRUCTURE_TEXT_PROMPT = """Convert this raw text extracted from a PDF into structured JSON format.

RAW TEXT:
{text}

Instructions:
1. Parse all tables into JSON arrays
2. Extract key-value pairs from forms
3. Organize sections hierarchically
4. Output ONLY valid JSON

Output format:
{{
  "document_type": "invoice/form/table/etc",
  "extracted_data": {{}},
  "tables": [],
  "sections": []
}}

JSON output:"""


# Prompt for DeepSeek-OCR to extract Markdown (fallback for scanned PDFs)
OCR_PROMPT = """Extract all text from this document image into Markdown format.
Preserve the structure including:
- Tables (use Markdown table syntax)
- Headers and sections
- Lists
- Any form fields

Output clean Markdown text:"""


# Prompt for Qwen2.5-VL to convert Markdown to JSON
CONVERSION_PROMPT = """Convert this Markdown document into structured JSON format.

Markdown document:
{markdown_text}

Instructions:
1. Parse all tables into JSON arrays
2. Extract key-value pairs from forms
3. Organize sections hierarchically
4. Output ONLY valid JSON

Output format:
```json
{{
  "document_type": "invoice/form/table/etc",
  "extracted_data": {{}},
  "tables": [],
  "sections": []
}}
```

JSON output:"""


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


async def process_with_vlm_two_step(img_base64: str, page_num: int) -> Dict[str, Any]:
    """
    Process image with two-step VLM approach (DeepSeek-OCR + Qwen2.5-VL)
    Fallback for scanned PDFs
    
    Returns:
        Dict with step1_ocr, step2_json, and timing info
    """
    page_data = {
        "page_number": page_num,
        "step1_ocr": None,
        "step2_json": None,
        "extraction_method": "vlm_two_step",
        "timing": {}
    }
    
    try:
        # Step 1: OCR with DeepSeek-OCR
        step1_start = time.time()
        ocr_response = await ollama_client.generate_with_image(
            model=settings.model_deepseek_ocr,
            prompt=OCR_PROMPT,
            image_base64=img_base64
        )
        page_data["timing"]["step1_ocr_seconds"] = round(time.time() - step1_start, 2)
        
        if ocr_response:
            page_data["step1_ocr"] = ocr_response
            
            # Step 2: Convert Markdown to JSON with Qwen2.5-VL (text-only mode)
            step2_start = time.time()
            conversion_prompt = CONVERSION_PROMPT.format(markdown_text=ocr_response)
            
            json_response = await ollama_client.generate_text(
                model=settings.model_qwen,
                prompt=conversion_prompt
            )
            page_data["timing"]["step2_conversion_seconds"] = round(time.time() - step2_start, 2)
            
            if json_response:
                json_data = extract_json_from_response(json_response)
                if json_data:
                    page_data["step2_json"] = json_data
                else:
                    page_data["step2_json"] = {"raw_response": json_response}
        
        return {"success": True, "data": page_data}
        
    except Exception as e:
        page_data["error"] = str(e)
        return {"success": False, "error": str(e), "data": page_data}


async def process_pdf_model2(pdf_bytes: bytes) -> ProcessingResponse:
    """
    Process PDF using Model 2 (Hybrid: Text LLM first, DeepSeek-OCR + Qwen fallback)
    
    1. Try text extraction with pdfplumber (fast, local)
    2. If text found, use text LLM to structure it (no GPU needed for images)
    3. If no text (scanned PDF), fallback to:
       - Step 1: DeepSeek-OCR extracts Markdown from images
       - Step 2: Qwen2.5-VL converts Markdown to structured JSON
    
    Args:
        pdf_bytes: PDF file content
        
    Returns:
        ProcessingResponse with extracted data
    """
    start_time = time.time()
    step1_time = 0
    step2_time = 0
    
    try:
        # Step 1: Try PDF text extraction first
        print("[Model2-Hybrid] Step 1: Extracting text from PDF...")
        text_result = extract_text_from_pdf(pdf_bytes)
        
        all_extracted_data = []
        extraction_method = "unknown"
        
        if text_result["has_text"]:
            # Text found! Use text LLM (faster, no image processing needed)
            print(f"[Model2-Hybrid] Text found ({len(text_result['total_text'])} chars). Using text LLM...")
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
                    text_start = time.time()
                    print(f"[Model2-Hybrid] Processing page {page_num} with text LLM...")
                    result = await process_with_text_llm(page_text, page_num)
                    step1_time += time.time() - text_start
                    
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
            # No text found - likely a scanned PDF, use VLM two-step approach
            print("[Model2-Hybrid] No text found (scanned PDF?). Falling back to VLM two-step...")
            extraction_method = "vlm_two_step"
            
            images = pdf_to_images(pdf_bytes)
            
            if not images:
                return ProcessingResponse(
                    status=ProcessingStatus.ERROR,
                    error="No pages found in PDF"
                )
            
            # Process each page with VLM two-step
            for i, (img_bytes, img_base64) in enumerate(images):
                page_num = i + 1
                print(f"[Model2-Hybrid] Processing page {page_num}/{len(images)} with VLM two-step...")
                
                result = await process_with_vlm_two_step(img_base64, page_num)
                
                if result["success"]:
                    page_data = result["data"]
                    # Accumulate timing
                    step1_time += page_data.get("timing", {}).get("step1_ocr_seconds", 0)
                    step2_time += page_data.get("timing", {}).get("step2_conversion_seconds", 0)
                    all_extracted_data.append(page_data)
                else:
                    all_extracted_data.append({
                        "page_number": page_num,
                        "error": result.get("error")
                    })
                
                print(f"[Model2-Hybrid] Page {page_num} completed")
                
                # Delay between pages
                if i < len(images) - 1:
                    await asyncio.sleep(2)
        
        processing_time = time.time() - start_time
        
        response_data = {
            "pages": all_extracted_data,
            "total_pages": len(all_extracted_data),
            "extraction_method": extraction_method
        }
        
        # Include timing breakdown for VLM two-step
        if extraction_method == "vlm_two_step":
            response_data["timing"] = {
                "step1_ocr_seconds": round(step1_time, 2),
                "step2_conversion_seconds": round(step2_time, 2)
            }
        else:
            response_data["timing"] = {
                "text_llm_seconds": round(step1_time, 2)
            }
        
        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data=response_data,
            metadata=ProcessingMetadata(
                model_used=settings.model_text if extraction_method == "text_llm" else f"{settings.model_deepseek_ocr} + {settings.model_qwen}",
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
