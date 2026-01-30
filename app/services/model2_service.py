"""
OCR AI - Model 2 Service
DeepSeek-OCR + Qwen2.5-VL: PDF → images → OCR Markdown → JSON
"""
import time
from typing import Dict, Any

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images
from app.utils.json_converter import extract_json_from_response
from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus


# Prompt for DeepSeek-OCR to extract Markdown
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


async def process_pdf_model2(pdf_bytes: bytes) -> ProcessingResponse:
    """
    Process PDF using Model 2 (DeepSeek-OCR + Qwen2.5-VL)
    
    Step 1: DeepSeek-OCR extracts Markdown from images
    Step 2: Qwen2.5-VL converts Markdown to structured JSON
    
    Args:
        pdf_bytes: PDF file content
        
    Returns:
        ProcessingResponse with extracted data
    """
    start_time = time.time()
    step1_time = 0
    step2_time = 0
    
    try:
        # Convert PDF to images
        images = pdf_to_images(pdf_bytes)
        
        if not images:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No pages found in PDF"
            )
        
        all_extracted_data = []
        
        # Process each page
        for i, (img_bytes, img_base64) in enumerate(images):
            page_data = {
                "page_number": i + 1,
                "step1_ocr": None,
                "step2_json": None
            }
            
            # Step 1: OCR with DeepSeek-OCR
            step1_start = time.time()
            ocr_response = await ollama_client.generate_with_image(
                model=settings.model_deepseek_ocr,
                prompt=OCR_PROMPT,
                image_base64=img_base64
            )
            step1_time += time.time() - step1_start
            
            if ocr_response:
                page_data["step1_ocr"] = ocr_response
                
                # Step 2: Convert Markdown to JSON with Qwen2.5-VL
                step2_start = time.time()
                conversion_prompt = CONVERSION_PROMPT.format(markdown_text=ocr_response)
                
                json_response = await ollama_client.generate_text(
                    model=settings.model_qwen,
                    prompt=conversion_prompt
                )
                step2_time += time.time() - step2_start
                
                if json_response:
                    json_data = extract_json_from_response(json_response)
                    if json_data:
                        page_data["step2_json"] = json_data
                    else:
                        page_data["step2_json"] = {"raw_response": json_response}
            
            all_extracted_data.append(page_data)
        
        processing_time = time.time() - start_time
        
        return ProcessingResponse(
            status=ProcessingStatus.SUCCESS,
            data={
                "pages": all_extracted_data,
                "total_pages": len(images),
                "timing": {
                    "step1_ocr_seconds": round(step1_time, 2),
                    "step2_conversion_seconds": round(step2_time, 2)
                }
            },
            metadata=ProcessingMetadata(
                model_used=f"{settings.model_deepseek_ocr} + {settings.model_qwen}",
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
