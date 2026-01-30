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


# Prompt for Qwen2.5-VL to extract structured data
EXTRACTION_PROMPT = """Analyze this document image and extract all data into a structured JSON format.

Instructions:
1. Identify all tables, forms, or structured data in the image
2. Extract text content accurately
3. Preserve the structure and relationships between data
4. Output ONLY valid JSON, no additional text

Output format:
```json
{
  "document_type": "invoice/form/table/etc",
  "extracted_data": {
    // structured data here
  },
  "tables": [
    {
      "headers": ["col1", "col2"],
      "rows": [["val1", "val2"]]
    }
  ],
  "text_content": "any additional text"
}
```

Analyze the image and provide the JSON output:"""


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
        
        # Process each page
        for i, (img_bytes, img_base64) in enumerate(images):
            # Call Qwen2.5-VL with image
            response = await ollama_client.generate_with_image(
                model=settings.model_qwen,
                prompt=EXTRACTION_PROMPT,
                image_base64=img_base64
            )
            
            if response:
                # Try to extract JSON from response
                json_data = extract_json_from_response(response)
                
                if json_data:
                    json_data["page_number"] = i + 1
                    all_extracted_data.append(json_data)
                else:
                    # Fallback: convert raw text to structured format
                    all_extracted_data.append({
                        "page_number": i + 1,
                        "raw_response": response,
                        "parsed": markdown_to_json(response)
                    })
        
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
