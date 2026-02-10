"""
OCR AI - API Routes
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from typing import List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.model1_service import process_pdf_model1
from app.services.model2_service import process_pdf_model2
from app.services.hybrid_service import process_pdf_hybrid
from app.services.docling_service import process_pdf_docling_export
from app.services.docling_vlm_service import process_pdf_docling_full
from app.services.ocr_markdown_service import process_pdf_to_markdown, process_page_to_markdown
from app.utils.pdf_handler import pdf_to_images
from app.services.vlm_json_service import process_pdf_to_json
from app.services.two_step_ocr_service import process_pdf_two_step
from app.services.comparison_service import generate_comparison_report
from app.services.report_service import save_report, save_markdown_report, save_processing_report
from app.services.normalize_service import normalize_extracted_data, normalize_from_file
from app.api.schemas import (
    HealthResponse,
    ModelStatusResponse,
    ProcessingResponse,
    ComparisonResult,
    ProcessingStatus
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    ollama_available = await ollama_client.check_health()
    models = await ollama_client.list_models()
    model_names = [m.get("name", "") for m in models]
    
    return HealthResponse(
        status="healthy" if ollama_available else "degraded",
        ollama_available=ollama_available,
        models_loaded=model_names
    )


@router.get("/models/status", response_model=ModelStatusResponse)
async def get_model_status():
    """Get status of required models"""
    models = await ollama_client.list_models()
    
    qwen_exists = await ollama_client.check_model_exists(settings.model_qwen)
    deepseek_exists = await ollama_client.check_model_exists(settings.model_deepseek_ocr)
    
    return ModelStatusResponse(
        ollama_host=settings.ollama_host,
        available_models=models,
        required_models={
            settings.model_qwen: qwen_exists,
            settings.model_deepseek_ocr: deepseek_exists
        }
    )


@router.post("/process/model1")
async def process_with_model1(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF using Model 1 (Qwen2.5-VL) - Raw extraction only
    
    Pipeline:
    1. Converts PDF pages to images
    2. Uses Qwen2.5-VL to extract structured JSON
    
    Args:
        file: PDF file to process
        save: If True, save raw result to file (default: True)
    
    Returns:
        Raw extracted data from VLM
    """
    import os
    import json
    from datetime import datetime
    
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Check if VLM model is available
    vlm_exists = await ollama_client.check_model_exists(settings.model_qwen)
    
    if not vlm_exists:
        raise HTTPException(
            status_code=503, 
            detail=f"Model {settings.model_qwen} not found. Run: ollama pull {settings.model_qwen}"
        )
    
    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"
    
    # Extract raw data with VLM
    result = await process_pdf_model1(pdf_bytes)
    result_dict = result.model_dump() if hasattr(result, 'model_dump') else result.dict()
    
    # Save raw result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(settings.reports_dir, f"{base_name}_raw_{timestamp}.json")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False)
        
        saved_file = output_path
    
    return {
        "success": result_dict.get('status') == 'success',
        "data": result_dict.get('data'),
        "saved_file": saved_file,
        "error": result_dict.get('error')
    }


@router.post("/process/model2")
async def process_with_model2(
    file: UploadFile = File(...),
    save: bool = False
):
    """
    Process PDF using Model 2 (MiniCPM-V + Qwen2.5-VL)
    
    - Step 1: MiniCPM-V extracts Markdown from images
    - Step 2: Qwen2.5-VL converts Markdown to structured JSON
    
    Args:
        file: PDF file to process
        save: If True, save result report to files (JSON + Markdown)
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Check if models are available
    qwen_exists = await ollama_client.check_model_exists(settings.model_qwen)
    deepseek_exists = await ollama_client.check_model_exists(settings.model_deepseek_ocr)
    
    if not qwen_exists or not deepseek_exists:
        missing = []
        if not qwen_exists:
            missing.append(settings.model_qwen)
        if not deepseek_exists:
            missing.append(settings.model_deepseek_ocr)
        raise HTTPException(
            status_code=503,
            detail=f"Models not found: {', '.join(missing)}. Run scripts/setup-models.sh first."
        )
    
    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    
    # Process with Model 2
    result = await process_pdf_model2(pdf_bytes)
    
    # Save report if requested
    saved_files = None
    if save:
        result_dict = result.model_dump() if hasattr(result, 'model_dump') else result.dict()
        saved_files = save_processing_report(
            result=result_dict,
            model_name="Model 2 (MiniCPM-V + Qwen2.5-VL)",
            input_file=filename
        )
    
    return {
        "result": result,
        "saved_files": saved_files
    }


@router.post("/compare")
async def compare_models(
    file: UploadFile = File(...),
    save: bool = False
):
    """
    Compare both models on the same PDF
    
    Args:
        file: PDF file to process
        save: If True, save comparison report to files
    
    Runs Model 1 and Model 2 sequentially (to save RAM in CPU mode)
    and returns comparison results with detailed report
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    
    # Process with Model 1
    result1 = await process_pdf_model1(pdf_bytes)
    
    # Process with Model 2
    result2 = await process_pdf_model2(pdf_bytes)
    
    # Generate detailed comparison report
    report = generate_comparison_report(result1, result2, filename)
    
    # Save reports if requested
    saved_files = None
    if save:
        base_name = filename.rsplit('.', 1)[0] if filename else "comparison"
        json_path = save_report(report, base_name)
        md_path = save_markdown_report(report, base_name)
        saved_files = {
            "json_report": json_path,
            "markdown_report": md_path
        }
    
    return {
        "model1_result": result1,
        "model2_result": result2,
        "comparison_report": report,
        "saved_files": saved_files
    }


@router.post("/normalize")
async def normalize_data(
    file: UploadFile = File(None),
    json_path: str = None,
    save: bool = True
):
    """
    Normalize raw extracted data into clean, standardized format.
    
    Can either:
    1. Upload a raw result JSON file
    2. Provide path to existing JSON file in reports directory
    
    Args:
        file: Optional JSON file with raw extraction result
        json_path: Optional path to JSON file (e.g., "test1_20260130_040017.json")
        save: If True, save normalized result to file
    
    Returns:
        Normalized data in standardized format
    """
    import os
    import json
    from datetime import datetime
    
    raw_data = None
    source_name = None
    
    # Option 1: Upload JSON file
    if file and file.filename:
        if not file.filename.lower().endswith('.json'):
            raise HTTPException(status_code=400, detail="Only JSON files are supported")
        
        content = await file.read()
        try:
            raw_data = json.loads(content.decode('utf-8'))
            source_name = file.filename.rsplit('.', 1)[0]
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON file: {str(e)}")
    
    # Option 2: Use existing file path
    elif json_path:
        # Check if it's just filename or full path
        if not json_path.startswith('/'):
            json_path = os.path.join(settings.reports_dir, json_path)
        
        if not os.path.exists(json_path):
            raise HTTPException(status_code=404, detail=f"File not found: {json_path}")
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            source_name = os.path.basename(json_path).rsplit('.', 1)[0]
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON file: {str(e)}")
    
    else:
        raise HTTPException(
            status_code=400, 
            detail="Either upload a JSON file or provide json_path parameter"
        )
    
    # Get the result data (handle wrapped format)
    if 'result' in raw_data:
        result_data = raw_data['result']
    else:
        result_data = raw_data
    
    # Normalize the data
    normalized_result = await normalize_extracted_data(result_data)
    
    # Save if requested
    saved_file = None
    if save and normalized_result.get('success') and normalized_result.get('normalized'):
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{source_name}_normalized_{timestamp}.json"
        output_path = os.path.join(settings.reports_dir, output_filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(normalized_result['normalized'], f, indent=2, ensure_ascii=False)
        
        saved_file = output_path
    
    return {
        "success": normalized_result.get('success', False),
        "normalized_data": normalized_result.get('normalized'),
        "error": normalized_result.get('error'),
        "saved_file": saved_file
    }


@router.post("/process/model1/full")
async def process_with_model1_full(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF using Model 1 AND normalize the result.
    
    Full pipeline:
    1. Extract raw data from PDF using Qwen2.5-VL
    2. Normalize extracted data into clean format
    3. Save both raw and normalized results
    
    Args:
        file: PDF file to process
        save: If True, save all results to files
    
    Returns:
        Both raw extraction result and normalized data
    """
    import os
    import json
    from datetime import datetime
    
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Check if model is available
    model_exists = await ollama_client.check_model_exists(settings.model_qwen)
    if not model_exists:
        raise HTTPException(
            status_code=503, 
            detail=f"Model {settings.model_qwen} not found. Run scripts/setup-models.sh first."
        )
    
    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"
    
    # Step 1: Process with Model 1
    result = await process_pdf_model1(pdf_bytes)
    result_dict = result.model_dump() if hasattr(result, 'model_dump') else result.dict()
    
    # Step 2: Normalize the result
    normalized_result = await normalize_extracted_data(result_dict)
    
    # Step 3: Save files if requested
    saved_files = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save raw result
        raw_path = os.path.join(settings.reports_dir, f"{base_name}_{timestamp}_raw.json")
        with open(raw_path, 'w', encoding='utf-8') as f:
            json.dump({
                "report_generated": datetime.now().isoformat(),
                "input_file": filename,
                "result": result_dict
            }, f, indent=2, ensure_ascii=False, default=str)
        
        # Save normalized result
        normalized_path = None
        if normalized_result.get('success') and normalized_result.get('normalized'):
            normalized_path = os.path.join(settings.reports_dir, f"{base_name}_{timestamp}_normalized.json")
            with open(normalized_path, 'w', encoding='utf-8') as f:
                json.dump(normalized_result['normalized'], f, indent=2, ensure_ascii=False)
        
        saved_files = {
            "raw_json": raw_path,
            "normalized_json": normalized_path
        }

    return {
        "extraction_result": result,
        "normalization": {
            "success": normalized_result.get('success', False),
            "data": normalized_result.get('normalized'),
            "error": normalized_result.get('error')
        },
        "saved_files": saved_files
    }


@router.post("/process/ocr-markdown")
async def process_ocr_to_markdown(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF pages to Markdown using DeepSeek-OCR model.

    Pipeline:
    1. Convert each PDF page to image
    2. Send image to deepseek-ocr:3b model
    3. Return markdown for each page

    Args:
        file: PDF file to process
        save: If True, save markdown result to file (default: True)

    Returns:
        Markdown content for each page
    """
    import os
    from datetime import datetime

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Check if model is available
    model_exists = await ollama_client.check_model_exists(settings.model_deepseek_ocr)
    if not model_exists:
        raise HTTPException(
            status_code=503,
            detail=f"Model {settings.model_deepseek_ocr} not found. Run: ollama pull {settings.model_deepseek_ocr}"
        )

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"

    # Process with service
    result = await process_pdf_to_markdown(pdf_bytes, settings.model_deepseek_ocr)

    if not result["success"]:
        raise HTTPException(status_code=400, detail=result.get("error", "Processing failed"))

    # Save result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(settings.reports_dir, f"{base_name}_ocr_{timestamp}.md")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"# OCR Result: {filename}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Model: {settings.model_deepseek_ocr}\n")
            f.write(f"Total pages: {result['total_pages']}\n")
            f.write(result["all_markdown"])

        saved_file = output_path

    return {
        "success": True,
        "total_pages": result["total_pages"],
        "pages": result["pages"],
        "saved_file": saved_file
    }


@router.post("/process/qwen-markdown")
async def process_qwen_to_markdown(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF pages to Markdown using Qwen3-VL model.

    Pipeline:
    1. Convert each PDF page to image
    2. Send image to qwen3-vl:latest model
    3. Return markdown for each page

    Args:
        file: PDF file to process
        save: If True, save markdown result to file (default: True)

    Returns:
        Markdown content for each page
    """
    import os
    from datetime import datetime

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Check if model is available
    model_exists = await ollama_client.check_model_exists(settings.model_qwen)
    if not model_exists:
        raise HTTPException(
            status_code=503,
            detail=f"Model {settings.model_qwen} not found. Run: ollama pull {settings.model_qwen}"
        )

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"

    # Process with service
    result = await process_pdf_to_markdown(pdf_bytes, settings.model_qwen)

    if not result["success"]:
        raise HTTPException(status_code=400, detail=result.get("error", "Processing failed"))

    # Save result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(settings.reports_dir, f"{base_name}_qwen_{timestamp}.md")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"# OCR Result: {filename}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Model: {settings.model_qwen}\n")
            f.write(f"Total pages: {result['total_pages']}\n")
            f.write(result["all_markdown"])

        saved_file = output_path

    return {
        "success": True,
        "total_pages": result["total_pages"],
        "pages": result["pages"],
        "saved_file": saved_file
    }


@router.post("/process/qwen-markdown-page")
async def process_qwen_page_to_markdown(
    file: UploadFile = File(...),
    page: int = 1,
    save: bool = True
):
    """
    Process a single PDF page to Markdown using Qwen3-VL model.

    Args:
        file: PDF file to process
        page: Page number to process (1-indexed, default: 1)
        save: If True, save markdown result to file (default: True)

    Returns:
        Markdown content for the specified page
    """
    import os
    from datetime import datetime

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    if page < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1")

    # Check if model is available
    model_exists = await ollama_client.check_model_exists(settings.model_qwen)
    if not model_exists:
        raise HTTPException(
            status_code=503,
            detail=f"Model {settings.model_qwen} not found. Run: ollama pull {settings.model_qwen}"
        )

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"

    # Convert PDF to images
    images = pdf_to_images(pdf_bytes)

    if not images:
        raise HTTPException(status_code=400, detail="No pages found in PDF")

    if page > len(images):
        raise HTTPException(
            status_code=400,
            detail=f"Page {page} not found. PDF has {len(images)} pages"
        )

    # Get the specific page image (0-indexed)
    _, img_base64 = images[page - 1]

    # Process single page
    result = await process_page_to_markdown(img_base64, settings.model_qwen)

    if not result["success"]:
        raise HTTPException(status_code=400, detail=result.get("error", "Processing failed"))

    # Save result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(settings.reports_dir, f"{base_name}_page{page}_qwen_{timestamp}.md")

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"# OCR Result: {filename} - Page {page}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Model: {settings.model_qwen}\n\n")
            f.write(result["markdown"])

        saved_file = output_path

    return {
        "success": True,
        "page": page,
        "total_pages": len(images),
        "markdown": result["markdown"],
        "saved_file": saved_file
    }


@router.post("/process/qwen-json")
async def process_qwen_to_json(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF pages to structured JSON using Qwen3-VL model.

    Pipeline:
    1. Convert each PDF page to high-resolution image (300 DPI)
    2. Auto-split large images into sections for better OCR accuracy
    3. Send each section to qwen3-vl:latest model with JSON extraction prompt
    4. Merge results from sections and stream immediately

    Args:
        file: PDF file to process
        save: If True, save JSON result to file per page (default: True)

    Returns:
        Streaming JSON response with each page result as it completes
    """
    import os
    import json
    from datetime import datetime
    from app.utils.pdf_handler import (
        pdf_to_images_high_res,
        detect_table_regions,
        crop_image_region
    )
    from app.services.vlm_json_service import process_page_to_json

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Check if model is available
    model_exists = await ollama_client.check_model_exists(settings.model_qwen)
    if not model_exists:
        raise HTTPException(
            status_code=503,
            detail=f"Model {settings.model_qwen} not found. Run: ollama pull {settings.model_qwen}"
        )

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"

    # Convert PDF to high-res images (300 DPI)
    images = pdf_to_images_high_res(pdf_bytes, dpi=300)
    print(f"[VLM-JSON] Using high-res mode (DPI: 300)")

    if not images:
        raise HTTPException(status_code=400, detail="No pages found in PDF")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    async def generate_stream():
        """Generator that yields each page result as it completes"""
        saved_files = []
        errors = []
        total_sections = 0

        # Send initial info
        yield json.dumps({
            "type": "start",
            "total_pages": len(images),
            "filename": filename,
            "dpi": 300
        }) + "\n"

        for i, (img_bytes, img_base64, pil_img) in enumerate(images):
            page_num = i + 1

            # Auto-split large images
            sections_to_process = []
            regions = detect_table_regions(pil_img)

            if len(regions) > 1:
                print(f"[VLM-JSON] Page {page_num}: Splitting into {len(regions)} sections")
                for region in regions:
                    _, section_base64 = crop_image_region(pil_img, region)
                    sections_to_process.append(section_base64)
            else:
                sections_to_process.append(img_base64)

            # Process each section and merge JSON results
            merged_data = {"supplier": None, "items": []}
            section_errors = []

            for section_idx, section_base64 in enumerate(sections_to_process):
                section_num = section_idx + 1
                total_sections += 1

                if len(sections_to_process) > 1:
                    print(f"[VLM-JSON] Processing page {page_num} section {section_num}/{len(sections_to_process)}...")
                else:
                    print(f"[VLM-JSON] Processing page {page_num}/{len(images)}...")

                result = await process_page_to_json(section_base64, settings.model_qwen)

                if result["success"]:
                    section_data = result["data"]
                    # Merge supplier (take first non-null)
                    if not merged_data["supplier"] and section_data.get("supplier"):
                        merged_data["supplier"] = section_data["supplier"]
                    # Merge items
                    if section_data.get("items"):
                        merged_data["items"].extend(section_data["items"])
                    print(f"[VLM-JSON] Page {page_num} section {section_num} completed")
                else:
                    section_errors.append({
                        "section": section_num,
                        "error": result.get("error")
                    })
                    print(f"[VLM-JSON] Page {page_num} section {section_num} failed: {result.get('error')}")

            page_result = {
                "type": "page",
                "page": page_num,
                "sections": len(sections_to_process),
                "success": len(section_errors) == 0 and len(merged_data["items"]) > 0,
                "data": merged_data if merged_data["items"] else None,
                "error": section_errors if section_errors else None
            }

            if page_result["success"] and save:
                os.makedirs(settings.reports_dir, exist_ok=True)
                output_path = os.path.join(
                    settings.reports_dir,
                    f"{base_name}_page{page_num}_{timestamp}.json"
                )

                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(merged_data, f, indent=2, ensure_ascii=False)

                saved_files.append(output_path)
                page_result["saved_file"] = output_path

            if not page_result["success"]:
                errors.append({"page": page_num, "errors": section_errors})

            # Yield page result immediately
            yield json.dumps(page_result) + "\n"

        # Send final summary
        yield json.dumps({
            "type": "complete",
            "success": len(errors) == 0,
            "total_pages": len(images),
            "total_sections": total_sections,
            "errors": errors if errors else None,
            "saved_files": saved_files if saved_files else None
        }) + "\n"

    return StreamingResponse(
        generate_stream(),
        media_type="application/x-ndjson"
    )


@router.post("/process/deepseek-ocr")
async def process_deepseek_ocr_to_json(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF pages to structured JSON using Two-Step approach.

    Pipeline:
    1. Convert each PDF page to image
    2. Qwen3-VL converts image to Markdown
    3. DeepSeek-OCR converts Markdown to structured JSON

    Args:
        file: PDF file to process
        save: If True, save JSON result to file (default: True)

    Returns:
        Structured JSON with supplier and items
    """
    import os
    import json
    from datetime import datetime

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Check if both models are available
    qwen_exists = await ollama_client.check_model_exists(settings.model_qwen)
    deepseek_exists = await ollama_client.check_model_exists(settings.model_deepseek_ocr)

    if not qwen_exists:
        raise HTTPException(
            status_code=503,
            detail=f"Model {settings.model_qwen} not found. Run: ollama pull {settings.model_qwen}"
        )
    if not deepseek_exists:
        raise HTTPException(
            status_code=503,
            detail=f"Model {settings.model_deepseek_ocr} not found. Run: ollama pull {settings.model_deepseek_ocr}"
        )

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"

    # Process with two-step service
    result = await process_pdf_two_step(
        pdf_bytes,
        vlm_model=settings.model_qwen,
        text_model=settings.model_deepseek_ocr
    )

    # Save result if requested
    saved_files = None
    if save and result["success"]:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save JSON
        json_path = os.path.join(settings.reports_dir, f"{base_name}_two_step_{timestamp}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result["data"], f, indent=2, ensure_ascii=False)

        # Save Markdown (intermediate result)
        md_path = os.path.join(settings.reports_dir, f"{base_name}_two_step_{timestamp}.md")
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(f"# OCR Result: {filename}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"VLM Model: {settings.model_qwen}\n")
            f.write(f"Text Model: {settings.model_deepseek_ocr}\n")
            f.write(result.get("all_markdown", ""))

        saved_files = {
            "json": json_path,
            "markdown": md_path
        }

    return {
        "success": result["success"],
        "data": result["data"],
        "total_pages": result.get("total_pages"),
        "processing_time_seconds": result.get("processing_time_seconds"),
        "models_used": {
            "vlm": settings.model_qwen,
            "text": settings.model_deepseek_ocr
        },
        "saved_files": saved_files,
        "error": result.get("error")
    }


@router.post("/process/markdown-to-json")
async def process_markdown_to_json(
    markdown_path: str,
    save: bool = True
):
    """
    Convert Markdown file to structured JSON using Qwen model.

    This endpoint is for testing markdown-to-JSON conversion without
    going through the PDF -> Image -> VLM pipeline.

    Args:
        markdown_path: Filename or path to markdown file in reports/ directory
        save: If True, save JSON result to file (default: True)

    Returns:
        Structured JSON with supplier and items
    """
    import os
    import json
    from datetime import datetime

    # Resolve file path
    if not markdown_path.startswith('/'):
        full_path = os.path.join(settings.reports_dir, markdown_path)
    else:
        full_path = markdown_path

    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail=f"File not found: {markdown_path}")

    if not full_path.lower().endswith('.md'):
        raise HTTPException(status_code=400, detail="Only Markdown files are supported")

    # Check if model is available
    model_exists = await ollama_client.check_model_exists(settings.model_qwen)
    if not model_exists:
        raise HTTPException(
            status_code=503,
            detail=f"Model {settings.model_qwen} not found. Run: ollama pull {settings.model_qwen}"
        )

    # Read markdown content
    with open(full_path, 'r', encoding='utf-8') as f:
        markdown_content = f.read()

    # Prompt for JSON extraction from markdown
    prompt = f"""Convert this markdown content to JSON format.

MARKDOWN CONTENT:
{markdown_content}

OUTPUT FORMAT:
{{
  "supplier": "supplier/sender company name if found, otherwise null",
  "items": [
    {{
      "location": "出荷地 name",
      "product_name": "product name (ハイオク, レギュラー, 灯油, 軽油, A重油, LSA, etc.)",
      "period_from": "YYYY-MM-DD",
      "period_to": "YYYY-MM-DD",
      "unit_price": 123.4
    }}
  ]
}}

RULES:
- Extract supplier/sender name as "supplier" if found in the document
- Create ONE item for EACH unique location + product + price period combination
- "period_from" and "period_to": date range in YYYY-MM-DD format (use current year 2026 for month/day dates like 5/1)
- "unit_price": numeric value only (not string)
- Keep Japanese text exactly as shown
- Skip rows with empty price values

Return JSON only, no explanation:"""

    # Call LLM
    response = await ollama_client.generate_text(
        model=settings.model_qwen,
        prompt=prompt
    )

    if not response:
        raise HTTPException(status_code=500, detail="No response from model")

    # Parse JSON from response
    from app.utils.json_converter import extract_json_from_response
    json_data = extract_json_from_response(response)

    if not json_data:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to parse JSON from response: {response[:500]}"
        )

    # Save result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.basename(markdown_path).rsplit('.', 1)[0]
        output_path = os.path.join(settings.reports_dir, f"{base_name}_to_json_{timestamp}.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

        saved_file = output_path

    return {
        "success": True,
        "data": json_data,
        "source_file": markdown_path,
        "model_used": settings.model_qwen,
        "saved_file": saved_file
    }


@router.post("/process/hybrid")
async def process_with_hybrid(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF using Hybrid approach (RECOMMENDED)

    Pipeline:
    1. Try PDF text extraction first (fast, no GPU needed)
    2. If text found, use text LLM to structure it
    3. If no text (scanned PDF), fallback to VLM

    Args:
        file: PDF file to process
        save: If True, save result to file (default: True)

    Returns:
        Extracted data with extraction_method indicator
    """
    import os
    import json
    from datetime import datetime

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"

    # Process with hybrid approach
    result = await process_pdf_hybrid(pdf_bytes)
    result_dict = result.model_dump() if hasattr(result, 'model_dump') else result.dict()

    # Save result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        method = result_dict.get('data', {}).get('extraction_method', 'hybrid')
        output_path = os.path.join(settings.reports_dir, f"{base_name}_{method}_{timestamp}.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False)

        saved_file = output_path

    return {
        "success": result_dict.get('status') == 'success',
        "data": result_dict.get('data'),
        "extraction_method": result_dict.get('data', {}).get('extraction_method'),
        "saved_file": saved_file,
        "error": result_dict.get('error')
    }


@router.post("/process/docling-export")
async def process_docling_export(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Export PDF via Docling (Step 1 + 2 only, no VLM).

    Pipeline:
    1. Docling converts PDF → DoclingDocument (layout, tables, OCR)
    2. Export to lossless JSON, DocTags, and Markdown

    Useful for debugging Docling output before sending to VLM.

    Args:
        file: PDF file to process
        save: If True, save exports to files (default: True)

    Returns:
        All 3 export formats + conversion stats
    """
    import os
    import json
    from datetime import datetime

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"

    # Process with Docling
    result = await process_pdf_docling_export(pdf_bytes)

    if not result["success"]:
        raise HTTPException(status_code=500, detail=result.get("error", "Docling conversion failed"))

    # Save exports if requested
    saved_files = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        saved_files = {}

        # Save lossless JSON
        json_path = os.path.join(settings.reports_dir, f"{base_name}_docling_{timestamp}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result["exports"]["lossless_json"], f, indent=2, ensure_ascii=False, default=str)
        saved_files["lossless_json"] = json_path

        # Save DocTags
        doctags_path = os.path.join(settings.reports_dir, f"{base_name}_doctags_{timestamp}.txt")
        with open(doctags_path, 'w', encoding='utf-8') as f:
            f.write(result["exports"]["doctags"])
        saved_files["doctags"] = doctags_path

        # Save Markdown
        md_path = os.path.join(settings.reports_dir, f"{base_name}_docling_{timestamp}.md")
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(f"# Docling Export: {filename}\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n\n")
            f.write(result["exports"]["markdown"])
        saved_files["markdown"] = md_path

    return {
        "success": True,
        "stats": result["stats"],
        "exports": {
            "lossless_json": result["exports"]["lossless_json"],
            "doctags": result["exports"]["doctags"],
            "markdown": result["exports"]["markdown"],
        },
        "saved_files": saved_files
    }


@router.post("/process/docling")
async def process_with_docling(
    file: UploadFile = File(...),
    save: bool = True,
    model: str = None,
    retry_model: str = None,
):
    """
    Full Docling Pipeline (Step 1 + 2 + 3) — Per-Page.

    Pipeline:
    1. Docling converts PDF → DoclingDocument (layout, tables, OCR)
    2. Export per-page markdown
    3. Send each page's markdown to LLM → structured JSON → validate
    4. If page fails and retry_model is set, retry with stronger model
    5. Merge results from all pages

    Args:
        file: PDF file to process
        save: If True, save result to file (default: True)
        model: Primary LLM model (default: qwen2.5:3b)
        retry_model: Fallback model for failed pages (e.g. qwen3-vl:latest)

    Returns:
        Extracted and validated fuel price data
    """
    import os
    import json
    from datetime import datetime

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Read PDF content
    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Build save_base_name for per-page markdown files
    md_base_name = f"{base_name}_docling_{timestamp}" if save else None

    # Run full Docling pipeline
    result = await process_pdf_docling_full(
        pdf_bytes,
        model=model,
        retry_model=retry_model,
        save_base_name=md_base_name,
    )
    result_dict = result.model_dump() if hasattr(result, 'model_dump') else result.dict()

    # Save result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        output_path = os.path.join(settings.reports_dir, f"{base_name}_docling_full_{timestamp}.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False, default=str)

        saved_file = output_path

    return {
        "success": result_dict.get('status') == 'success',
        "data": result_dict.get('data'),
        "metadata": result_dict.get('metadata'),
        "saved_file": saved_file,
        "error": result_dict.get('error')
    }

