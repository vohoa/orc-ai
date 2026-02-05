"""
OCR AI - API Routes
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from typing import List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.services.model1_service import process_pdf_model1
from app.services.model2_service import process_pdf_model2
from app.services.hybrid_service import process_pdf_hybrid
from app.services.ocr_markdown_service import process_pdf_to_markdown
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


@router.post("/process/qwen-json")
async def process_qwen_to_json(
    file: UploadFile = File(...),
    save: bool = True
):
    """
    Process PDF pages to structured JSON using Qwen3-VL model.

    Pipeline:
    1. Convert each PDF page to image
    2. Send image to qwen3-vl:latest model with JSON extraction prompt
    3. Merge results from all pages into unified JSON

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
    result = await process_pdf_to_json(pdf_bytes, settings.model_qwen)

    # Save result if requested
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(settings.reports_dir, f"{base_name}_qwen_json_{timestamp}.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result["data"], f, indent=2, ensure_ascii=False)

        saved_file = output_path

    return {
        "success": result["success"],
        "data": result["data"],
        "total_pages": result["total_pages"],
        "errors": result.get("errors"),
        "saved_file": saved_file
    }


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
