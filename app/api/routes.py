"""
OCR AI - API Routes
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from app.config import settings
from app.services.docling_pipeline import process_pdf_with_pattern
from app.services.patterns import REGISTERED_PATTERNS
from app.api.schemas import ProcessingStatus

router = APIRouter()


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok", "service": "OCR AI"}


@router.get("/patterns")
async def list_patterns():
    """
    List all available patterns.
    """
    return {
        "patterns": [
            {
                "name": p.name,
                "description": p.description,
                "endpoint": f"/api/v1/process/docling/{p.name}",
            }
            for p in REGISTERED_PATTERNS
        ]
    }


@router.post("/process/docling/{pattern_name}")
async def process_with_pattern(
    pattern_name: str,
    file: UploadFile = File(...),
    save: bool = True,
):
    """
    Process PDF using a specific pattern.

    Available patterns:
    - pattern1: Fuel price tables with multi-column date headers

    Args:
        pattern_name: Pattern to use (e.g., "pattern1")
        file: PDF file to process
        save: If True, save result to file (default: True)
    """
    import os
    import json
    from datetime import datetime

    # Validate pattern name
    valid_names = [p.name for p in REGISTERED_PATTERNS]
    if pattern_name not in valid_names:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown pattern: {pattern_name}. Available: {valid_names}",
        )

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    md_base_name = f"{base_name}_{pattern_name}_{timestamp}" if save else None

    result = await process_pdf_with_pattern(
        pdf_bytes,
        pattern_name=pattern_name,
        save_base_name=md_base_name,
    )
    result_dict = result.model_dump() if hasattr(result, 'model_dump') else result.dict()

    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        output_path = os.path.join(
            settings.reports_dir,
            f"{base_name}_{pattern_name}_{timestamp}.json"
        )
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
