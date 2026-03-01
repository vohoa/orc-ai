"""
OCR AI - VLM-Only API Routes

Separate router for VLM-only PDF processing.
Prefix: /api/v1/vlm

Completely independent from the hybrid (Docling/PyMuPDF) routes.
"""

import os
import json
from datetime import datetime

from fastapi import APIRouter, UploadFile, File, HTTPException, Query

from app.config import settings
from app.services.vlm_service import process_pdf_vlm_only
from app.services.vlm_patterns import list_vlm_patterns, DEFAULT_VLM_PATTERN

vlm_router = APIRouter()


@vlm_router.get("/patterns")
async def vlm_list_patterns():
    """
    List all available VLM-only patterns.
    """
    patterns = list_vlm_patterns()
    return {
        "pipeline": "vlm_only",
        "default_pattern": DEFAULT_VLM_PATTERN,
        "patterns": [
            {
                **p,
                "endpoint": f"/api/v1/vlm/process/{p['name']}",
            }
            for p in patterns
        ],
    }


@vlm_router.post("/process")
async def vlm_process_default(
    file: UploadFile = File(...),
    model: str = Query(None, description="Override VLM model name"),
    save: bool = Query(True, description="Save result to reports/"),
):
    """
    Process PDF with the default VLM pattern (generic).
    """
    return await _process_vlm(
        file=file,
        pattern_name=DEFAULT_VLM_PATTERN,
        model=model,
        save=save,
    )


@vlm_router.post("/process/{pattern_name}")
async def vlm_process_with_pattern(
    pattern_name: str,
    file: UploadFile = File(...),
    model: str = Query(None, description="Override VLM model name"),
    save: bool = Query(True, description="Save result to reports/"),
):
    """
    Process PDF with a specific VLM pattern.

    Args:
        pattern_name: VLM pattern to use (e.g., "generic")
        file: PDF file to process
        model: Override VLM model name (optional)
        save: If True, save result to file (default: True)
    """
    return await _process_vlm(
        file=file,
        pattern_name=pattern_name,
        model=model,
        save=save,
    )


async def _process_vlm(
    file: UploadFile,
    pattern_name: str,
    model: str = None,
    save: bool = True,
):
    """Internal handler for VLM processing."""

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    pdf_bytes = await file.read()
    filename = file.filename
    base_name = filename.rsplit('.', 1)[0] if filename else "result"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Process
    result = await process_pdf_vlm_only(
        pdf_bytes=pdf_bytes,
        pattern_name=pattern_name,
        model=model,
    )

    # Save to file
    saved_file = None
    if save:
        os.makedirs(settings.reports_dir, exist_ok=True)
        output_path = os.path.join(
            settings.reports_dir,
            f"{base_name}_vlm_{pattern_name}_{timestamp}.json"
        )
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        saved_file = output_path

    return {
        "success": result.get("status") == "success",
        "data": result.get("data"),
        "metadata": result.get("metadata"),
        "saved_file": saved_file,
        "error": result.get("error"),
    }
