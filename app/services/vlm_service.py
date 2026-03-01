"""
OCR AI - VLM-Only Service

Service layer for VLM-only PDF processing.
Completely independent from the hybrid (PyMuPDF + VLM) pipeline.

Uses vlm_patterns/ for extraction logic and ollama_client for VLM calls.
"""

import time
from typing import Dict, Any, Optional

from app.services.vlm_patterns import (
    get_vlm_pattern,
    list_vlm_patterns,
    DEFAULT_VLM_PATTERN,
)


async def process_pdf_vlm_only(
    pdf_bytes: bytes,
    pattern_name: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process PDF using VLM-only pipeline.

    Args:
        pdf_bytes: Raw PDF file bytes
        pattern_name: VLM pattern to use (default: "generic")
        model: Override VLM model name (optional)

    Returns:
        Dict with status, data, metadata, error
    """
    pattern_name = pattern_name or DEFAULT_VLM_PATTERN
    pattern = get_vlm_pattern(pattern_name)

    if not pattern:
        available = [p["name"] for p in list_vlm_patterns()]
        return {
            "status": "error",
            "data": None,
            "metadata": None,
            "error": f"Unknown VLM pattern: {pattern_name}. Available: {available}",
        }

    print(f"[VLM Service] Processing with pattern '{pattern_name}'...")
    start_time = time.time()

    try:
        result = await pattern.extract(pdf_bytes, model=model)
        elapsed = time.time() - start_time

        # Build metadata
        pages_processed = len(result.get("page_results", []))
        successful_pages = sum(
            1 for p in result.get("page_results", [])
            if p.get("success")
        )

        metadata = {
            "pattern": f"vlm_{pattern_name}",
            "model_used": model or "default",
            "processing_time_seconds": round(elapsed, 2),
            "pages_processed": pages_processed,
            "pages_successful": successful_pages,
            "pipeline": "vlm_only",
        }

        print(f"[VLM Service] Done in {elapsed:.1f}s — "
              f"{successful_pages}/{pages_processed} pages successful")

        return {
            "status": "success" if successful_pages > 0 else "error",
            "data": result,
            "metadata": metadata,
            "error": None if successful_pages > 0 else "No pages processed successfully",
        }

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[VLM Service] Error after {elapsed:.1f}s: {e}")
        return {
            "status": "error",
            "data": None,
            "metadata": {
                "pattern": f"vlm_{pattern_name}",
                "processing_time_seconds": round(elapsed, 2),
                "pipeline": "vlm_only",
            },
            "error": str(e),
        }
