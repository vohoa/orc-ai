"""
OCR AI - Docling Pipeline Orchestrator

Main pipeline that:
1. Converts PDF → DoclingDocument (via docling_service)
2. Exports per-page markdown
3. Detects which pattern matches the PDF
4. Extracts data using matched pattern or falls back to LLM
"""

import os
import time
from typing import Optional

from app.config import settings


async def process_pdf_with_pattern(
    pdf_bytes: bytes,
    pattern_name: str,
    save_base_name: Optional[str] = None,
):
    """
    Process PDF using a specific pattern (no auto-detection).

    If the pattern has needs_raw_pdf=True, it handles its own OCR
    (e.g., VLM-based). Otherwise, Docling is used for OCR first.
    """
    from app.services.patterns import get_pattern
    from app.services.docling_vlm_service import validate_extracted_json
    from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus

    pattern = get_pattern(pattern_name)
    if not pattern:
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=f"Unknown pattern: {pattern_name}",
        )

    start_time = time.time()

    try:
        if pattern.needs_raw_pdf:
            # Pattern handles its own OCR (e.g., VLM pipeline)
            print(f"[Pipeline:{pattern_name}] Using pattern's own OCR pipeline...")
            result = await pattern.extract_from_pdf_async(pdf_bytes)

            # Save markdown files if requested
            if save_base_name and result.get("flattened_pages"):
                os.makedirs(settings.reports_dir, exist_ok=True)
                for page_no, md in result["flattened_pages"]:
                    md_path = os.path.join(
                        settings.reports_dir,
                        f"{save_base_name}_page{page_no}.md"
                    )
                    with open(md_path, 'w', encoding='utf-8') as f:
                        f.write(f"# Page {page_no}\n\n{md}")
                    print(f"[Pipeline:{pattern_name}]   Saved: {md_path}")

            pages_count = len(result.get("flattened_pages", result.get("page_results", [])))
        else:
            # Standard flow: Docling OCR → pattern extract
            from app.services.docling_service import (
                convert_pdf_with_docling,
                export_pages_as_markdown,
            )

            print(f"[Pipeline:{pattern_name}] Step 1: Docling OCR...")
            doc = convert_pdf_with_docling(pdf_bytes)
            print(f"[Pipeline:{pattern_name}] Step 1 done in {time.time() - start_time:.2f}s")

            print(f"[Pipeline:{pattern_name}] Step 2: Exporting markdown...")
            pages = export_pages_as_markdown(doc)
            print(f"[Pipeline:{pattern_name}] Found {len(pages)} pages")

            if not pages:
                return ProcessingResponse(
                    status=ProcessingStatus.ERROR,
                    error="No content found in PDF",
                )

            result = await _extract_with_pattern(pattern, pages, save_base_name)
            pages_count = len(pages)

        # Validate & return
        total_time = time.time() - start_time
        # Convert tables format to items format for backward compatibility
        items = []
        if "tables" in result:
            for table in result.get("tables", []):
                for row in table.get("rows", []):
                    for header, price in row.get("values", {}).items():
                        items.append({
                            "location": row.get("location"),
                            "product_name": header,
                            "period_from": f"{result.get('document_date', '2025-05-01')[:8]}{str(row.get('day_from', 1)).zfill(2)}",
                            "period_to": f"{result.get('document_date', '2025-05-01')[:8]}{str(row.get('day_to', 1)).zfill(2)}",
                            "unit_price": price
                        })
        else:
            items = result.get("items", [])
        
        merged_data = {
            "supplier": result.get("supplier"),
            "items": items,
        }
        if "tables" in result:
            merged_data["tables"] = result["tables"]
        validation = validate_extracted_json(merged_data)

        print(f"[Pipeline:{pattern_name}] Done in {total_time:.2f}s — {len(items)} items")

        if items or result.get("supplier"):
            return ProcessingResponse(
                status=ProcessingStatus.SUCCESS,
                data={
                    "extracted": merged_data,
                    "validation": validation,
                    "page_results": result["page_results"],
                },
                metadata=ProcessingMetadata(
                    model_used=pattern_name,
                    processing_time_seconds=round(total_time, 2),
                    pages_processed=pages_count,
                    pdf_dpi=0,
                ),
            )
        else:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error=f"No data extracted with {pattern_name}",
                data={
                    "page_results": result.get("page_results", []),
                },
            )

    except Exception as e:
        print(f"[Pipeline:{pattern_name}] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=f"Pipeline error: {str(e)}",
        )



async def process_pdf_docling_full(
    pdf_bytes: bytes,
    model: Optional[str] = None,
    retry_model: Optional[str] = None,
    save_base_name: Optional[str] = None,
):
    """
    Full Docling pipeline with pattern auto-detection.

    Flow:
    1. Docling OCR → per-page markdown
    2. Try registered patterns (detect + extract)
    3. If no pattern matches → fallback to LLM extraction

    Args:
        pdf_bytes: Raw PDF file bytes
        model: LLM model for fallback extraction
        retry_model: Retry model for failed LLM pages
        save_base_name: Base name for saving per-page .md files

    Returns:
        ProcessingResponse with merged data, validation, and timing
    """
    from app.services.docling_service import (
        convert_pdf_with_docling,
        export_pages_as_markdown,
    )
    from app.services.patterns import detect_pattern
    from app.services.docling_vlm_service import (
        validate_extracted_json,
        sanitize_extracted_data,
        process_markdown_with_vlm,
    )
    from app.api.schemas import ProcessingResponse, ProcessingMetadata, ProcessingStatus

    if model is None:
        model = settings.model_text

    start_time = time.time()

    try:
        # ── Step 1: Convert PDF with Docling ──
        print("[Pipeline] Step 1: Converting PDF with Docling...")
        doc = convert_pdf_with_docling(pdf_bytes)
        step1_time = time.time() - start_time
        print(f"[Pipeline] Step 1 completed in {step1_time:.2f}s")

        # ── Step 2: Export per-page markdown ──
        print("[Pipeline] Step 2: Exporting per-page markdown...")
        pages = export_pages_as_markdown(doc)
        step2_time = time.time() - start_time - step1_time
        print(f"[Pipeline] Step 2 completed in {step2_time:.2f}s")
        print(f"[Pipeline] Found {len(pages)} pages")
        for page_no, md in pages:
            print(f"[Pipeline]   Page {page_no}: {len(md)} chars")

        if not pages:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No content found in PDF",
            )

        # ── Step 3: Pattern detection ──
        pages_md_only = [md for _, md in pages]
        pattern = detect_pattern(pages_md_only)

        if pattern:
            print(f"[Pipeline] Step 3: Pattern detected → {pattern.name}")
            result = await _extract_with_pattern(pattern, pages, save_base_name)
        else:
            print(f"[Pipeline] Step 3: No pattern matched → LLM fallback ({model})")
            result = await _extract_with_llm(
                pages, model, retry_model, save_base_name,
                process_markdown_with_vlm, sanitize_extracted_data,
            )

        # ── Step 4: Validate & return ──
        total_time = time.time() - start_time
        merged_data = {
            "supplier": result["supplier"],
            "items": result["items"],
        }

        validation = validate_extracted_json(merged_data)

        method = pattern.name if pattern else f"llm:{model}"
        print(f"[Pipeline] Completed in {total_time:.2f}s ({method})")
        print(f"[Pipeline] Total items: {len(result['items'])}, Supplier: {result['supplier']}")
        print(f"[Pipeline] Validation: {'PASS' if validation['valid'] else 'FAIL'}")

        if result["items"] or result["supplier"]:
            return ProcessingResponse(
                status=ProcessingStatus.SUCCESS,
                data={
                    "extracted": merged_data,
                    "validation": validation,
                    "page_results": result["page_results"],
                },
                metadata=ProcessingMetadata(
                    model_used=method,
                    processing_time_seconds=round(total_time, 2),
                    pages_processed=len(pages),
                    pdf_dpi=0,
                ),
            )
        else:
            return ProcessingResponse(
                status=ProcessingStatus.ERROR,
                error="No data extracted from any page",
            )

    except Exception as e:
        print(f"[Pipeline] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return ProcessingResponse(
            status=ProcessingStatus.ERROR,
            error=f"Pipeline error: {str(e)}",
        )


# ──────────────────────────────────────────────
# Pattern-based extraction
# ──────────────────────────────────────────────

async def _extract_with_pattern(pattern, pages, save_base_name):
    """Use a matched pattern to extract data (supports async patterns)."""
    pages_md_only = [md for _, md in pages]
    result = await pattern.extract_async(pages_md_only)

    # Save flattened markdown files for inspection
    if save_base_name and result.get("flattened_pages"):
        os.makedirs(settings.reports_dir, exist_ok=True)
        for page_no, flat_md in result["flattened_pages"]:
            md_path = os.path.join(
                settings.reports_dir,
                f"{save_base_name}_page{page_no}.md"
            )
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write(f"# Page {page_no}\n\n{flat_md}")
            print(f"[Pipeline]   Saved: {md_path}")

    return result


# ──────────────────────────────────────────────
# LLM-based extraction (fallback)
# ──────────────────────────────────────────────

async def _extract_with_llm(
    pages, model, retry_model, save_base_name,
    process_fn, sanitize_fn,
):
    """Fallback: use LLM to extract data from each page's markdown."""
    merged_supplier = None
    merged_items = []
    page_results = []

    for page_no, page_md in pages:
        print(f"[Pipeline]   Processing page {page_no}/{len(pages)} with {model}...")

        # Save raw markdown for inspection
        if save_base_name:
            os.makedirs(settings.reports_dir, exist_ok=True)
            md_path = os.path.join(
                settings.reports_dir,
                f"{save_base_name}_page{page_no}.md"
            )
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write(f"# Page {page_no}\n\n{page_md}")
            print(f"[Pipeline]   Saved: {md_path}")

        # First attempt
        page_result = await process_fn(page_md, model=model)

        # Retry with stronger model if failed
        if not page_result["success"] and retry_model and retry_model != model:
            print(f"[Pipeline]   Page {page_no} failed, retrying with {retry_model}...")
            page_result = await process_fn(page_md, model=retry_model)
            if page_result["success"]:
                print(f"[Pipeline]   Page {page_no} succeeded with retry!")

        if page_result["success"] and page_result.get("data"):
            data = page_result["data"]

            # Sanitize
            data = sanitize_fn(data)

            if not data.get("items"):
                page_results.append({
                    "page": page_no,
                    "success": True,
                    "items_count": 0,
                    "method": f"llm:{model}",
                    "note": "No price data on this page",
                })
                continue

            if not merged_supplier and data.get("supplier"):
                merged_supplier = data["supplier"]

            merged_items.extend(data["items"])
            page_results.append({
                "page": page_no,
                "success": True,
                "items_count": len(data["items"]),
                "method": f"llm:{page_result.get('model_used', model)}",
                "processing_time": page_result.get("processing_time_seconds"),
            })
        else:
            error_msg = page_result.get("error", "Unknown error")
            print(f"[Pipeline]   Page {page_no} failed: {error_msg}")
            page_results.append({
                "page": page_no,
                "success": False,
                "method": f"llm:{model}",
                "error": error_msg,
            })

    return {
        "supplier": merged_supplier,
        "items": merged_items,
        "page_results": page_results,
    }
