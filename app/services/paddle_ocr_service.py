"""
PaddleOCR PP-StructureV3 Service

PDF → Images (400 DPI) → PP-StructureV3 → JSON structure

Provides structured table data for rule-based parsing.
"""

import os
import json
import tempfile
from typing import List, Tuple, Dict, Any
from pathlib import Path


# Singleton pipeline instance (lazy-loaded)
_pipeline = None


def _get_pipeline():
    """Get or create PP-StructureV3 pipeline (singleton)."""
    global _pipeline
    if _pipeline is None:
        from paddleocr import PPStructureV3
        print("[PaddleOCR] Initializing PP-StructureV3 pipeline...")
        _pipeline = PPStructureV3()
        print("[PaddleOCR] Pipeline ready.")
    return _pipeline


def process_pdf_with_paddle(pdf_bytes: bytes) -> List[Tuple[int, Dict[str, Any]]]:
    """
    Process PDF using PP-StructureV3: PDF → Images → JSON structure.
    
    Args:
        pdf_bytes: Raw PDF file content
    
    Returns:
        List of (page_number, json_structure) tuples
    """
    pipeline = _get_pipeline()
    
    # Step 1: PDF → Images at 400 DPI (better OCR quality)
    print("[PaddleOCR] Converting PDF to images (400 DPI)...")
    from app.utils.pdf_handler import pdf_to_images
    page_images = pdf_to_images(pdf_bytes, dpi=400)
    print(f"[PaddleOCR] Generated {len(page_images)} page images")
    
    results = []
    
    # Step 2: Process each image with PP-StructureV3
    for page_no, (img_bytes, img_base64) in enumerate(page_images, 1):
        print(f"[PaddleOCR] Processing page {page_no}...")
        
        # Save image to temp file (PP-StructureV3 needs file path)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
            tmp_img.write(img_bytes)
            img_path = tmp_img.name
        
        try:
            # PP-StructureV3 predict on image
            output = pipeline.predict(input=img_path)
            
            # Save to JSON
            tmpdir = tempfile.mkdtemp(prefix="paddle_json_")
            try:
                for res in output:
                    res.save_to_json(save_path=tmpdir)
                    
                    # Read the generated JSON file
                    json_files = list(Path(tmpdir).rglob("*.json"))
                    if json_files:
                        json_file = json_files[0]
                        json_data = json.loads(json_file.read_text(encoding="utf-8"))
                        
                        # DEBUG: Save JSON for inspection
                        debug_path = f"/app/reports/paddle_debug_page{page_no}.json"
                        Path(debug_path).write_text(json.dumps(json_data, indent=2, ensure_ascii=False))
                        print(f"[PaddleOCR] Page {page_no}: JSON saved to {debug_path}")
                        
                        print(f"[PaddleOCR] Page {page_no}: JSON structure extracted")
                        results.append((page_no, json_data))
                        break
                    else:
                        print(f"[PaddleOCR] Page {page_no}: No JSON file generated")
            finally:
                # Cleanup temp JSON dir
                import shutil
                shutil.rmtree(tmpdir, ignore_errors=True)
        
        except Exception as e:
            print(f"[PaddleOCR] Page {page_no}: Error: {e}")
        
        finally:
            # Cleanup temp image file
            try:
                os.unlink(img_path)
            except OSError:
                pass
    
    print(f"[PaddleOCR] Done: {len(results)} pages processed")
    return results
