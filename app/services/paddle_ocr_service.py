"""
PaddleOCR PP-StructureV3 Service

Provides document parsing with:
- Layout analysis (text, tables, figures)
- Table structure recognition
- OCR text extraction
- Markdown output with proper table formatting

Works on CPU, no GPU required. Handles Japanese/CJK text.
"""

import os
import tempfile
from typing import List, Tuple, Optional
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


def process_pdf_with_paddle(pdf_bytes: bytes) -> List[Tuple[int, str]]:
    """
    Process PDF using PP-StructureV3 for layout analysis + table recognition.

    Args:
        pdf_bytes: Raw PDF file content

    Returns:
        List of (page_number, markdown_text) tuples
    """
    pipeline = _get_pipeline()

    # PP-StructureV3 needs a file path, so write to temp file
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        print(f"[PaddleOCR] Processing PDF: {tmp_path}")
        output = pipeline.predict(input=tmp_path)

        pages = []
        for page_no, res in enumerate(output, 1):
            # Debug: inspect the result object
            print(f"[PaddleOCR] Page {page_no}: type={type(res).__name__}")
            print(f"[PaddleOCR] Page {page_no}: attrs={[a for a in dir(res) if not a.startswith('_')]}")

            # Try markdown property
            md_text = ""
            try:
                md_info = res.markdown
                print(f"[PaddleOCR] Page {page_no}: markdown type={type(md_info).__name__}")
                if isinstance(md_info, dict):
                    print(f"[PaddleOCR] Page {page_no}: markdown keys={list(md_info.keys())}")
                    md_text = md_info.get("text", md_info.get("markdown", ""))
                elif isinstance(md_info, str):
                    md_text = md_info
                else:
                    md_text = str(md_info)
                    print(f"[PaddleOCR] Page {page_no}: markdown repr={repr(md_info)[:200]}")
            except Exception as e:
                print(f"[PaddleOCR] Page {page_no}: markdown error: {e}")

            # Try save_to_markdown to temp dir if markdown is empty
            if not md_text.strip():
                import tempfile as tf
                tmpdir = tf.mkdtemp(prefix="paddle_debug_")
                try:
                    res.save_to_markdown(save_path=tmpdir)
                    # Read the generated markdown file
                    for f in Path(tmpdir).rglob("*.md"):
                        md_text = f.read_text(encoding="utf-8")
                        print(f"[PaddleOCR] Page {page_no}: saved markdown ({len(md_text)} chars) from {f.name}")
                        break
                except Exception as e:
                    print(f"[PaddleOCR] Page {page_no}: save_to_markdown error: {e}")

            # Try print() to capture output
            if not md_text.strip():
                try:
                    import io, sys
                    old_stdout = sys.stdout
                    sys.stdout = buffer = io.StringIO()
                    res.print()
                    sys.stdout = old_stdout
                    print_output = buffer.getvalue()
                    print(f"[PaddleOCR] Page {page_no}: print() output ({len(print_output)} chars)")
                    if print_output.strip():
                        md_text = print_output
                except Exception as e:
                    sys.stdout = old_stdout
                    print(f"[PaddleOCR] Page {page_no}: print() error: {e}")

            if md_text and md_text.strip():
                print(f"[PaddleOCR] Page {page_no}: CONTENT ({len(md_text)} chars)")
                print(f"[PaddleOCR] Page {page_no}: preview: {md_text[:300]}")
                pages.append((page_no, md_text))
            else:
                print(f"[PaddleOCR] Page {page_no}: NO CONTENT FOUND")

        print(f"[PaddleOCR] Done: {len(pages)} pages with content")
        return pages

    except Exception as e:
        print(f"[PaddleOCR] Error processing PDF: {e}")
        raise
    finally:
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def process_image_with_paddle(image_path: str) -> str:
    """
    Process a single image using PP-StructureV3.

    Args:
        image_path: Path to image file

    Returns:
        Markdown text with tables
    """
    pipeline = _get_pipeline()
    output = pipeline.predict(input=image_path)

    for res in output:
        md_info = res.markdown
        if isinstance(md_info, dict):
            return md_info.get("text", "")
        elif isinstance(md_info, str):
            return md_info

    return ""
