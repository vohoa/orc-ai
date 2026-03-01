"""
OCR AI - Docling PDF Extraction Service
Step 1: PDF → DoclingDocument (layout, reading order, table structure, OCR)
Step 2: Export to lossless JSON, DocTags, Markdown
"""
import time
from io import BytesIO
from typing import Dict, Any

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import DocumentStream


def convert_pdf_with_docling(pdf_bytes: bytes) -> Any:
    """
    Step 1: Convert PDF → DoclingDocument

    Uses Docling's DocumentConverter which handles:
    - Layout analysis and reading order
    - Table structure detection
    - OCR for scanned pages (if needed)

    Args:
        pdf_bytes: Raw PDF file bytes

    Returns:
        DoclingDocument object
    """
    buf = BytesIO(pdf_bytes)
    source = DocumentStream(name="upload.pdf", stream=buf)
    converter = DocumentConverter()
    result = converter.convert(source)
    return result.document


def export_docling_document(doc) -> Dict[str, Any]:
    """
    Step 2: Export DoclingDocument to multiple formats

    Args:
        doc: DoclingDocument object from convert_pdf_with_docling()

    Returns:
        Dict with 3 export formats:
        - lossless_json: Full document structure via export_to_dict()
        - doctags: DocTags format (preferred for VLM input)
        - markdown: Human-readable Markdown
    """
    return {
        "lossless_json": doc.export_to_dict(),
        "doctags": doc.export_to_doctags(),
        "markdown": doc.export_to_markdown(),
    }


def export_pages_as_markdown(doc) -> list:
    """
    Export DoclingDocument as per-page markdown strings.

    Iterates through document items, groups by page number,
    and builds markdown for each page individually.

    Item types (from docling_core.types.doc.document):
    - TableItem: has export_to_markdown() → proper markdown table
    - SectionHeaderItem: section/title headers → ## prefix
    - TextItem: regular text → use .text directly
    - PictureItem: images → skip (no text content)

    Args:
        doc: DoclingDocument object from convert_pdf_with_docling()

    Returns:
        List of tuples: [(page_no, markdown_string), ...]
    """
    from collections import defaultdict
    from docling_core.types.doc.document import TableItem, SectionHeaderItem, TextItem

    page_contents = defaultdict(list)

    for item, _level in doc.iterate_items():
        # Determine which page this item belongs to
        if hasattr(item, 'prov') and item.prov:
            page_no = item.prov[0].page_no
        else:
            continue  # skip items without page info

        md_text = None

        if isinstance(item, TableItem):
            # Tables → export_to_markdown() for proper | col | format
            try:
                md_text = item.export_to_markdown()
            except Exception:
                pass

        elif isinstance(item, SectionHeaderItem):
            # Section headers → ## prefix
            text = item.text.strip() if item.text else None
            if text:
                md_text = f"## {text}"

        elif isinstance(item, TextItem):
            # Regular text → use .text directly
            text = item.text.strip() if item.text else None
            if text:
                md_text = text

        if md_text:
            page_contents[page_no].append(md_text)

    # Build result sorted by page number
    result = []
    for page_no in sorted(page_contents.keys()):
        page_md = '\n\n'.join(page_contents[page_no])
        result.append((page_no, page_md))

    return result


async def process_pdf_docling_export(pdf_bytes: bytes) -> Dict[str, Any]:
    """
    Full Step 1 + 2: Convert PDF and export all formats

    Args:
        pdf_bytes: Raw PDF file bytes

    Returns:
        Dict with conversion timing and all export formats
    """
    start_time = time.time()

    try:
        print("[Docling] Step 1: Converting PDF → DoclingDocument...")
        doc = convert_pdf_with_docling(pdf_bytes)
        conversion_time = time.time() - start_time
        print(f"[Docling] Conversion completed in {conversion_time:.2f}s")

        print("[Docling] Step 2: Exporting to all formats...")
        exports = export_docling_document(doc)
        total_time = time.time() - start_time

        # Extract basic stats
        lossless = exports["lossless_json"]
        num_pages = len(lossless.get("pages", {})) if isinstance(lossless, dict) else 0
        num_tables = len(lossless.get("tables", [])) if isinstance(lossless, dict) else 0

        print(f"[Docling] Export completed. Pages: {num_pages}, Tables: {num_tables}")
        print(f"[Docling] DocTags length: {len(exports['doctags'])} chars")
        print(f"[Docling] Markdown length: {len(exports['markdown'])} chars")
        print(f"[Docling] Total time: {total_time:.2f}s")

        return {
            "success": True,
            "exports": exports,
            "stats": {
                "pages": num_pages,
                "tables": num_tables,
                "conversion_time_seconds": round(conversion_time, 2),
                "total_time_seconds": round(total_time, 2),
                "doctags_length": len(exports["doctags"]),
                "markdown_length": len(exports["markdown"]),
            }
        }

    except Exception as e:
        print(f"[Docling] Error: {str(e)}")
        return {
            "success": False,
            "error": str(e),
            "exports": None,
            "stats": None,
        }
