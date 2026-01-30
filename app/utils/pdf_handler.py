"""
OCR AI - PDF Handler Utility
Convert PDF to images for AI processing
"""
import base64
import io
from typing import List, Tuple
from pdf2image import convert_from_bytes

from app.config import settings


def pdf_to_images(
    pdf_bytes: bytes,
    dpi: int = None,
    max_pages: int = None
) -> List[Tuple[bytes, str]]:
    """
    Convert PDF to list of images
    
    Args:
        pdf_bytes: PDF file content as bytes
        dpi: DPI for image conversion (default from settings)
        max_pages: Maximum pages to process (default from settings)
        
    Returns:
        List of tuples (image_bytes, base64_string)
    """
    dpi = dpi or settings.pdf_dpi
    max_pages = max_pages or settings.max_pages_per_request
    
    # Convert PDF to images
    images = convert_from_bytes(
        pdf_bytes,
        dpi=dpi,
        first_page=1,
        last_page=max_pages
    )
    
    result = []
    for img in images:
        # Convert PIL Image to bytes
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')
        img_bytes = img_byte_arr.getvalue()
        
        # Encode to base64
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        result.append((img_bytes, img_base64))
    
    return result


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """
    Get number of pages in PDF
    
    Args:
        pdf_bytes: PDF file content as bytes
        
    Returns:
        Number of pages
    """
    # Convert first page only to get info
    images = convert_from_bytes(pdf_bytes, dpi=72)
    return len(images)
