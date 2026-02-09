"""
OCR AI - PDF Handler Utility
Convert PDF to images for AI processing
"""
import base64
import io
from typing import List, Tuple, Optional
from pdf2image import convert_from_bytes
from PIL import Image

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


def pdf_to_images_high_res(
    pdf_bytes: bytes,
    dpi: int = 300,
    max_pages: int = None
) -> List[Tuple[bytes, str, Image.Image]]:
    """
    Convert PDF to high-resolution images for better OCR accuracy

    Args:
        pdf_bytes: PDF file content as bytes
        dpi: DPI for image conversion (default: 300 for high quality)
        max_pages: Maximum pages to process

    Returns:
        List of tuples (image_bytes, base64_string, PIL_Image)
    """
    max_pages = max_pages or settings.max_pages_per_request

    # Convert PDF to images with high DPI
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

        result.append((img_bytes, img_base64, img))

    return result


def split_image_into_sections(
    img: Image.Image,
    num_sections: int = 2,
    overlap_percent: float = 0.05
) -> List[Tuple[bytes, str]]:
    """
    Split an image into horizontal sections for better OCR of large tables

    Args:
        img: PIL Image to split
        num_sections: Number of horizontal sections to split into
        overlap_percent: Percentage of overlap between sections (0.0 to 0.5)

    Returns:
        List of tuples (image_bytes, base64_string) for each section
    """
    width, height = img.size
    section_height = height // num_sections
    overlap = int(section_height * overlap_percent)

    sections = []
    for i in range(num_sections):
        # Calculate crop coordinates with overlap
        top = max(0, i * section_height - overlap)
        bottom = min(height, (i + 1) * section_height + overlap)

        # Crop the section
        section = img.crop((0, top, width, bottom))

        # Convert to bytes and base64
        img_byte_arr = io.BytesIO()
        section.save(img_byte_arr, format='PNG')
        img_bytes = img_byte_arr.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')

        sections.append((img_bytes, img_base64))

    return sections


def detect_table_regions(
    img: Image.Image,
    min_table_height: int = 100
) -> List[Tuple[int, int, int, int]]:
    """
    Detect table regions in an image based on horizontal lines
    Returns bounding boxes for each detected table region

    Args:
        img: PIL Image
        min_table_height: Minimum height for a table region

    Returns:
        List of (left, top, right, bottom) bounding boxes
    """
    # Simple approach: split by equal sections based on image height
    # For more advanced detection, could use OpenCV edge detection
    width, height = img.size

    # Estimate number of sections based on height
    # Typical table row is ~30-50 pixels at 150 DPI
    estimated_rows = height // 40

    if estimated_rows <= 10:
        # Small image, don't split
        return [(0, 0, width, height)]
    elif estimated_rows <= 20:
        # Medium image, split in 2
        mid = height // 2
        return [
            (0, 0, width, mid + 50),  # Add overlap
            (0, mid - 50, width, height)
        ]
    else:
        # Large image, split in 3
        third = height // 3
        return [
            (0, 0, width, third + 50),
            (0, third - 50, width, 2 * third + 50),
            (0, 2 * third - 50, width, height)
        ]


def crop_image_region(
    img: Image.Image,
    region: Tuple[int, int, int, int]
) -> Tuple[bytes, str]:
    """
    Crop a region from image and return as bytes and base64

    Args:
        img: PIL Image
        region: (left, top, right, bottom) bounding box

    Returns:
        Tuple of (image_bytes, base64_string)
    """
    cropped = img.crop(region)

    img_byte_arr = io.BytesIO()
    cropped.save(img_byte_arr, format='PNG')
    img_bytes = img_byte_arr.getvalue()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')

    return (img_bytes, img_base64)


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
