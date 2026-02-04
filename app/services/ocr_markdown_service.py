"""
OCR AI - OCR to Markdown Service
Convert PDF pages to Markdown using VLM models
"""
import time
from typing import Dict, Any, List

from app.config import settings
from app.services.ollama_client import ollama_client
from app.utils.pdf_handler import pdf_to_images


# Prompt for Markdown extraction
MARKDOWN_PROMPT = "Convert this document image to markdown format. Preserve all text, tables, and structure exactly as shown. Output markdown only."


async def process_page_to_markdown(
    img_base64: str,
    model: str,
    prompt: str = MARKDOWN_PROMPT
) -> Dict[str, Any]:
    """
    Process a single image to Markdown

    Args:
        img_base64: Base64 encoded image
        model: Model name to use
        prompt: Prompt for markdown extraction

    Returns:
        Dict with success status and markdown content
    """
    try:
        response = await ollama_client.generate_with_image(
            model=model,
            prompt=prompt,
            image_base64=img_base64
        )

        if response:
            return {"success": True, "markdown": response}

        return {"success": False, "error": "No response from model"}

    except Exception as e:
        return {"success": False, "error": str(e)}


async def process_pdf_to_markdown(
    pdf_bytes: bytes,
    model: str
) -> Dict[str, Any]:
    """
    Process PDF to Markdown using specified VLM model

    Args:
        pdf_bytes: PDF file content
        model: Model name (e.g., 'deepseek-ocr:3b' or 'qwen3-vl:latest')

    Returns:
        Dict with pages markdown and metadata
    """
    start_time = time.time()

    # Convert PDF to images
    images = pdf_to_images(pdf_bytes)

    if not images:
        return {
            "success": False,
            "error": "No pages found in PDF",
            "pages": [],
            "all_markdown": ""
        }

    # Process each page
    pages_markdown = []
    all_markdown = ""

    for i, (img_bytes, img_base64) in enumerate(images):
        page_num = i + 1
        print(f"[OCR-Markdown] Processing page {page_num}/{len(images)} with {model}...")

        result = await process_page_to_markdown(img_base64, model)

        if result["success"]:
            pages_markdown.append({
                "page": page_num,
                "markdown": result["markdown"]
            })
            all_markdown += f"\n\n<!-- Page {page_num} -->\n\n{result['markdown']}"
            print(f"[OCR-Markdown] Page {page_num} completed")
        else:
            pages_markdown.append({
                "page": page_num,
                "markdown": None,
                "error": result.get("error")
            })
            print(f"[OCR-Markdown] Page {page_num} failed: {result.get('error')}")

    processing_time = time.time() - start_time

    return {
        "success": True,
        "pages": pages_markdown,
        "all_markdown": all_markdown,
        "total_pages": len(images),
        "model_used": model,
        "processing_time_seconds": round(processing_time, 2)
    }
