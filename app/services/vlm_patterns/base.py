"""
OCR AI - VLM Pattern Base Class

Abstract base for VLM-only PDF processing patterns.
These patterns work directly with raw PDF bytes — no PyMuPDF cross-check.

Pipeline: PDF → Images → VLM → JSON
"""
from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseVLMPattern(ABC):
    """
    Abstract base for VLM-only PDF processing patterns.

    Each VLM pattern:
    - Takes raw PDF bytes
    - Converts to images internally
    - Sends images to a Vision Language Model
    - Returns structured JSON

    No PyMuPDF, no cross-checking, no Docling.
    """

    name: str = "vlm_base"
    description: str = "Base VLM pattern"

    @abstractmethod
    async def extract(
        self,
        pdf_bytes: bytes,
        model: str = None,
    ) -> Dict[str, Any]:
        """
        Extract structured data from PDF using VLM only.

        Args:
            pdf_bytes: Raw PDF file bytes
            model: Override model name (optional)

        Returns:
            Dict with supplier, document_date, tables, page_results
        """
        ...
