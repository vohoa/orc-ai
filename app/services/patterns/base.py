"""
OCR AI - Pattern Base Class

Abstract base for PDF processing patterns. Each pattern handles
a specific type of PDF document format.
"""
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any, Optional


class BasePattern(ABC):
    """
    Abstract base for PDF processing patterns.

    Each pattern defines:
    - name/description for identification
    - can_handle() to detect if a PDF matches this pattern
    - extract() to process markdown pages into structured JSON

    Patterns with needs_raw_pdf=True bypass Docling and handle
    their own OCR pipeline (e.g., VLM-based OCR).
    """

    name: str = "base"
    description: str = "Base pattern"
    needs_raw_pdf: bool = False  # If True, pattern handles its own OCR

    @abstractmethod
    def can_handle(self, pages_markdown: List[str]) -> bool:
        """
        Check if this pattern can handle the given PDF content.

        Args:
            pages_markdown: List of raw markdown strings, one per page

        Returns:
            True if this pattern matches the PDF format
        """
        ...

    @abstractmethod
    def extract(
        self,
        pages_markdown: List[str],
    ) -> Dict[str, Any]:
        """
        Extract structured data from markdown pages (sync).

        Args:
            pages_markdown: List of raw markdown strings, one per page

        Returns:
            Dict with supplier, items, page_results, flattened_pages
        """
        ...

    async def extract_async(
        self,
        pages_markdown: List[str],
    ) -> Dict[str, Any]:
        """
        Extract structured data (async version).
        Override for patterns that need async (e.g., LLM calls).
        Default: delegates to sync extract().
        """
        return self.extract(pages_markdown)

    async def extract_from_pdf_async(
        self,
        pdf_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        Extract data directly from PDF bytes (for needs_raw_pdf patterns).
        Override this if the pattern handles its own OCR pipeline.
        Default: raises NotImplementedError.
        """
        raise NotImplementedError(
            f"Pattern {self.name} has needs_raw_pdf=True but "
            "does not implement extract_from_pdf_async()"
        )
