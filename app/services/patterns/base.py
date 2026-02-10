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
    """

    name: str = "base"
    description: str = "Base pattern"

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
        Extract structured data from markdown pages.

        Args:
            pages_markdown: List of raw markdown strings, one per page

        Returns:
            Dict with:
              - supplier: str or None
              - items: list of extracted items
              - page_results: list of per-page result dicts
              - flattened_pages: list of (page_no, flattened_md) for saving
        """
        ...
