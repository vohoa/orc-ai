"""
OCR AI - Pattern Registry

Auto-discovers and registers all available patterns.
Provides detect_pattern() to find the right pattern for a PDF.
"""

from typing import List, Optional

from app.services.patterns.base import BasePattern
from app.services.patterns.pattern1 import Pattern1
from app.services.patterns.pattern2 import Pattern2
from app.services.patterns.pattern3 import Pattern3
from app.services.patterns.pattern4 import Pattern4
from app.services.patterns.pattern5 import Pattern5
from app.services.patterns.pattern6 import Pattern6


# ──────────────────────────────────────────────
# Register all patterns here (order = priority)
# ──────────────────────────────────────────────

REGISTERED_PATTERNS: List[BasePattern] = [
    Pattern1(),
    Pattern2(),
    Pattern3(),
    Pattern4(),
    Pattern5(),
    Pattern6(),
]

# Quick lookup by name
PATTERN_MAP = {p.name: p for p in REGISTERED_PATTERNS}


def detect_pattern(pages_markdown: List[str]) -> Optional[BasePattern]:
    """
    Try each registered pattern and return the first one that matches.

    Args:
        pages_markdown: List of raw markdown strings, one per page

    Returns:
        Matching pattern instance, or None if no pattern matches
    """
    for pattern in REGISTERED_PATTERNS:
        if pattern.can_handle(pages_markdown):
            return pattern
    return None


def get_pattern(name: str) -> Optional[BasePattern]:
    """
    Get a pattern by name.

    Args:
        name: Pattern name (e.g., "pattern1")

    Returns:
        Pattern instance, or None if not found
    """
    return PATTERN_MAP.get(name)
