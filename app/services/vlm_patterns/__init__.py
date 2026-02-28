"""
OCR AI - VLM Pattern Registry

Registry for VLM-only patterns (no PyMuPDF cross-check).
Completely independent from app.services.patterns.
"""

from typing import Optional, List

from app.services.vlm_patterns.base import BaseVLMPattern
from app.services.vlm_patterns.generic import VLMGenericPattern
from app.services.vlm_patterns.pattern1 import VLMPattern1
from app.services.vlm_patterns.pattern2 import VLMPattern2
from app.services.vlm_patterns.pattern3 import VLMPattern3
from app.services.vlm_patterns.pattern4 import VLMPattern4
from app.services.vlm_patterns.pattern5 import VLMPattern5
from app.services.vlm_patterns.pattern6 import VLMPattern6
from app.services.vlm_patterns.pattern7 import VLMPattern7
from app.services.vlm_patterns.pattern8 import VLMPattern8
from app.services.vlm_patterns.pattern9 import VLMPattern9
from app.services.vlm_patterns.pattern10 import VLMPattern10


# ──────────────────────────────────────────────
# Register all VLM patterns here
# ──────────────────────────────────────────────

REGISTERED_VLM_PATTERNS: List[BaseVLMPattern] = [
    VLMGenericPattern(),
    VLMPattern1(),
    VLMPattern2(),
    VLMPattern3(),
    VLMPattern4(),
    VLMPattern5(),
    VLMPattern6(),
    VLMPattern7(),
    VLMPattern8(),
    VLMPattern9(),
    VLMPattern10(),
]

# Quick lookup by name
VLM_PATTERN_MAP = {p.name: p for p in REGISTERED_VLM_PATTERNS}

# Default pattern
DEFAULT_VLM_PATTERN = "generic"


def get_vlm_pattern(name: str) -> Optional[BaseVLMPattern]:
    """
    Get a VLM pattern by name.

    Args:
        name: Pattern name (e.g., "generic")

    Returns:
        VLM pattern instance, or None if not found
    """
    return VLM_PATTERN_MAP.get(name)


def list_vlm_patterns() -> List[dict]:
    """
    List all available VLM patterns with metadata.

    Returns:
        List of dicts with name, description
    """
    return [
        {
            "name": p.name,
            "description": p.description,
        }
        for p in REGISTERED_VLM_PATTERNS
    ]
