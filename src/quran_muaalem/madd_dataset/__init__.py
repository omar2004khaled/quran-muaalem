"""Madd (المد) duration detection and multi-type dataset generation pipeline."""

from .madd_detector import (
    ALL_MADD_SYMBOLS,
    LEEN_MADD_SYMBOLS,
    MADD_TYPE_ARABIC_NAME,
    MADD_TYPE_ENGLISH_NAME,
    PURE_MADD_SYMBOLS,
    MaddOccurrence,
    detect_madd_occurrences,
)

__all__ = [
    "ALL_MADD_SYMBOLS",
    "LEEN_MADD_SYMBOLS",
    "MADD_TYPE_ARABIC_NAME",
    "MADD_TYPE_ENGLISH_NAME",
    "PURE_MADD_SYMBOLS",
    "MaddOccurrence",
    "detect_madd_occurrences",
]
