"""Quranic ghunnah duration modeling dataset generation pipeline."""

from .ghunnah_detector import (
    GhunnahOccurrence,
    SegmentContextInfo,
    classify_segment_context,
    detect_ghunnah_occurrences,
    apply_symbol_extension,
)
from .splicer import (
    SpliceResult,
    splice_three_segments,
    build_ghunnah_pair_waveforms,
)

__all__ = [
    "GhunnahOccurrence",
    "SegmentContextInfo",
    "classify_segment_context",
    "detect_ghunnah_occurrences",
    "apply_symbol_extension",
    "SpliceResult",
    "splice_three_segments",
    "build_ghunnah_pair_waveforms",
]
