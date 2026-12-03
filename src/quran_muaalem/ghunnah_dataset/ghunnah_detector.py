"""Detect all Quranic ghunnah occurrences (both ن and م) and extract context spans.

Uses the phonetic script representation from ``quran_transcript`` /
``obadx/muaalem-annotated-v3`` where nasalized ghunnah durations are represented
as repeated CTC symbols:
  - ``ن`` (count 3 or 4): noon mushaddadah / idgham kamel into noon
  - ``م`` (count 3 or 4): meem mushaddadah / idgham shafawi / idgham kamel into meem /
                          ikhfaa shafawi or iqlab (when ``meem_mokhfah == "meem"``)
  - ``ں`` (count 3): ikhfaa haqiqi (noon mokhfah)
  - ``۾`` (count 3): ikhfaa shafawi / iqlab (meem mokhfah)
  - ``ي`` / ``و`` (count 3): idgham naqis with ghunnah (noon sakinah / tanween into yaa/waw)
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from functools import lru_cache
from typing import Literal

from quran_transcript import Aya

GhunnahConsonant = Literal["ن", "م"]

# Characters whose repeated runs represent Tajweed ghunnah in quran_transcript
PURE_GHUNNAH_CHARS = {"ن", "م", "ں", "۾"}
IDGHAM_NAQIS_CHARS = {"ي", "و"}
ALL_GHUNNAH_CHARS = PURE_GHUNNAH_CHARS | IDGHAM_NAQIS_CHARS

# Uthmani helper characters for fine-grained ghunnah subtype classification
_UTH_IQLAB_MARK = "\u06e2"  # small high meem isolated form (ۢ)
_UTH_LOW_MEEM = "\u06ed"    # small low meem (ۭ)
_UTH_TANWEEN_CHARS = set("\u064b\u064c\u064d\u08f0\u08f1\u08f2")
_UTH_SHADDA = "\u0651"
_UTH_HARAKAT = set("\u064e\u064f\u0650\u06ea\u0619")


@dataclass(frozen=True)
class SegmentContextInfo:
    """Eligibility of a raw source segment for full_ayah and multi_ayah_original."""

    is_full_ayah: bool
    is_multi_ayah_original: bool
    sura_idx: int | None
    start_aya_idx: int | None
    end_aya_idx: int | None
    num_ayahs_spanned: int


@dataclass(frozen=True)
class GhunnahOccurrence:
    """A single ghunnah occurrence located within a source segment's phoneme string."""

    occurrence_index: int
    ghunnah_symbol: str
    ghunnah_consonant: GhunnahConsonant
    ghunnah_type: str
    original_symbol_count: int
    # Character span [start, end) inside the space-FREE phoneme string
    nospace_start: int
    nospace_end: int
    # Character span [start, end) inside the space-PRESERVED phoneme string
    spaced_start: int
    spaced_end: int
    # Word-level index in space-separated phonetic tokens
    word_token_index: int
    total_word_tokens: int
    # Whether a full 2-word-before + ghunnah + 2-word-after window exists in this segment
    has_window_2_words: bool
    # Character span [start, end) inside the space-FREE phoneme string for window_2_words
    window_nospace_start: int | None
    window_nospace_end: int | None
    window_phonemes_nospace: str | None
    # Isolated ghunnah target phonemes (just the ghunnah run itself)
    isolated_phonemes_nospace: str
    # Full segment target phonemes (space-free)
    segment_phonemes_nospace: str


@lru_cache(maxsize=8192)
def _aya_word_count(sura_idx: int, aya_idx: int) -> int:
    """Return number of whitespace-delimited Uthmani words in (sura_idx, aya_idx)."""
    return len(Aya(sura_idx, aya_idx).get().uthmani.split())


def classify_segment_context(row: dict) -> SegmentContextInfo:
    """Determine whether a dataset row is a complete single ayah or continuous multi-ayah.

    Strictly requires original single-segment continuity: ``multi_ayah_original`` is True
    only when a single continuous recording segment spans >= 2 consecutive ayahs
    (``end_span.aya_idx > start_span.aya_idx`` in the same surah).
    """
    start_span = row.get("start_span")
    end_span = row.get("end_span")
    if not row.get("has_quran") or not start_span or not end_span:
        return SegmentContextInfo(
            is_full_ayah=False,
            is_multi_ayah_original=False,
            sura_idx=None,
            start_aya_idx=None,
            end_aya_idx=None,
            num_ayahs_spanned=0,
        )

    s_sura = int(start_span["sura_idx"])
    e_sura = int(end_span["sura_idx"])
    s_aya = int(start_span["aya_idx"])
    e_aya = int(end_span["aya_idx"])
    s_word = int(start_span["uthmani"])
    e_word = int(end_span["uthmani"])

    has_extra_prefix = bool(row.get("has_istiaatha")) or (
        bool(row.get("has_bismillah")) and not (s_sura == 1 and s_aya == 1)
    )
    has_extra_suffix = bool(row.get("has_sadaka"))

    if s_sura != e_sura:
        return SegmentContextInfo(
            is_full_ayah=False,
            is_multi_ayah_original=False,
            sura_idx=s_sura,
            start_aya_idx=s_aya,
            end_aya_idx=e_aya,
            num_ayahs_spanned=0,
        )

    if e_aya > s_aya:
        # Genuinely continuous multi-ayah segment directly from the surah recording
        return SegmentContextInfo(
            is_full_ayah=False,
            is_multi_ayah_original=(not has_extra_prefix and not has_extra_suffix),
            sura_idx=s_sura,
            start_aya_idx=s_aya,
            end_aya_idx=e_aya,
            num_ayahs_spanned=(e_aya - s_aya + 1),
        )

    if e_aya == s_aya:
        total_words = _aya_word_count(s_sura, s_aya)
        is_full = (
            s_word == 0
            and e_word >= total_words
            and not has_extra_prefix
            and not has_extra_suffix
        )
        return SegmentContextInfo(
            is_full_ayah=is_full,
            is_multi_ayah_original=False,
            sura_idx=s_sura,
            start_aya_idx=s_aya,
            end_aya_idx=e_aya,
            num_ayahs_spanned=1 if is_full else 0,
        )

    return SegmentContextInfo(
        is_full_ayah=False,
        is_multi_ayah_original=False,
        sura_idx=s_sura,
        start_aya_idx=s_aya,
        end_aya_idx=e_aya,
        num_ayahs_spanned=0,
    )


def _build_spaced_to_nospace_map(spaced: str) -> tuple[str, list[int]]:
    """Map each character index in ``spaced`` to its index in the space-free string."""
    nospace_chars: list[str] = []
    index_map: list[int] = []
    for ch in spaced:
        index_map.append(len(nospace_chars))
        if ch != " ":
            nospace_chars.append(ch)
    index_map.append(len(nospace_chars))
    return "".join(nospace_chars), index_map


def _classify_ghunnah_subtype(
    symbol: str,
    run_len: int,
    spaced_phonemes: str,
    spaced_start: int,
    spaced_end: int,
    uthmani_text: str,
) -> tuple[GhunnahConsonant, str]:
    """Classify a detected ghunnah symbol run into (consonant, fine_grained_type)."""
    after_char = spaced_phonemes[spaced_end] if spaced_end < len(spaced_phonemes) else ""
    at_end = spaced_end >= len(spaced_phonemes.rstrip())

    if symbol == "ں":
        return "ن", "ikhfaa_noon"

    if symbol == "ي":
        return "ن", "idgham_naqis_yaa"

    if symbol == "و":
        return "ن", "idgham_naqis_waw"

    if symbol == "۾":
        # Distinguish iqlab (نۢ / tanween + ب) from ikhfaa shafawi (م + ب)
        if _UTH_IQLAB_MARK in uthmani_text:
            # Heuristic refined below when both occur; keep accurate default
            return "م", "ikhfaa_shafawi_or_iqlab"
        return "م", "ikhfaa_shafawi"

    if symbol == "ن":
        if run_len == 3 and at_end:
            return "ن", "noon_mushaddadah_terminal"
        # Check if noon+noon idgham or word-internal noon mushaddadah
        # In phonemes, word-internal noon shaddah starts/sits inside a word;
        # cross-word idgham kamel merges two words without space.
        return "ن", "noon_mushaddadah_or_idgham_noon"

    if symbol == "م":
        if run_len == 3 and after_char == "ب":
            # Moshafs with meem_mokhfah == "meem" emit ممم before ب
            if _UTH_IQLAB_MARK in uthmani_text:
                return "م", "ikhfaa_shafawi_or_iqlab"
            return "م", "ikhfaa_shafawi"
        if run_len == 3 and at_end:
            return "م", "meem_mushaddadah_terminal"
        return "م", "meem_mushaddadah_or_idgham_meem"

    raise ValueError(f"Unsupported ghunnah symbol: {symbol!r}")


def _refine_uthmani_subtypes(
    occurrences: list[tuple[str, int, int, int]],
    spaced_phonemes: str,
    uthmani_text: str,
) -> list[tuple[GhunnahConsonant, str]]:
    """Refine fine-grained Tajweed ghunnah types using ordered Uthmani cues."""
    # Mirror DeleteShaddaAtBeginning: a shaddah on the very first letter of a segment
    # is NOT pronounced as mushaddadah (it is a residual idgham mark from the prior word).
    clean_uth = re.sub(r"^(.)\u0651", r"\1", uthmani_text.strip())

    # Extract ordered Uthmani cues for each broad family so multi-ghunnah segments
    # distinguish iqlab vs ikhfaa_shafawi, idgham_shafawi vs idgham_kamel_meem vs
    # meem_mushaddadah, and idgham_kamel_noon vs noon_mushaddadah.
    iqlab_or_shafawi_cues: list[str] = []
    # Match either iqlab (نۢ / tanween+ۢ before ب) or meem sakinah before ب
    for m in re.finditer(
        r"(?:ن\u06e2|[\u064b\u064c\u064d]\u06e2|\u06e2)\s*ب|م(?![\u064e\u064f\u0650\u0651\u0652])\s*ب",
        clean_uth,
    ):
        txt = m.group(0)
        if _UTH_IQLAB_MARK in txt:
            iqlab_or_shafawi_cues.append("iqlab")
        else:
            iqlab_or_shafawi_cues.append("ikhfaa_shafawi")

    meem_shadda_cues: list[str] = []
    for m in re.finditer(
        r"(?:(م)|([ن\u064b\u064c\u064d\u08f0\u08f1\u08f2])[^\s]*?)\s+م\u0651|م\u0651",
        clean_uth,
    ):
        if m.group(1):
            meem_shadda_cues.append("idgham_shafawi")
        elif m.group(2):
            meem_shadda_cues.append("idgham_kamel_meem")
        else:
            meem_shadda_cues.append("meem_mushaddadah")

    noon_shadda_cues: list[str] = []
    for m in re.finditer(
        r"(?:[ن\u064b\u064c\u064d\u08f0\u08f1\u08f2][^\s]*?\s+)ن\u0651|ن\u0651",
        clean_uth,
    ):
        if " " in m.group(0):
            noon_shadda_cues.append("idgham_kamel_noon")
        else:
            noon_shadda_cues.append("noon_mushaddadah")

    iq_idx = 0
    ms_idx = 0
    ns_idx = 0
    results: list[tuple[GhunnahConsonant, str]] = []
    for symbol, run_len, s_start, s_end in occurrences:
        consonant, coarse = _classify_ghunnah_subtype(
            symbol, run_len, spaced_phonemes, s_start, s_end, uthmani_text
        )
        if coarse in {"ikhfaa_shafawi", "ikhfaa_shafawi_or_iqlab"}:
            if iq_idx < len(iqlab_or_shafawi_cues):
                coarse = iqlab_or_shafawi_cues[iq_idx]
                iq_idx += 1
            elif coarse == "ikhfaa_shafawi_or_iqlab":
                coarse = "iqlab"
        elif coarse == "meem_mushaddadah_or_idgham_meem":
            if ms_idx < len(meem_shadda_cues):
                coarse = meem_shadda_cues[ms_idx]
                ms_idx += 1
            else:
                coarse = "meem_mushaddadah"
        elif coarse == "noon_mushaddadah_or_idgham_noon":
            if ns_idx < len(noon_shadda_cues):
                coarse = noon_shadda_cues[ns_idx]
                ns_idx += 1
            else:
                coarse = "noon_mushaddadah"
        results.append((consonant, coarse))
    return results


def detect_ghunnah_occurrences(
    spaced_phonemes: str,
    uthmani_text: str = "",
    include_idgham_naqis: bool = True,
) -> list[GhunnahOccurrence]:
    """Find all eligible ghunnah symbol runs in a segment's phonetic script.

    Args:
        spaced_phonemes: Phonetic script string (with spaces at phonetic word boundaries).
        uthmani_text: Corresponding Uthmani Arabic text (used for fine-grained type labels).
        include_idgham_naqis: Whether to include idgham naqis with ghunnah (``ييي``, ``ووو``).

    Returns:
        Ordered list of ``GhunnahOccurrence`` objects.
    """
    if not spaced_phonemes:
        return []

    spaced = re.sub(r"\s+", " ", spaced_phonemes.strip())
    nospace, s2n = _build_spaced_to_nospace_map(spaced)

    # Locate phonetic word spans (start, end) in spaced string
    word_spans: list[tuple[int, int]] = [
        (m.start(), m.end()) for m in re.finditer(r"\S+", spaced)
    ]
    total_words = len(word_spans)

    # Find all maximal runs of ghunnah characters
    raw_runs: list[tuple[str, int, int, int]] = []
    allowed_chars = ALL_GHUNNAH_CHARS if include_idgham_naqis else PURE_GHUNNAH_CHARS
    pattern = re.compile(r"([" + "".join(sorted(allowed_chars)) + r"])\1{2,}")
    for m in pattern.finditer(spaced):
        sym = m.group(1)
        run_len = m.end() - m.start()
        if sym in IDGHAM_NAQIS_CHARS and run_len != 3:
            # Only exact 3-symbol runs of ي/و correspond to idgham naqis with ghunnah
            continue
        if run_len < 3:
            continue
        raw_runs.append((sym, run_len, m.start(), m.end()))

    if not raw_runs:
        return []

    subtypes = _refine_uthmani_subtypes(raw_runs, spaced, uthmani_text)
    occurrences: list[GhunnahOccurrence] = []

    for occ_idx, ((sym, run_len, s_start, s_end), (consonant, g_type)) in enumerate(
        zip(raw_runs, subtypes)
    ):
        ns_start = s2n[s_start]
        ns_end = s2n[s_end]
        assert nospace[ns_start:ns_end] == sym * run_len

        # Find containing phonetic word token
        w_idx = -1
        for i, (ws, we) in enumerate(word_spans):
            if ws <= s_start and s_end <= we:
                w_idx = i
                break
        if w_idx == -1:
            continue

        # 2 words before + ghunnah word + 2 words after
        has_win = w_idx >= 2 and (w_idx + 2) < total_words
        if has_win:
            win_spaced_start = word_spans[w_idx - 2][0]
            win_spaced_end = word_spans[w_idx + 2][1]
            win_ns_start = s2n[win_spaced_start]
            win_ns_end = s2n[win_spaced_end]
            win_ph = nospace[win_ns_start:win_ns_end]
        else:
            win_ns_start = None
            win_ns_end = None
            win_ph = None

        occurrences.append(
            GhunnahOccurrence(
                occurrence_index=occ_idx,
                ghunnah_symbol=sym,
                ghunnah_consonant=consonant,
                ghunnah_type=g_type,
                original_symbol_count=run_len,
                nospace_start=ns_start,
                nospace_end=ns_end,
                spaced_start=s_start,
                spaced_end=s_end,
                word_token_index=w_idx,
                total_word_tokens=total_words,
                has_window_2_words=has_win,
                window_nospace_start=win_ns_start,
                window_nospace_end=win_ns_end,
                window_phonemes_nospace=win_ph,
                isolated_phonemes_nospace=sym * run_len,
                segment_phonemes_nospace=nospace,
            )
        )

    return occurrences


def apply_symbol_extension(
    target_phonemes: str,
    local_ghunnah_start: int,
    local_ghunnah_end: int,
    extra_symbols: int,
) -> str:
    """Extend a ghunnah run inside ``target_phonemes`` by ``extra_symbols`` symbols.

    For ``normal_spliced``, pass ``extra_symbols=0`` (returns identical string).
    For ``extended_plus2``, pass ``extra_symbols=2`` (appends 2 identical ghunnah symbols).
    """
    if extra_symbols == 0:
        return target_phonemes
    if extra_symbols < 0:
        raise ValueError("extra_symbols must be >= 0")
    span = target_phonemes[local_ghunnah_start:local_ghunnah_end]
    if not span or len(set(span)) != 1:
        raise ValueError(
            f"Expected uniform ghunnah symbol span at [{local_ghunnah_start}:{local_ghunnah_end}], got {span!r}"
        )
    sym = span[0]
    return (
        target_phonemes[:local_ghunnah_end]
        + (sym * extra_symbols)
        + target_phonemes[local_ghunnah_end:]
    )
