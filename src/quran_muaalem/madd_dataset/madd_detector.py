"""Detect all Quranic Madd (المد) occurrences across all 12 Tajweed types & 5 symbols.

In ``quran_transcript`` / ``obadx/muaalem-annotated-v3``, vowel elongation (Madd) is
represented as repeated CTC vowel/glide symbols:
  - ``ا`` (Alif Madd, count 2/4/5/6): after fatha ``َ``
  - ``ۥ`` (Waw Madd, count 2/4/5/6): after damma ``ُ``
  - ``ۦ`` (Yaa Madd, count 2/4/5/6): after kasra ``ِ``
  - ``ي`` / ``و`` (Leen Madd, count 2/3/5): after fatha ``َ`` immediately before a
    pausal consonant (``قُرَيييش``, ``خَوووف``) or ``عٓ`` in Al-Huruf Al-Muqatta'ah.

Strictly distinguishes ``madd_leen`` from ``idgham_naqis`` (Ghunnah) so there is zero
overlap between Madd and Ghunnah targets during joint training.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from ..ghunnah_dataset.ghunnah_detector import (
    SegmentContextInfo,
    _build_spaced_to_nospace_map,
    classify_segment_context,
)

MaddVowelFamily = Literal["ا", "و", "ي"]

PURE_MADD_SYMBOLS = {"ا", "ۥ", "ۦ"}
LEEN_MADD_SYMBOLS = {"ي", "و"}
ALL_MADD_SYMBOLS = PURE_MADD_SYMBOLS | LEEN_MADD_SYMBOLS

MADD_SYMBOL_TO_FAMILY: dict[str, MaddVowelFamily] = {
    "ا": "ا",
    "ۥ": "و",
    "ۦ": "ي",
    "و": "و",
    "ي": "ي",
}

MADD_TYPE_ARABIC_NAME: dict[str, str] = {
    "madd_tabii": "المد الطبيعي",
    "madd_badal": "مد البدل",
    "madd_iwad": "مد العوض",
    "madd_silah_sughra": "مد الصلة الصغرى",
    "madd_silah_kubra": "مد الصلة الكبرى",
    "madd_munfasil": "المد الجائز المنفصل",
    "madd_muttasil": "المد الواجب المتصل",
    "madd_muttasil_waqf": "المد المتصل وقفاً",
    "madd_aared": "المد العارض للسكون",
    "madd_leen": "مد اللين",
    "madd_lazim_kalimi": "المد اللازم الكلمي",
    "madd_lazim_harfi": "المد اللازم الحرفي",
}

MADD_TYPE_ENGLISH_NAME: dict[str, str] = {
    "madd_tabii": "Natural Madd (Tabii)",
    "madd_badal": "Madd Badal",
    "madd_iwad": "Madd Iwad",
    "madd_silah_sughra": "Madd Silah Sughra",
    "madd_silah_kubra": "Madd Silah Kubra",
    "madd_munfasil": "Madd Munfasil",
    "madd_muttasil": "Madd Muttasil",
    "madd_muttasil_waqf": "Madd Muttasil (Waqf)",
    "madd_aared": "Madd Aared lil-Sukoon",
    "madd_leen": "Madd Leen",
    "madd_lazim_kalimi": "Madd Lazim Kalimi",
    "madd_lazim_harfi": "Madd Lazim Harfi",
}

_HARAKAT_SET = {"َ", "ُ", "ِ"}
_UTH_SMALL_WAW = "\u06e5"   # ۥ
_UTH_SMALL_YAA = "\u06e6"   # ۦ
_UTH_MADD_SIGN = "\u0653"   # ٓ
_UTH_TANWEEN_FATH = {"\u064b", "\u08f0"}  # ً / ࣰ

# Known Huruf Muqatta'ah Uthmani words (used to label madd_lazim_harfi cleanly)
_MUQATTAA_RE = re.compile(
    r"^(?:الٓمٓ|الٓمٓصٓ|الٓر|الٓمٓر|كٓهيعٓصٓ|طه|طسٓمٓ|طسٓ|يسٓ|صٓ|حمٓ|عٓسٓقٓ|قٓ|نٓ)$"
)


@dataclass(frozen=True)
class MaddOccurrence:
    """A single Madd occurrence located within a source segment's phoneme string."""

    occurrence_index: int
    madd_symbol: str
    madd_family: MaddVowelFamily
    madd_type: str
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
    # Whether a full 2-word-before + madd + 2-word-after window exists
    has_window_2_words: bool
    window_nospace_start: int | None
    window_nospace_end: int | None
    window_phonemes_nospace: str | None
    # Isolated madd target phonemes (preceding consonant+vowel + madd run + optional coda)
    isolated_nospace_start: int
    isolated_nospace_end: int
    isolated_phonemes_nospace: str
    # Full segment target phonemes (space-free)
    segment_phonemes_nospace: str


def _is_leen_run(spaced_phonemes: str, start: int, end: int) -> bool:
    """Return True iff ``spaced_phonemes[start:end]`` (``ي`` or ``و`` run) is Madd Leen.

    In ``quran_transcript``:
      - Madd Leen is preceded by fatha ``َ`` and followed by a single final consonant
        at end-of-segment (``قُرَيييش``, ``خَوووف``, ``بَيييت``) — OR ``عٓ`` (``عَييين`` / ``عَيييين``).
      - Idgham Naqis with ghunnah is ALWAYS followed by a harakah (``َ``, ``ُ``, ``ِ``)
        immediately after the ``ي``/``و`` run (e.g. ``مَيييَقُۥۥل``), never by a consonant!
    """
    if start <= 0 or spaced_phonemes[start - 1] != "َ":
        return False
    tail = spaced_phonemes[end:].rstrip()
    if not tail:
        return False
    # If the very next char is a short vowel (harakah), this is idgham naqis or geminate, NOT leen
    if tail[0] in _HARAKAT_SET:
        return False
    # At pause: single consonant at segment end (e.g. ش, ف, ت, ن, م, ب, ر, ل)
    if len(tail) == 1 and tail[0] != " ":
        return True
    # Also handle `عَييين` inside `كهيعص` / `عسق` where `ن` may be followed by space/ikhfaa
    if tail[0] in {"ن", "ں"} and start >= 2 and spaced_phonemes[start - 2] == "ع":
        return True
    return False


def _classify_madd_type(
    symbol: str,
    run_len: int,
    spaced_phonemes: str,
    start: int,
    end: int,
    uthmani_text: str,
    word_idx: int,
    total_words: int,
) -> str:
    """Classify a Madd phoneme run into one of the 12 fine-grained Tajweed Madd types."""
    if symbol in LEEN_MADD_SYMBOLS:
        return "madd_leen"

    before = spaced_phonemes[:start]
    after = spaced_phonemes[end:]
    after_stripped = after.lstrip()
    tail_rstripped = after.rstrip()

    # Check Huruf Muqatta'ah (e.g. الٓمٓ, طسٓمٓ, حمٓ, قٓ, نٓ)
    uth_words = uthmani_text.strip().split()
    first_uth = uth_words[0] if uth_words else ""
    is_muqattaa_seg = bool(_MUQATTAA_RE.match(first_uth)) and word_idx <= 3

    # 1. Length >= 6: Lazim (Harfi vs Kalimi) or Aared / Muttasil Waqf at 6
    if run_len >= 6:
        if is_muqattaa_seg:
            return "madd_lazim_harfi"
        # Muttasil at pause (followed by final hamza at end of segment)
        if tail_rstripped == "ء":
            return "madd_muttasil_waqf"
        # Lazim Kalimi: followed by geminated consonant (CC) or sukoon inside word
        if len(tail_rstripped) >= 2 and tail_rstripped[0] == tail_rstripped[1]:
            return "madd_lazim_kalimi"
        # Aared at 6 (single consonant at segment end, no shadda)
        if len(tail_rstripped) == 1 and tail_rstripped[0] != " ":
            return "madd_aared"
        return "madd_lazim_kalimi"

    # 2. Length 4 or 5: Munfasil / Silah Kubra / Muttasil / Muttasil Waqf / Aared
    if run_len in (4, 5):
        # Followed by final consonant at segment end -> Aared or Muttasil Waqf
        if tail_rstripped == "ء":
            return "madd_muttasil_waqf"
        if len(tail_rstripped) == 1 and tail_rstripped[0] != " ":
            return "madd_aared"

        # Followed by space then hamza -> Munfasil or Silah Kubra
        if after.startswith(" ") and after_stripped.startswith("ء"):
            # Silah Kubra: preceding syllable is هُ or هِ (haa damir) with small waw/yaa
            if symbol in ("ۥ", "ۦ") and len(before) >= 2 and before[-2] == "ه":
                if (_UTH_SMALL_WAW + _UTH_MADD_SIGN in uthmani_text) or (
                    _UTH_SMALL_YAA + _UTH_MADD_SIGN in uthmani_text
                ):
                    return "madd_silah_kubra"
            return "madd_munfasil"

        # Followed directly by hamza inside the same word (or prefixed يَاأَيُّهَا / هَاؤُمُ)
        if after.startswith("ء"):
            # In quran_transcript, يَـٰٓأَيُّهَا and هَـٰٓأَنتُمْ are Monfasel even without space
            if symbol == "ا" and (
                before.endswith("يَ") or before.endswith("هَ")
            ) and (
                "يَـٰٓأَ" in uthmani_text
                or "يَـٰٓأُ" in uthmani_text
                or "هَـٰٓأَ" in uthmani_text
                or "هَـٰٓؤُ" in uthmani_text
            ):
                return "madd_munfasil"
            return "madd_muttasil"

        # Fallback for len 4/5
        if len(tail_rstripped) <= 2:
            return "madd_aared"
        return "madd_munfasil"

    # 3. Length == 2: Tabii, Badal, Iwad, Silah Sughra, or Aared (at 2 harakat)
    # 3a. Madd Iwad: Alif at very end of segment when Uthmani ends with tanween fath
    if symbol == "ا" and not tail_rstripped:
        last_uth = uth_words[-1] if uth_words else ""
        if any(ch in last_uth for ch in _UTH_TANWEEN_FATH):
            return "madd_iwad"

    # 3b. Madd Aared at 2 harakat (single consonant at very end of segment)
    if len(tail_rstripped) == 1 and tail_rstripped[0] != " ":
        return "madd_aared"

    # 3c. Madd Silah Sughra: هُۥۥ / هِۦۦ followed by space (word boundary) & small waw/yaa in Uthmani
    if symbol in ("ۥ", "ۦ") and len(before) >= 2 and before[-2] == "ه" and after.startswith(" "):
        if (_UTH_SMALL_WAW in uthmani_text) or (_UTH_SMALL_YAA in uthmani_text):
            return "madd_silah_sughra"

    # 3d. Madd Badal: preceded immediately by hamza + matching harakah (ءَاا / ءِۦۦ / ءُۥۥ)
    if len(before) >= 2 and before[-2] == "ء":
        return "madd_badal"

    return "madd_tabii"


def detect_madd_occurrences(
    spaced_phonemes: str,
    uthmani_text: str = "",
    include_leen: bool = True,
) -> list[MaddOccurrence]:
    """Locate every Madd occurrence in ``spaced_phonemes`` with exact spans & types.

    Args:
        spaced_phonemes: Phonetic script WITH word spaces from ``obadx/muaalem-annotated-v3``.
        uthmani_text: Matching Uthmani Arabic text (used for fine-grained type labels).
        include_leen: Whether to include Madd Leen (``َيي`` / ``َوو``).
    """
    if not spaced_phonemes:
        return []

    nospace, sp_to_ns = _build_spaced_to_nospace_map(spaced_phonemes)
    if not nospace:
        return []

    # Build word spans inside spaced_phonemes
    word_spans: list[tuple[int, int]] = [
        (m.start(), m.end()) for m in re.finditer(r"\S+", spaced_phonemes)
    ]
    total_words = len(word_spans)

    raw_matches: list[tuple[str, int, int]] = []
    i = 0
    n = len(spaced_phonemes)
    while i < n:
        ch = spaced_phonemes[i]
        if ch in ALL_MADD_SYMBOLS:
            j = i + 1
            while j < n and spaced_phonemes[j] == ch:
                j += 1
            run_len = j - i
            if ch in PURE_MADD_SYMBOLS and run_len >= 2:
                raw_matches.append((ch, i, j))
            elif include_leen and ch in LEEN_MADD_SYMBOLS and run_len >= 1:
                if _is_leen_run(spaced_phonemes, i, j):
                    raw_matches.append((ch, i, j))
            i = j
        else:
            i += 1

    results: list[MaddOccurrence] = []
    for occ_idx, (sym, s_start, s_end) in enumerate(raw_matches):
        ns_start = sp_to_ns[s_start]
        ns_end = sp_to_ns[s_end]
        run_len = ns_end - ns_start
        if sym in PURE_MADD_SYMBOLS and run_len < 2:
            continue
        if sym in LEEN_MADD_SYMBOLS and run_len < 1:
            continue

        # Find containing word index
        w_idx = 0
        for wi, (ws, we) in enumerate(word_spans):
            if ws <= s_start < we:
                w_idx = wi
                break

        madd_type = _classify_madd_type(
            symbol=sym,
            run_len=run_len,
            spaced_phonemes=spaced_phonemes,
            start=s_start,
            end=s_end,
            uthmani_text=uthmani_text,
            word_idx=w_idx,
            total_words=total_words,
        )

        # 2-word-before + target word + 2-word-after window
        has_win = total_words >= 5 and w_idx >= 2 and (w_idx + 2) < total_words
        win_ns_s: int | None = None
        win_ns_e: int | None = None
        win_ph: str | None = None
        if has_win:
            w_sp_s = word_spans[w_idx - 2][0]
            w_sp_e = word_spans[w_idx + 2][1]
            win_ns_s = sp_to_ns[w_sp_s]
            win_ns_e = sp_to_ns[w_sp_e]
            win_ph = nospace[win_ns_s:win_ns_e]

        # Isolated madd context: include the onset consonant + harakah before the madd
        # (2 chars back if available inside the same word) + optional 1 following char
        # so the isolated clip is an intelligible phonetic syllable (e.g. `ضَاااااال`).
        word_ns_s = sp_to_ns[word_spans[w_idx][0]]
        word_ns_e = sp_to_ns[word_spans[w_idx][1]]
        iso_ns_s = max(word_ns_s, ns_start - 2)
        iso_ns_e = min(word_ns_e, ns_end + 1)
        iso_ph = nospace[iso_ns_s:iso_ns_e]

        results.append(
            MaddOccurrence(
                occurrence_index=occ_idx,
                madd_symbol=sym,
                madd_family=MADD_SYMBOL_TO_FAMILY[sym],
                madd_type=madd_type,
                original_symbol_count=run_len,
                nospace_start=ns_start,
                nospace_end=ns_end,
                spaced_start=s_start,
                spaced_end=s_end,
                word_token_index=w_idx,
                total_word_tokens=total_words,
                has_window_2_words=has_win,
                window_nospace_start=win_ns_s,
                window_nospace_end=win_ns_e,
                window_phonemes_nospace=win_ph,
                isolated_nospace_start=iso_ns_s,
                isolated_nospace_end=iso_ns_e,
                isolated_phonemes_nospace=iso_ph,
                segment_phonemes_nospace=nospace,
            )
        )
    return results


__all__ = [
    "ALL_MADD_SYMBOLS",
    "LEEN_MADD_SYMBOLS",
    "MADD_SYMBOL_TO_FAMILY",
    "MADD_TYPE_ARABIC_NAME",
    "MADD_TYPE_ENGLISH_NAME",
    "MaddOccurrence",
    "MaddVowelFamily",
    "PURE_MADD_SYMBOLS",
    "SegmentContextInfo",
    "classify_segment_context",
    "detect_madd_occurrences",
]
