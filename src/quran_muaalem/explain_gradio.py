from dataclasses import replace as _dc_replace
from html import escape as _html_escape
from typing import Any, Literal, Sequence
import re
import diff_match_patch as dmp
import numpy as np
from quran_transcript import chunck_phonemes, explain_error

from .explain import expalin_sifat, segment_groups
from .ghunnah_lora.eval_metrics import decode_phonemes_with_spans
from .modeling.vocab import SIFAT_ATTR_TO_ARABIC_WITHOUT_BRACKETS

_GHUNNAH_CHARS = {"ن", "م", "ں", "۾", "ي", "و"}
_SYMBOL_TO_CONSONANT = {"ن": "ن", "ں": "ن", "ي": "ن", "و": "ن", "م": "م", "۾": "م"}
_SYMBOL_ARABIC_NAME = {
    "ن": "نون مشددة / إدغام نون (ن)",
    "م": "ميم مشددة / إدغام ميم (م)",
    "ں": "إخفاء حقيقي (نون مخفاة ں)",
    "۾": "إخفاء شفوي / إقلاب (ميم مخفاة ۾)",
    "ي": "إدغام ناقص بغنة في الياء (ي)",
    "و": "إدغام ناقص بغنة في الواو (و)",
}
_SYMBOL_ENGLISH_NAME = {
    "ن": "Noon Mushaddadah / Idgham Noon (ن)",
    "م": "Meem Mushaddadah / Idgham Meem (م)",
    "ں": "Ikhfaa Haqiqi (hidden noon ں)",
    "۾": "Ikhfaa Shafawi / Iqlab (hidden meem ۾)",
    "ي": "Idgham Naqis with Ghunnah in Yaa (ي)",
    "و": "Idgham Naqis with Ghunnah in Waw (و)",
}
_SIFAT_LEVEL_NAMES = {
    "hams_or_jahr": ("الهمس والجهر", "Hams / Jahr (Whisper vs. Voiced)"),
    "shidda_or_rakhawa": ("الشدة والرخاوة", "Shidda / Rakhawa (Plosive vs. Fricative)"),
    "tafkheem_or_taqeeq": ("التفخيم والترقيق", "Tafkheem / Tarqeeq (Heavy vs. Light)"),
    "itbaq": ("الإطباق والانفتاح", "Itbaq / Infitah (Adhesion vs. Openness)"),
    "safeer": ("الصفير", "Safeer (Whistling sibilance)"),
    "qalqla": ("القلقلة", "Qalqalah (Echoing bounce)"),
    "tikraar": ("التكرار", "Tikraar (Trill)"),
    "tafashie": ("التفشي", "Tafashie (Air diffusion)"),
    "istitala": ("الاستطالة", "Istitala (Elongation)"),
    "ghonna": ("الغنة", "Ghunnah (Nasalization)"),
}


def _leading_symbol_count(chunk: str, symbol: str) -> int:
    cnt = 0
    for ch in chunk:
        if ch == symbol:
            cnt += 1
        else:
            break
    return cnt


def _frame_rms(arr: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Compute 25 ms RMS frames (10 ms hop) for a 1D float32 audio array."""
    frame_len = max(1, int(0.025 * sample_rate))
    hop_len = max(1, int(0.010 * sample_rate))
    if len(arr) < frame_len:
        return np.array([], dtype=np.float32), hop_len
    n_frames = 1 + (len(arr) - frame_len) // hop_len
    rms = np.empty(n_frames, dtype=np.float32)
    for k in range(n_frames):
        chunk = arr[k * hop_len : k * hop_len + frame_len]
        rms[k] = float(np.sqrt(np.mean(chunk * chunk)))
    return rms, hop_len


def _compute_voiced_span_ms(
    wave: Any,
    start_sec: float,
    end_sec: float,
    sample_rate: int = 16000,
    noise_floor: float | None = None,
    speech_rms: float | None = None,
) -> tuple[float, float]:
    """Measure continuous noise-free voiced duration (ms) inside ``[start_sec, end_sec]``.

    Uses utterance-level noise floor (10th percentile RMS) and robust speech energy
    (90th percentile RMS) so stationary background noise is excluded and transient
    mic clicks cannot suppress a real ghunnah.
    """
    raw_ms = max(0.0, (end_sec - start_sec) * 1000.0)
    if wave is None or raw_ms <= 0.0:
        return round(raw_ms, 1), 1.0

    arr = np.asarray(wave, dtype=np.float32).reshape(-1)
    s_idx = max(0, min(len(arr), int(round(start_sec * sample_rate))))
    e_idx = max(s_idx, min(len(arr), int(round(end_sec * sample_rate))))
    seg = arr[s_idx:e_idx]
    rms, hop_len = _frame_rms(seg, sample_rate=sample_rate)
    if len(rms) == 0:
        return round(raw_ms, 1), 1.0

    seg_p90 = float(np.percentile(rms, 90))
    if seg_p90 < 1e-4:
        return 0.0, 0.0

    nf = float(noise_floor) if noise_floor is not None else float(np.percentile(rms, 10))
    sp = float(speech_rms) if speech_rms is not None else seg_p90

    # If the clip has clear contrast between speech and background noise floor,
    # require frames to sit cleanly above the noise floor.
    if sp > nf * 1.4:
        thresh = max(1e-4, nf + 0.18 * (sp - nf), nf * 1.25)
    else:
        thresh = max(1e-4, 0.15 * seg_p90)

    active = rms >= thresh
    voiced_indices = np.flatnonzero(active)
    if len(voiced_indices) == 0:
        return 0.0, 0.0

    # Trim leading/trailing silence or pure-noise margins within the span
    first_v = int(voiced_indices[0])
    last_v = int(voiced_indices[-1])
    trimmed = active[first_v : last_v + 1]
    voiced_frac = float(np.mean(trimmed))
    voiced_ms = float(np.sum(trimmed)) * (1000.0 * hop_len / sample_rate)
    return round(voiced_ms, 1), round(voiced_frac, 3)


def extract_acoustic_ghunnah_spans(
    frame_ids: Sequence[int] | None,
    id_to_token: dict[int, str],
    duration_sec: float | None,
    wave: Any = None,
    sample_rate: int = 16000,
) -> list[dict[str, Any]]:
    """Extract frame-aligned noise-robust acoustic durations for every ghunnah run."""
    if not frame_ids or not duration_sec or duration_sec <= 0:
        return []

    _, emitted = decode_phonemes_with_spans(
        frame_ids, id_to_token, duration_sec=float(duration_sec), blank_id=0
    )
    if not emitted:
        return []

    noise_floor: float | None = None
    speech_rms: float | None = None
    if wave is not None:
        arr = np.asarray(wave, dtype=np.float32).reshape(-1)
        all_rms, _ = _frame_rms(arr, sample_rate=sample_rate)
        if len(all_rms) >= 5:
            noise_floor = float(np.percentile(all_rms, 10))
            speech_rms = float(np.percentile(all_rms, 90))

    raw_runs: list[dict[str, Any]] = []
    non_g_durs: list[float] = []
    i = 0
    n = len(emitted)
    while i < n:
        ch = emitted[i].char
        j = i + 1
        while j < n and emitted[j].char == ch:
            j += 1
        cnt = j - i
        t0 = emitted[i].start_sec
        t1 = emitted[j].start_sec if j < n else emitted[j - 1].end_sec

        if (ch in {"ن", "م", "ں", "۾"} and cnt >= 2) or (ch in {"ي", "و"} and cnt >= 3):
            voiced_ms, voiced_frac = _compute_voiced_span_ms(
                wave,
                t0,
                t1,
                sample_rate=sample_rate,
                noise_floor=noise_floor,
                speech_rms=speech_rms,
            )
            raw_runs.append(
                {
                    "symbol": ch,
                    "ctc_count": cnt,
                    "start_sec": round(t0, 3),
                    "end_sec": round(t1, 3),
                    "duration_ms": round(max(0.0, (t1 - t0) * 1000.0), 1),
                    "voiced_duration_ms": voiced_ms,
                    "voiced_frac": voiced_frac,
                }
            )
        else:
            dt = (t1 - t0) / max(1, cnt)
            if 0.02 <= dt <= 0.35:
                non_g_durs.append(dt)
        i = j

    med_tok_ms = round(float(np.median(non_g_durs)) * 1000.0, 1) if non_g_durs else 85.0
    for r in raw_runs:
        r["med_tok_ms"] = med_tok_ms
    return raw_runs


def analyze_ghunnah_durations(
    pred_phonemes: str,
    exp_phonemes: str,
    acoustic_spans: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compare each expected ghunnah run in ``exp_phonemes`` against ``pred_phonemes``.

    Combines:
      1. Trained 24-layer LoRA CTC symbol count (catches subtle +2 / +250 ms extensions)
      2. Optional CTC frame-span acoustic duration safeguard (catches extreme real-world
         holds like 1.5s–5.0s where CTC collapses the steady nasal middle into blanks)
    """
    dmp_obj = dmp.diff_main if hasattr(dmp, "diff_main") else dmp.diff_match_patch().diff_main
    diffs = dmp_obj(exp_phonemes, pred_phonemes)
    exp_chunks = chunck_phonemes(exp_phonemes)
    pred_chunks = chunck_phonemes(pred_phonemes)
    if not exp_chunks:
        return []
    groups = segment_groups(ref_groups=exp_chunks, groups=pred_chunks, diffs=diffs)

    # Precompute phoneme start/end character offsets for each expected chunk
    exp_offsets: list[tuple[int, int]] = []
    pos = 0
    for ch_grp in exp_chunks:
        exp_offsets.append((pos, pos + len(ch_grp)))
        pos += len(ch_grp)

    spans_by_symbol: dict[str, list[dict[str, Any]]] = {}
    if acoustic_spans:
        for sp in acoustic_spans:
            spans_by_symbol.setdefault(sp["symbol"], []).append(sp)

    findings: list[dict[str, Any]] = []
    used_neighbor_out: set[int] = set()
    idx = 0
    for gi, g in enumerate(groups):
        if not g.ref:
            continue
        sym = g.ref[0]
        if sym not in _GHUNNAH_CHARS:
            continue
        exp_cnt = _leading_symbol_count(g.ref, sym)
        if exp_cnt < 3:
            continue

        # Count matching ghunnah symbol in the aligned predicted group
        matched_out = g.out
        matched_out_idx = g.out_idx
        pred_cnt = 0
        if matched_out:
            if matched_out[0] == sym:
                pred_cnt = _leading_symbol_count(matched_out, sym)
            else:
                # Fallback: longest run of `sym` inside matched_out
                runs = [len(m.group(0)) for m in re.finditer(re.escape(sym) + "+", matched_out)]
                pred_cnt = max(runs) if runs else 0

        # If noise changed the trailing vowel (e.g. ننننِ vs ننننَ), diff_match_patch emits
        # a block of delete-only groups followed by insert-only groups. Scan across the
        # contiguous unmatched diff block to recover the matching predicted ghunnah chunk.
        if pred_cnt == 0:
            for step in (1, -1):
                nb_i = gi + step
                while 0 <= nb_i < len(groups):
                    nb = groups[nb_i]
                    if nb.ref and nb.out:
                        break  # Reached an already-aligned anchor group
                    if (
                        not nb.ref
                        and nb.out
                        and nb_i not in used_neighbor_out
                        and nb.out[0] == sym
                    ):
                        nb_cnt = _leading_symbol_count(nb.out, sym)
                        if nb_cnt >= 2:
                            matched_out = nb.out
                            matched_out_idx = nb.out_idx
                            pred_cnt = nb_cnt
                            used_neighbor_out.add(nb_i)
                            break
                    nb_i += step
                if pred_cnt > 0:
                    break

        span = None
        if pred_cnt >= 2 and spans_by_symbol.get(sym):
            span = spans_by_symbol[sym].pop(0)

        duration_ms = span["duration_ms"] if span else None
        voiced_ms = span["voiced_duration_ms"] if span else None
        voiced_frac = span["voiced_frac"] if span else None
        med_tok_ms = span["med_tok_ms"] if span else None
        start_sec = span["start_sec"] if span else None
        end_sec = span["end_sec"] if span else None

        # Adaptive acoustic threshold: never flags normal Murattal/Mujawwad (up to ~1.2s),
        # reliably flags real-world long holds (1.25s+ continuous voiced ghunnah).
        acoustic_extended = False
        estimated_harakat: float | None = None
        if voiced_ms is not None and voiced_frac is not None:
            rate_ms = med_tok_ms if (med_tok_ms and med_tok_ms > 0) else 85.0
            overlong_threshold_ms = max(1250.0, min(1800.0, 11.5 * rate_ms))
            ref_normal_ms = max(450.0, min(800.0, 6.5 * rate_ms))
            estimated_harakat = round(2.0 * voiced_ms / ref_normal_ms, 1)
            if voiced_ms >= overlong_threshold_ms and voiced_frac >= 0.70:
                acoustic_extended = True

        ctc_extended = pred_cnt >= exp_cnt + 1
        delta = pred_cnt - exp_cnt
        detection_source = "ctc"

        if ctc_extended and acoustic_extended:
            status = "extended"
            detection_source = "ctc+acoustic"
            # If CTC partially detected the extension (e.g. +2) on a very long real hold
            # (e.g. 3–5s), keep the larger proportional delta from the voiced duration span.
            if estimated_harakat is not None:
                acoustic_delta = max(2, min(14, round(estimated_harakat - 2.0)))
                delta = max(delta, acoustic_delta)
        elif ctc_extended:
            status = "extended"
            detection_source = "ctc"
        elif acoustic_extended:
            status = "extended"
            detection_source = "acoustic"
            # Compute exact proportional extra count (+1 symbol per extra harakah above 2)
            if estimated_harakat is not None:
                delta = max(2, min(14, round(estimated_harakat - 2.0)))
            else:
                delta = 2
        elif pred_cnt == exp_cnt:
            status = "normal"
        else:
            status = "short"

        exp_ph_span = (
            exp_offsets[g.ref_idx]
            if (g.ref_idx is not None and 0 <= g.ref_idx < len(exp_offsets))
            else None
        )

        idx += 1
        findings.append(
            {
                "index": idx,
                "symbol": sym,
                "consonant": _SYMBOL_TO_CONSONANT[sym],
                "label": _SYMBOL_ARABIC_NAME[sym],
                "expected_count": exp_cnt,
                "predicted_count": pred_cnt,
                "delta": delta,
                "status": status,
                "detection_source": detection_source,
                "ref_group": g.ref,
                "pred_group": matched_out or "—",
                "pred_chunk_idx": matched_out_idx,
                "exp_ph_span": exp_ph_span,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_ms": duration_ms,
                "voiced_duration_ms": voiced_ms,
                "voiced_frac": voiced_frac,
                "estimated_harakat": estimated_harakat,
            }
        )
    return findings


def apply_acoustic_ghunnah_to_phonemes(
    pred_phonemes: str,
    sifat: list | None,
    findings: list[dict[str, Any]],
) -> tuple[str, list | None]:
    """Reflect acoustically-detected overlong ghunnahs directly in predicted phonemes & sifat.

    When a reciter holds a ghunnah far longer than the CTC training range (e.g. 2–4s),
    CTC collapses the steady middle into blanks and emits only 4 symbols. Expanding the
    exact aligned chunk by ``delta`` extra ghunnah symbols makes the extra ghunnah show
    up clearly in green in ``مقارنة الحروف`` and in ``مقارنة صفات الحروف``.
    """
    to_expand: dict[int, tuple[str, int]] = {}
    for f in findings:
        if f.get("status") != "extended" or f.get("detection_source") not in (
            "acoustic",
            "ctc+acoustic",
        ):
            continue
        c_idx = f.get("pred_chunk_idx")
        ctc_delta = max(
            0, int(f.get("predicted_count", 0)) - int(f.get("expected_count", 0))
        )
        extra = int(f.get("delta", 0)) - ctc_delta
        if c_idx is not None and extra > 0:
            to_expand[int(c_idx)] = (f["symbol"], extra)

    if not to_expand:
        return pred_phonemes, sifat

    pred_chunks = chunck_phonemes(pred_phonemes)
    new_chunks: list[str] = []
    for idx, ch_grp in enumerate(pred_chunks):
        if idx in to_expand:
            sym, extra = to_expand[idx]
            if ch_grp.startswith(sym):
                ch_grp = (sym * extra) + ch_grp
            else:
                ch_grp = ch_grp + (sym * extra)
        new_chunks.append(ch_grp)

    new_phonemes = "".join(new_chunks)

    # Sync sifat phonemes_group labels on shallow copies so sifat table stays aligned
    new_sifat = sifat
    if sifat:
        new_sifat = []
        for idx, s in enumerate(sifat):
            if idx in to_expand:
                sym, extra = to_expand[idx]
                pg = s.phonemes_group
                new_pg = ((sym * extra) + pg) if pg.startswith(sym) else (pg + (sym * extra))
                new_sifat.append(_dc_replace(s, phonemes_group=new_pg))
            else:
                new_sifat.append(s)

    # Also update findings so predicted_count & pred_group match the expanded phonemes
    for f in findings:
        c_idx = f.get("pred_chunk_idx")
        if c_idx is not None and int(c_idx) in to_expand:
            sym, extra = to_expand[int(c_idx)]
            f["predicted_count"] = int(f["predicted_count"]) + extra
            pg = f["pred_group"]
            f["pred_group"] = ((sym * extra) + pg) if pg.startswith(sym) else (pg + (sym * extra))

    return new_phonemes, new_sifat


def render_simple_ghunnah_message_html(
    findings: list[dict[str, Any]],
    uthmani_text: str = "",
    mappings: Any = None,
) -> str:
    """Render a short, simple, Ghunnah-only verdict and correction message."""
    if not findings:
        return (
            '<div style="background:#111827;border:1px solid #374151;border-radius:10px;'
            'padding:12px 14px;margin-bottom:14px;direction:rtl;color:#cbd5e1;font-size:15px;">'
            'ℹ️ لا توجد غنة في هذا المقطع — No ghunnah in this ayah.'
            '</div>'
        )

    issues = [f for f in findings if f["status"] != "normal"]
    if not issues:
        return (
            '<div style="background:rgba(34,197,94,0.16);border:1.5px solid #22c55e;border-radius:10px;'
            'padding:12px 16px;margin-bottom:14px;direction:rtl;color:#dcfce7;font-size:16px;font-weight:700;">'
            '✅ الغنة صحيحة وطبيعية — Ghunnah is normal.'
            '</div>'
        )

    has_extended = any(f["status"] == "extended" for f in issues)
    border = "#ef4444" if has_extended else "#f59e0b"
    bg = "rgba(239,68,68,0.15)" if has_extended else "rgba(245,158,11,0.15)"

    lines: list[str] = []
    for f in issues:
        word = ""
        mapped = _lookup_uthmani_word_from_ph_span(
            uthmani_text, mappings, f.get("exp_ph_span")
        )
        if mapped:
            word = mapped[0]
        word_ar = f" في «{_html_escape(word)}»" if word else ""
        word_en = f" in «{_html_escape(word)}»" if word else ""
        dur_ms = f.get("voiced_duration_ms") or f.get("duration_ms")
        dur_tag = f" ({dur_ms / 1000.0:.2f}s)" if dur_ms is not None else ""
        target = _html_escape(f["ref_group"])
        said = _html_escape(f["pred_group"])

        if f["status"] == "extended":
            lines.append(
                f'<div style="margin:6px 0;line-height:1.7;">'
                f'<b>❌ الغنة طويلة زيادة{word_ar}{dur_tag}:</b> '
                f'نطقت <b>{said}</b> — '
                f'<span style="color:#86efac;"><b>التصحيح:</b> قصّرها إلى حركتين فقط (<b>{target}</b>).</span>'
                f'<div style="direction:ltr;text-align:left;font-size:13.5px;color:#fecaca;opacity:.92;">'
                f'Overlong ghunnah{word_en}{dur_tag} — shorten to 2 harakat ({target}).'
                f'</div></div>'
            )
        else:
            lines.append(
                f'<div style="margin:6px 0;line-height:1.7;">'
                f'<b>⚠️ الغنة قصيرة{word_ar}{dur_tag}:</b> '
                f'نطقت <b>{said}</b> — '
                f'<span style="color:#86efac;"><b>التصحيح:</b> أطِلها إلى حركتين (<b>{target}</b>).</span>'
                f'<div style="direction:ltr;text-align:left;font-size:13.5px;color:#fde68a;opacity:.92;">'
                f'Short ghunnah{word_en}{dur_tag} — hold for 2 harakat ({target}).'
                f'</div></div>'
            )

    return (
        f'<div style="background:{bg};border:1.5px solid {border};border-radius:10px;'
        f'padding:12px 16px;margin-bottom:14px;direction:rtl;color:#f8fafc;font-size:15.5px;">'
        + "".join(lines)
        + "</div>"
    )


def render_ghunnah_detection_html(
    findings: list[dict[str, Any]],
    model_label: str,
    show_extended_banner: bool = True,
) -> str:
    """Render an Arabic+English HTML summary box for ghunnah duration detection."""
    if not findings:
        return (
            f'<div style="background:#111827;border:1px solid #374151;border-radius:8px;'
            f'padding:12px 14px;margin-bottom:16px;color:#d1d5db;direction:rtl;">'
            f'<b>كشف الغنن ({model_label}):</b> لا توجد غنة مطلوبة في المقطع المحدد.'
            f'</div>'
        )

    ext_items = [f for f in findings if f["status"] == "extended"]
    short_items = [f for f in findings if f["status"] == "short"]

    if show_extended_banner:
        if ext_items:
            banner_bg = "rgba(239, 68, 68, 0.18)"
            banner_border = "#ef4444"
            banner_title = (
                f"⚠️ تم رصد تطويل غنة ({len(ext_items)} من {len(findings)}) — "
                f"Overlong / Extended Ghunnah Detected!"
            )
        elif short_items:
            banner_bg = "rgba(245, 158, 11, 0.16)"
            banner_border = "#f59e0b"
            banner_title = (
                f"⚠️ تم رصد تقصير في الغنة ({len(short_items)} من {len(findings)}) — "
                f"Shortened Ghunnah Detected"
            )
        else:
            banner_bg = "rgba(34, 197, 94, 0.16)"
            banner_border = "#22c55e"
            banner_title = (
                f"✅ جميع الغنن طبيعية ({len(findings)}/{len(findings)}) — "
                f"All Ghunnah Durations Normal"
            )
    else:
        banner_bg = "rgba(59, 130, 246, 0.14)"
        banner_border = "#3b82f6"
        banner_title = (
            f"ℹ️ مخرجات النموذج الأساسي ({len(findings)} غنة — النموذج الأساسي غير مدرَّب على كشف التطويل)"
        )

    rows_html = []
    for f in findings:
        dur_ms = f.get("voiced_duration_ms") or f.get("duration_ms")
        est_h = f.get("estimated_harakat")
        if dur_ms is not None:
            dur_str = f"{dur_ms / 1000.0:.2f}s"
            if est_h is not None and f["status"] == "extended":
                dur_str += f" (~{est_h} حركات)"
        else:
            dur_str = "—"

        if f["status"] == "extended":
            if f.get("detection_source") == "acoustic" and dur_ms is not None:
                badge_txt = f"⚠️ غنة مطوّلة جداً / Very Long ({dur_ms / 1000.0:.2f}s)"
            else:
                badge_txt = f'⚠️ غنة مطوّلة / Extended (+{f["delta"]})'
            badge = (
                f'<span style="background:rgba(239,68,68,.25);color:#fca5a5;'
                f'border:1px solid #ef4444;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'{badge_txt}</span>'
            )
        elif f["status"] == "normal":
            badge = (
                f'<span style="background:rgba(34,197,94,.22);color:#86efac;'
                f'border:1px solid #22c55e;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'✅ طبيعية / Normal</span>'
            )
        else:
            badge = (
                f'<span style="background:rgba(245,158,11,.22);color:#fcd34d;'
                f'border:1px solid #f59e0b;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'⚠️ قصيرة / Short ({f["delta"]})</span>'
            )
        delta_str = f'+{f["delta"]}' if f["delta"] >= 0 else str(f["delta"])
        rows_html.append(
            f"<tr>"
            f'<td style="border:1px solid #374151;padding:7px 10px;">#{f["index"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{f["label"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;font-size:18px;">{f["ref_group"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;font-size:18px;">{f["pred_group"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{f["expected_count"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;"><b>{f["predicted_count"]}</b> ({delta_str})</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{dur_str}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{badge}</td>'
            f"</tr>"
        )

    return f"""
    <div style="background:{banner_bg};border:1.5px solid {banner_border};border-radius:10px;padding:14px 16px;margin-bottom:18px;direction:rtl;color:#f8fafc;">
      <div style="font-size:17px;font-weight:700;margin-bottom:10px;">{banner_title} — <span style="opacity:.85;font-size:14px;">{model_label}</span></div>
      <table style="width:100%;border-collapse:collapse;background:#0b1220;color:#f8fafc;font-size:14px;">
        <thead>
          <tr style="background:#1e293b;">
            <th style="border:1px solid #374151;padding:7px 10px;">#</th>
            <th style="border:1px solid #374151;padding:7px 10px;">نوع الغنة</th>
            <th style="border:1px solid #374151;padding:7px 10px;">المتوقع (Ref)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">المنطوق (Pred)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">العدد الطبيعي</th>
            <th style="border:1px solid #374151;padding:7px 10px;">العدد المرصود</th>
            <th style="border:1px solid #374151;padding:7px 10px;">المدة / Duration</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الحالة / Status</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    """


def render_side_by_side_ghunnah_html(
    base_findings: list[dict[str, Any]],
    lora_findings: list[dict[str, Any]],
) -> str:
    """Render a side-by-side Base vs. Trained LoRA ghunnah duration comparison table."""
    if not lora_findings and not base_findings:
        return ""
    rows_html = []
    n = max(len(base_findings), len(lora_findings))
    ext_lora = sum(1 for f in lora_findings if f["status"] == "extended")
    ext_base = sum(1 for f in base_findings if f["status"] == "extended")

    for i in range(n):
        bf = base_findings[i] if i < len(base_findings) else None
        lf = lora_findings[i] if i < len(lora_findings) else None
        ref = lf or bf
        assert ref is not None
        b_cnt = bf["predicted_count"] if bf else 0
        l_cnt = lf["predicted_count"] if lf else 0
        exp_cnt = ref["expected_count"]
        l_status = lf["status"] if lf else "short"

        if l_status == "extended":
            l_dur = lf.get("voiced_duration_ms") if lf else None
            if lf and lf.get("detection_source") == "acoustic" and l_dur is not None:
                badge_txt = f"⚠️ غنة مطوّلة جداً / Very Long ({l_dur / 1000.0:.2f}s)"
            else:
                badge_txt = f"⚠️ غنة مطوّلة / Extended (+{lf['delta'] if lf else l_cnt - exp_cnt})"
            badge = (
                f'<span style="background:rgba(239,68,68,.25);color:#fca5a5;'
                f'border:1px solid #ef4444;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'{badge_txt}</span>'
            )
        elif l_status == "normal":
            badge = (
                f'<span style="background:rgba(34,197,94,.22);color:#86efac;'
                f'border:1px solid #22c55e;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'✅ طبيعية / Normal</span>'
            )
        else:
            badge = (
                f'<span style="background:rgba(245,158,11,.22);color:#fcd34d;'
                f'border:1px solid #f59e0b;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'⚠️ قصيرة / Short ({l_cnt - exp_cnt})</span>'
            )
        rows_html.append(
            f"<tr>"
            f'<td style="border:1px solid #374151;padding:7px 10px;">#{i + 1}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{ref["label"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{exp_cnt}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{b_cnt}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;"><b>{l_cnt}</b></td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{l_cnt - b_cnt:+d}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{badge}</td>'
            f"</tr>"
        )

    border_col = "#ef4444" if ext_lora > 0 else "#22c55e"
    bg_col = "rgba(239,68,68,.16)" if ext_lora > 0 else "rgba(34,197,94,.14)"
    return f"""
    <div style="background:{bg_col};border:1.5px solid {border_col};border-radius:10px;padding:14px 16px;margin-bottom:18px;direction:rtl;color:#f8fafc;">
      <div style="font-size:17px;font-weight:700;margin-bottom:10px;">
        مقارنة كشف تطويل الغنة: النموذج الأساسي (رصد {ext_base}) مقابل النموذج المدرب 24-Layer LoRA (رصد {ext_lora})
      </div>
      <table style="width:100%;border-collapse:collapse;background:#0b1220;color:#f8fafc;font-size:14px;">
        <thead>
          <tr style="background:#1e293b;">
            <th style="border:1px solid #374151;padding:7px 10px;">#</th>
            <th style="border:1px solid #374151;padding:7px 10px;">نوع الغنة</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الطبيعي (Target)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الأساسي (Base)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">المدرب (Trained LoRA)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الفرق (LoRA - Base)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">حكم النموذج المدرب</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    """


def explain_for_gradio(
    phonemes: str,
    exp_phonemes: str,
    sifat: list,
    exp_sifat: list,
    lang: Literal["arabic", "english"] = "english",
) -> str:
    # Create diff-match-patch object
    dmp_obj = dmp.diff_match_patch()

    # Calculate differences using Google's diff-match-patch (same as terminal)
    diffs = dmp_obj.diff_main(exp_phonemes, phonemes)

    # Create HTML for phoneme differences
    phoneme_html = explain_phonemes_html(dmp_obj, diffs)

    # Create HTML for sifat table using your existing function
    sifat_table = expalin_sifat(sifat, exp_sifat, diffs)
    sifat_html = explain_sifat_html(sifat_table, lang)

    # Combine both sections
    html_output = f"""
    <div style="font-family: monospace; width: 100%;">
        <h3>مقارنة الحروف</h3>
        {phoneme_html}
        <h3>مقارنة صفات الحروف</h3>
        {sifat_html}
       <div class="color-legend">
    </div>
    """

    return html_output


def explain_phonemes_html(dmp_obj, diffs):
    html_output = '<div style="background-color: #000; padding: 10px; border-radius: 5px; margin-bottom: 20px; font-size: 30px;">'

    # Process each difference (same logic as terminal version)
    for op, data in diffs:
        if op == dmp_obj.DIFF_EQUAL:
            html_output += f'<span style="color: #ffffff;">{data}</span>'
        elif op == dmp_obj.DIFF_INSERT:
            html_output += f'<span style="color: #00ff00;">{data}</span>'
        elif op == dmp_obj.DIFF_DELETE:
            html_output += f'<span style="color: #ff0000; text-decoration: line-through;">{data}</span>'

    html_output += "</div>"
    return html_output


def explain_sifat_html(table, lang):
    if not table:
        return "<p>No sifat data available</p>"

    # Create HTML table with full width
    html_output = """
    <table style="width: 100%; border-collapse: collapse; background-color: #000; color: #fff; margin-bottom: 20px;">
        <thead>
            <tr>
    """

    # Get base columns (non-exp keys without 'tag')
    base_keys = [k for k in table[0].keys() if not k.startswith("exp_") and k != "tag"]

    # Add columns
    for key in base_keys:
        html_output += f'<th style="border: 1px solid #444; padding: 8px; text-align: left;">{key.replace("_", " ").title()}</th>'

    html_output += """
            </tr>
        </thead>
        <tbody>
    """

    # Add rows
    for row in table:
        tag = row["tag"]
        html_output += "<tr>"

        for key in base_keys:
            exp_key = f"exp_{key}"
            value = str(row[key])

            # Apply Arabic translation if needed
            if key != "phonemes" and lang == "arabic":
                value = SIFAT_ATTR_TO_ARABIC_WITHOUT_BRACKETS.get(value, value)

            # Apply styling based on tag and comparison
            if tag == "exact" and row.get(exp_key) != row[key]:
                html_output += f'<td style="border: 1px solid #444; padding: 8px; color: #ff0000;">{value}</td>'
            elif tag == "insert":
                html_output += f'<td style="border: 1px solid #444; padding: 8px; color: #ffff00;">{value}</td>'
            else:
                html_output += (
                    f'<td style="border: 1px solid #444; padding: 8px;">{value}</td>'
                )

        html_output += "</tr>"

    html_output += """
        </tbody>
    </table>
    """

    return html_output


def _extract_word_at_span(text: str, start: int, end: int) -> tuple[str, tuple[int, int]]:
    """Expand a character span ``(start, end)`` in Uthmani text to full enclosing word(s)."""
    if not text:
        return "", (0, 0)
    n = len(text)
    s = max(0, min(int(start), n))
    e = max(s, min(int(end), n))
    ws = s
    while ws > 0 and not text[ws - 1].isspace():
        ws -= 1
    we = e
    while we < n and not text[we].isspace():
        we += 1
    if ws == we and s < n:
        we = min(n, s + 1)
    return text[ws:we].strip(), (ws, we)


def _collapse_ghunnah_runs(ph: str) -> str:
    """Collapse repeated ghunnah symbols to compare whether only ghunnah length changed."""
    if not ph:
        return ""
    out: list[str] = []
    for ch in ph:
        if ch in _GHUNNAH_CHARS and out and out[-1] == ch:
            continue
        out.append(ch)
    return "".join(out)


def _is_pure_ghunnah_length_diff(expected_ph: str, predicted_ph: str) -> str | None:
    """Return the ghunnah symbol if ``expected_ph`` and ``predicted_ph`` differ only in ghunnah run length."""
    if not expected_ph or not predicted_ph:
        return None
    if _collapse_ghunnah_runs(expected_ph) != _collapse_ghunnah_runs(predicted_ph):
        return None
    for sym in _GHUNNAH_CHARS:
        exp_runs = [len(m.group(0)) for m in re.finditer(re.escape(sym) + "+", expected_ph)]
        pred_runs = [len(m.group(0)) for m in re.finditer(re.escape(sym) + "+", predicted_ph)]
        if exp_runs != pred_runs and (max(exp_runs or [0]) >= 3 or max(pred_runs or [0]) >= 3):
            return sym
    return None


def _highlight_uthmani_spans(uthmani_text: str, spans: list[tuple[int, int, str]]) -> str:
    """Highlight error character spans inside Uthmani text safely as HTML."""
    if not uthmani_text:
        return ""
    if not spans:
        return _html_escape(uthmani_text)

    n = len(uthmani_text)
    normalized: list[tuple[int, int, str]] = []
    for s, e, tip in spans:
        cs = max(0, min(int(s), n))
        ce = max(cs, min(int(e), n))
        if cs < ce:
            normalized.append((cs, ce, tip))
    if not normalized:
        return _html_escape(uthmani_text)

    normalized.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int, str]] = []
    for cs, ce, tip in normalized:
        if merged and cs <= merged[-1][1]:
            prev_s, prev_e, prev_tip = merged[-1]
            combined_tip = prev_tip if tip in prev_tip else f"{prev_tip} | {tip}"
            merged[-1] = (prev_s, max(prev_e, ce), combined_tip)
        else:
            merged.append((cs, ce, tip))

    parts: list[str] = []
    cursor = 0
    for cs, ce, tip in merged:
        if cursor < cs:
            parts.append(_html_escape(uthmani_text[cursor:cs]))
        parts.append(
            f'<mark title="{_html_escape(tip)}" '
            f'style="background:rgba(239,68,68,0.34);color:#fff;'
            f'border-bottom:2.5px solid #ef4444;border-radius:4px;padding:0 3px;">'
            f'{_html_escape(uthmani_text[cs:ce])}</mark>'
        )
        cursor = ce
    if cursor < n:
        parts.append(_html_escape(uthmani_text[cursor:]))
    return "".join(parts)


def _format_rule_names(rules: list[Any] | None) -> tuple[str, str]:
    if not rules:
        return "", ""
    ar_names: list[str] = []
    en_names: list[str] = []
    for r in rules:
        name = getattr(r, "name", None)
        if name is not None:
            ar = getattr(name, "ar", "")
            en = getattr(name, "en", "")
            if ar and ar not in ar_names:
                ar_names.append(ar)
            if en and en not in en_names:
                en_names.append(en)
    return "، ".join(ar_names), ", ".join(en_names)


def _lookup_uthmani_word_from_ph_span(
    uthmani_text: str,
    mappings: Any,
    ph_span: tuple[int, int] | None,
) -> tuple[str, tuple[int, int]] | None:
    """Resolve a phoneme span ``(ph_start, ph_end)`` back to its enclosing Uthmani word."""
    if not uthmani_text or not mappings or not ph_span:
        return None
    ph_s, ph_e = ph_span
    matched_u: list[int] = []
    for u_idx, mp in enumerate(mappings):
        pos = getattr(mp, "pos", None)
        if not pos or len(pos) != 2:
            continue
        ms, me = pos
        if ms < ph_e and me > ph_s:
            matched_u.append(u_idx)
    if not matched_u:
        return None
    return _extract_word_at_span(uthmani_text, min(matched_u), max(matched_u) + 1)


def build_recitation_corrections(
    uthmani_text: str,
    pred_phonemes: str,
    exp_phonemes: str,
    mappings: Any = None,
    sifat: list | None = None,
    exp_sifat: list | None = None,
    ghunnah_findings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze recitation mistakes and generate actionable Arabic + English corrections.

    Combines:
      1. Ghunnah duration analysis (overlong / shortened ghunnah from the trained LoRA model
         plus frame-level acoustic duration safeguard)
      2. Phoneme, Harakah & Tajweed errors from ``quran_transcript.explain_error``
      3. Sifat (articulation attribute) mismatches
    """
    if ghunnah_findings is None:
        ghunnah_findings = analyze_ghunnah_durations(pred_phonemes, exp_phonemes)

    raw_reciter_errors: list[Any] = []
    if uthmani_text and mappings is not None:
        try:
            raw_reciter_errors = explain_error(
                uthmani_text=uthmani_text,
                ref_ph_text=exp_phonemes,
                predicted_ph_text=pred_phonemes,
                mappings=mappings,
            )
        except Exception:
            raw_reciter_errors = []

    corrections: list[dict[str, Any]] = []
    highlight_spans: list[tuple[int, int, str]] = []

    # Match pure ghunnah errors from explain_error to ghunnah_findings so we attach Uthmani words
    ghunnah_word_hints: dict[str, list[tuple[str, tuple[int, int]]]] = {}
    non_ghunnah_errors: list[Any] = []
    for err in raw_reciter_errors:
        exp_ph = getattr(err, "expected_ph", "") or ""
        pred_ph = getattr(err, "preditected_ph", "") or ""
        g_sym = _is_pure_ghunnah_length_diff(exp_ph, pred_ph)
        if g_sym is not None:
            pos = getattr(err, "uthmani_pos", None)
            if pos and len(pos) == 2:
                word, w_span = _extract_word_at_span(uthmani_text, pos[0], pos[1])
                ghunnah_word_hints.setdefault(g_sym, []).append((word, w_span))
            continue
        non_ghunnah_errors.append(err)

    # 1) Ghunnah duration corrections (primary focus of the fine-tuned 24-layer LoRA model)
    for f in ghunnah_findings:
        if f["status"] == "normal":
            continue
        sym = f["symbol"]
        word = ""
        hints = ghunnah_word_hints.get(sym, [])
        if hints:
            word, w_span = hints.pop(0)
            highlight_spans.append((w_span[0], w_span[1], f["label"]))
        else:
            mapped = _lookup_uthmani_word_from_ph_span(
                uthmani_text, mappings, f.get("exp_ph_span")
            )
            if mapped:
                word, w_span = mapped
                highlight_spans.append((w_span[0], w_span[1], f["label"]))

        word_ar = f" في كلمة «{word}»" if word else ""
        word_en = f" in word «{word}»" if word else ""
        en_label = _SYMBOL_ENGLISH_NAME.get(sym, sym)
        exp_cnt = f["expected_count"]
        pred_cnt = f["predicted_count"]
        target_str = f["ref_group"]
        pred_str = f["pred_group"]
        voiced_ms = f.get("voiced_duration_ms") or f.get("duration_ms")
        est_h = f.get("estimated_harakat")

        if f["status"] == "extended":
            if f.get("detection_source") == "acoustic" and voiced_ms is not None:
                dur_sec_str = f"{voiced_ms / 1000.0:.2f}"
                harakat_ar = f" (نحو {est_h} حركات)" if est_h else ""
                harakat_en = f" (~{est_h} harakat)" if est_h else ""
                pred_badge = f"{dur_sec_str}s{harakat_en}"
                exp_badge = f"{target_str} (2 حركات / ~0.5s)"
                wrong_ar = (
                    f"قمت بتطويل الغنة كثيراً{word_ar} ({f['label']}): "
                    f"استمرت لمدة {dur_sec_str} ثانية{harakat_ar} بدلاً من حركتين فقط (~0.5 ثانية)."
                )
                fix_ar = (
                    f"قصّر زمن الغنة{word_ar} إلى حركتين فقط (~0.4–0.6 ثانية) ولا تُمطّها زيادة عن مقدارها."
                )
                wrong_en = (
                    f"You stretched the ghunnah way too long{word_en} ({en_label}): "
                    f"held continuously for {dur_sec_str}s{harakat_en} instead of 2 harakat (~0.5s)."
                )
                fix_en = (
                    f"Shorten the nasalization{word_en} to a standard 2 harakat (~0.4–0.6s) "
                    f"without over-holding it."
                )
            else:
                dur_note_ar = f" (مدة {voiced_ms / 1000.0:.2f} ثانية)" if voiced_ms is not None else ""
                dur_note_en = f" ({voiced_ms / 1000.0:.2f}s)" if voiced_ms is not None else ""
                pred_badge = f"{pred_str} ({pred_cnt}){dur_note_en}"
                exp_badge = f"{target_str} ({exp_cnt})"
                wrong_ar = (
                    f"قمت بتطويل الغنة أكثر من اللازم{word_ar} ({f['label']}): "
                    f"نطقتها بطول {pred_cnt} رموز{dur_note_ar} بدلاً من الطبيعي {exp_cnt}."
                )
                fix_ar = (
                    f"قصّر زمن الغنة لتكون حركتين فقط (الطول الصحيح {exp_cnt} رموز: {target_str}) "
                    f"ولا تُمطّ الصوت زيادة عن مقداره."
                )
                wrong_en = (
                    f"You stretched the ghunnah too long{word_en} ({en_label}): "
                    f"detected length {pred_cnt}{dur_note_en} instead of normal {exp_cnt}."
                )
                fix_en = (
                    f"Shorten the nasalization to a standard 2 harakat (target length {exp_cnt}: {target_str}) "
                    f"without over-holding it."
                )

            corrections.append(
                {
                    "category": "ghunnah",
                    "category_ar": "تطويل الغنة",
                    "category_en": "Overlong Ghunnah",
                    "severity": "error",
                    "word": word or f["label"],
                    "predicted": pred_badge,
                    "expected": exp_badge,
                    "what_wrong_ar": wrong_ar,
                    "how_to_fix_ar": fix_ar,
                    "what_wrong_en": wrong_en,
                    "how_to_fix_en": fix_en,
                }
            )
        else:
            corrections.append(
                {
                    "category": "ghunnah",
                    "category_ar": "تقصير الغنة",
                    "category_en": "Shortened Ghunnah",
                    "severity": "error",
                    "word": word or f["label"],
                    "predicted": f"{pred_str} ({pred_cnt})",
                    "expected": f"{target_str} ({exp_cnt})",
                    "what_wrong_ar": (
                        f"قصّرت زمن الغنة{word_ar} ({f['label']}): "
                        f"نطقتها بطول {pred_cnt} رموز بدلاً من الطبيعي {exp_cnt}."
                    ),
                    "how_to_fix_ar": (
                        f"أعطِ الغنة حقها الكامل من الخيشوم بمقدار حركتين "
                        f"(الطول الصحيح {exp_cnt} رموز: {target_str})."
                    ),
                    "what_wrong_en": (
                        f"You shortened or missed the ghunnah{word_en} ({en_label}): "
                        f"detected length {pred_cnt} instead of normal {exp_cnt}."
                    ),
                    "how_to_fix_en": (
                        f"Hold the nasal sound for a full 2 harakat (target length {exp_cnt}: {target_str})."
                    ),
                }
            )

    # 2) Tajweed, Letter & Harakah errors from quran_transcript.explain_error
    for err in non_ghunnah_errors:
        pos = getattr(err, "uthmani_pos", (0, 0))
        word, w_span = _extract_word_at_span(uthmani_text, pos[0], pos[1])
        err_type = getattr(err, "error_type", "normal")
        speech_type = getattr(err, "speech_error_type", "replace")
        exp_ph = getattr(err, "expected_ph", "") or ""
        pred_ph = getattr(err, "preditected_ph", "") or ""
        exp_len = getattr(err, "expected_len", None)
        pred_len = getattr(err, "predicted_len", None)

        rules = (
            getattr(err, "ref_tajweed_rules", None)
            or getattr(err, "missing_tajweed_rules", None)
            or getattr(err, "replaced_tajweed_rules", None)
            or getattr(err, "inserted_tajweed_rules", None)
        )
        rule_ar, rule_en = _format_rule_names(rules)
        word_ar = f"في كلمة «{word}»" if word else "في هذا الموضع"
        word_en = f"in word «{word}»" if word else "at this position"

        if err_type == "tajweed":
            cat_ar, cat_en = "خطأ تجويد", "Tajweed Rule"
            rule_suffix_ar = f" ({rule_ar})" if rule_ar else ""
            rule_suffix_en = f" ({rule_en})" if rule_en else ""
            if exp_len is not None and pred_len is not None and exp_len != pred_len:
                if pred_len < exp_len:
                    wrong_ar = f"نقص في مقدار الحكم{rule_suffix_ar} {word_ar}: نطقته بمقدار {pred_len} بدلاً من {exp_len}."
                    fix_ar = f"أطل المد/الحكم{rule_suffix_ar} {word_ar} إلى {exp_len} حركات (الصحيح: {exp_ph})."
                    wrong_en = f"Too short{rule_suffix_en} {word_en}: recited {pred_len} instead of {exp_len}."
                    fix_en = f"Hold{rule_suffix_en} {word_en} for {exp_len} counts (expected: {exp_ph})."
                else:
                    wrong_ar = f"زيادة في مقدار الحكم{rule_suffix_ar} {word_ar}: نطقته بمقدار {pred_len} بدلاً من {exp_len}."
                    fix_ar = f"قصّر المد/الحكم{rule_suffix_ar} {word_ar} إلى {exp_len} حركات فقط (الصحيح: {exp_ph})."
                    wrong_en = f"Too long{rule_suffix_en} {word_en}: recited {pred_len} instead of {exp_len}."
                    fix_en = f"Shorten{rule_suffix_en} {word_en} to {exp_len} counts (expected: {exp_ph})."
            else:
                wrong_ar = f"مخالفة حكم التجويد{rule_suffix_ar} {word_ar}: نطقت «{pred_ph or '—'}» بدلاً من «{exp_ph or '—'}»."
                fix_ar = f"طبّق حكم{rule_suffix_ar} {word_ar} وانطق «{exp_ph}» بشكل صحيح."
                wrong_en = f"Tajweed rule mismatch{rule_suffix_en} {word_en}: recited «{pred_ph or '—'}» instead of «{exp_ph or '—'}»."
                fix_en = f"Apply{rule_suffix_en} {word_en} and pronounce «{exp_ph}»."
            tip = rule_ar or "خطأ تجويد"
        elif err_type == "tashkeel":
            cat_ar, cat_en = "خطأ تشكيل / حركة", "Vowel / Tashkeel"
            if speech_type == "delete":
                wrong_ar = f"حذف حركة أو حرف {word_ar}: سقط «{exp_ph}» من النطق."
                fix_ar = f"أظهر الحركة/الحرف «{exp_ph}» بوضوح {word_ar}."
                wrong_en = f"Missing vowel/mark {word_en}: omitted «{exp_ph}»."
                fix_en = f"Pronounce «{exp_ph}» clearly {word_en}."
            elif speech_type == "insert":
                wrong_ar = f"إضافة زائدة في النطق {word_ar}: زدت «{pred_ph}»."
                fix_ar = f"احذف الزيادة وانطق {word_ar} كما هو صحيح: «{exp_ph or word}»."
                wrong_en = f"Extra vowel/sound {word_en}: added «{pred_ph}»."
                fix_en = f"Remove the extra sound and recite {word_en} as «{exp_ph or word}»."
            else:
                wrong_ar = f"تغيير في التشكيل {word_ar}: نطقت «{pred_ph}» بدلاً من «{exp_ph}»."
                fix_ar = f"صحّح الحركة {word_ar} لتنطق «{exp_ph}» بدلاً من «{pred_ph}»."
                wrong_en = f"Wrong vowel/harakah {word_en}: recited «{pred_ph}» instead of «{exp_ph}»."
                fix_en = f"Correct the harakah {word_en} to «{exp_ph}»."
            tip = "خطأ حركة/تشكيل"
        else:
            cat_ar, cat_en = "خطأ حرف / كلمة", "Letter / Word"
            if speech_type == "delete":
                wrong_ar = f"نقص حرف {word_ar}: لم تنطق «{exp_ph}»."
                fix_ar = f"أعد القراءة وأثبت «{exp_ph}» بوضوح {word_ar}."
                wrong_en = f"Omitted sound {word_en}: missed «{exp_ph}»."
                fix_en = f"Include «{exp_ph}» clearly when reciting {word_en}."
            elif speech_type == "insert":
                wrong_ar = f"زيادة حرف {word_ar}: أضفت «{pred_ph}» غير موجود في الآية."
                fix_ar = f"تجنّب زيادة «{pred_ph}» والتزم بنطق «{exp_ph or word}»."
                wrong_en = f"Extra sound {word_en}: inserted «{pred_ph}»."
                fix_en = f"Do not add «{pred_ph}»; recite «{exp_ph or word}» cleanly."
            else:
                wrong_ar = f"إبدال حرف {word_ar}: نطقت «{pred_ph}» بدلاً من «{exp_ph}»."
                fix_ar = f"انطق الحرف الصحيح «{exp_ph}» بدلاً من «{pred_ph}» {word_ar}."
                wrong_en = f"Substituted letter {word_en}: recited «{pred_ph}» instead of «{exp_ph}»."
                fix_en = f"Pronounce «{exp_ph}» instead of «{pred_ph}» {word_en}."
            tip = "خطأ نطق"

        if pos and len(pos) == 2 and pos[0] < pos[1]:
            highlight_spans.append((w_span[0], w_span[1], tip))

        corrections.append(
            {
                "category": "tajweed" if err_type == "tajweed" else "phoneme",
                "category_ar": cat_ar,
                "category_en": cat_en,
                "severity": "error",
                "word": word or exp_ph or "—",
                "predicted": pred_ph or "(محذوف / omitted)",
                "expected": exp_ph or "(لا يوجد / none)",
                "what_wrong_ar": wrong_ar,
                "how_to_fix_ar": fix_ar,
                "what_wrong_en": wrong_en,
                "how_to_fix_en": fix_en,
            }
        )

    # 3) Sifat (Articulation Attribute) mismatches on matched letters
    if sifat and exp_sifat:
        dmp_obj = dmp.diff_match_patch()
        diffs = dmp_obj.diff_main(exp_phonemes, pred_phonemes)
        try:
            sifat_table = expalin_sifat(sifat, exp_sifat, diffs)
        except Exception:
            sifat_table = []

        for row in sifat_table:
            if row.get("tag") != "exact":
                continue
            ph_char = row.get("phonemes", "")
            for level, (lvl_ar, lvl_en) in _SIFAT_LEVEL_NAMES.items():
                pred_val = row.get(level)
                exp_val = row.get(f"exp_{level}")
                if not exp_val or pred_val in (None, "None", exp_val):
                    continue
                pred_ar = SIFAT_ATTR_TO_ARABIC_WITHOUT_BRACKETS.get(str(pred_val), str(pred_val))
                exp_ar = SIFAT_ATTR_TO_ARABIC_WITHOUT_BRACKETS.get(str(exp_val), str(exp_val))
                corrections.append(
                    {
                        "category": "sifat",
                        "category_ar": f"صفة حرف ({lvl_ar})",
                        "category_en": f"Attribute ({lvl_en})",
                        "severity": "warning",
                        "word": ph_char,
                        "predicted": f"{pred_ar} ({pred_val})",
                        "expected": f"{exp_ar} ({exp_val})",
                        "what_wrong_ar": (
                            f"في الحرف «{ph_char}»: نطقته بصفة «{pred_ar}» بدلاً من «{exp_ar}» ({lvl_ar})."
                        ),
                        "how_to_fix_ar": (
                            f"عدّل مخرج وصفة الحرف «{ph_char}» ليُقرأ بصفة «{exp_ar}» بدلاً من «{pred_ar}»."
                        ),
                        "what_wrong_en": (
                            f"On letter «{ph_char}»: pronounced as «{pred_val}» instead of «{exp_val}» ({lvl_en})."
                        ),
                        "how_to_fix_en": (
                            f"Adjust articulation of «{ph_char}» to be «{exp_val}» instead of «{pred_val}»."
                        ),
                    }
                )

    highlighted_uthmani = _highlight_uthmani_spans(uthmani_text, highlight_spans)
    return {
        "is_correct": len(corrections) == 0,
        "error_count": len(corrections),
        "uthmani_text": uthmani_text,
        "highlighted_uthmani_html": highlighted_uthmani,
        "expected_phonemes": exp_phonemes,
        "predicted_phonemes": pred_phonemes,
        "corrections": corrections,
    }


def render_correction_feedback_html(
    report: dict[str, Any],
    model_label: str = "",
) -> str:
    """Render a prominent Arabic + English verdict & step-by-step correction panel."""
    label_html = (
        f' <span style="opacity:.82;font-size:13px;font-weight:500;">— {_html_escape(model_label)}</span>'
        if model_label
        else ""
    )

    if report["is_correct"]:
        uth_safe = _html_escape(report.get("uthmani_text", ""))
        return f"""
        <div style="background:rgba(34,197,94,0.16);border:2px solid #22c55e;border-radius:12px;
                    padding:16px 18px;margin-bottom:18px;direction:rtl;color:#f8fafc;">
          <div style="font-size:20px;font-weight:800;color:#86efac;margin-bottom:6px;">
            ✅ التلاوة صحيحة — Recitation is Correct!{label_html}
          </div>
          <div style="font-size:14px;color:#dcfce7;margin-bottom:10px;">
            أحسنت! لم يتم رصد أي أخطاء في الحروف أو التجويد أو مدة الغنة أو صفات الحروف.<br/>
            <span style="direction:ltr;display:inline-block;opacity:.9;">
              Great job! No mistakes detected in letters, Tajweed, ghunnah duration, or letter attributes.
            </span>
          </div>
          <div style="background:#0b1220;border:1px solid #166534;border-radius:8px;padding:12px 14px;
                      font-size:22px;line-height:1.9;text-align:right;">
            {uth_safe}
          </div>
        </div>
        """

    n_err = report["error_count"]
    cards_html: list[str] = []
    for idx, c in enumerate(report["corrections"], start=1):
        is_warn = c["severity"] == "warning"
        accent = "#f59e0b" if is_warn else "#ef4444"
        badge_bg = "rgba(245,158,11,0.22)" if is_warn else "rgba(239,68,68,0.22)"
        badge_fg = "#fde68a" if is_warn else "#fecaca"
        cards_html.append(
            f"""
            <div style="background:#0b1220;border:1px solid #334155;border-right:4px solid {accent};
                        border-radius:10px;padding:12px 14px;margin-bottom:10px;">
              <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
                <div>
                  <span style="background:{badge_bg};color:{badge_fg};border:1px solid {accent};
                               padding:2px 10px;border-radius:999px;font-size:12px;font-weight:700;">
                    #{idx} • {_html_escape(c['category_ar'])} / {_html_escape(c['category_en'])}
                  </span>
                  <span style="margin-right:8px;font-size:17px;font-weight:700;color:#f8fafc;">
                    «{_html_escape(c['word'])}»
                  </span>
                </div>
                <div style="font-size:13px;">
                  <span style="background:rgba(239,68,68,0.2);color:#fca5a5;padding:2px 8px;border-radius:6px;margin-left:6px;">
                    المنطوق / Said: <b>{_html_escape(c['predicted'])}</b>
                  </span>
                  <span style="background:rgba(34,197,94,0.2);color:#86efac;padding:2px 8px;border-radius:6px;">
                    الصحيح / Right: <b>{_html_escape(c['expected'])}</b>
                  </span>
                </div>
              </div>
              <div style="margin-bottom:6px;color:#fecaca;font-size:14.5px;">
                <b>❌ الخطأ:</b> {_html_escape(c['what_wrong_ar'])}
                <div style="direction:ltr;text-align:left;color:#fca5a5;font-size:13px;opacity:.92;margin-top:2px;">
                  <b>Wrong:</b> {_html_escape(c['what_wrong_en'])}
                </div>
              </div>
              <div style="color:#bbf7d0;font-size:14.5px;background:rgba(34,197,94,0.10);
                          border:1px solid rgba(34,197,94,0.32);border-radius:8px;padding:8px 10px;">
                <b>✅ كيف تصحّحها:</b> {_html_escape(c['how_to_fix_ar'])}
                <div style="direction:ltr;text-align:left;color:#86efac;font-size:13px;margin-top:2px;">
                  <b>How to make it right:</b> {_html_escape(c['how_to_fix_en'])}
                </div>
              </div>
            </div>
            """
        )

    highlighted_uth = report.get("highlighted_uthmani_html") or _html_escape(
        report.get("uthmani_text", "")
    )
    return f"""
    <div style="background:rgba(239,68,68,0.14);border:2px solid #ef4444;border-radius:12px;
                padding:16px 18px;margin-bottom:18px;direction:rtl;color:#f8fafc;">
      <div style="font-size:20px;font-weight:800;color:#fca5a5;margin-bottom:6px;">
        ❌ تم رصد {n_err} خطأ في التلاوة — {n_err} Mistake(s) Found!{label_html}
      </div>
      <div style="font-size:13.5px;color:#fee2e2;margin-bottom:10px;">
        راجع المواضع المظللة بالأحمر واتبع خطوات التصحيح بالأسفل لقراءتها بشكل صحيح.
        <span style="direction:ltr;display:inline-block;opacity:.9;">
          (Review the red highlights and follow each fix below to make it right.)
        </span>
      </div>
      <div style="background:#0b1220;border:1px solid #7f1d1d;border-radius:8px;padding:12px 14px;
                  font-size:22px;line-height:1.95;text-align:right;margin-bottom:14px;">
        {highlighted_uth}
      </div>
      {"".join(cards_html)}
    </div>
    """


# ==============================================================================
# Madd (المد) Duration Analysis & Unified Ghunnah + Madd UI Rendering
# ==============================================================================
_PURE_MADD_CHARS = {"ا", "ۥ", "ۦ"}
_LEEN_MADD_CHARS = {"ي", "و"}
_ALL_MADD_CHARS = _PURE_MADD_CHARS | _LEEN_MADD_CHARS
_MADD_RULE_AR_FALLBACK = {
    "NormalMaddRule": ("المد الطبيعي", "Natural Madd"),
    "MonfaselMaddRule": ("المد الجائز المنفصل", "Madd Munfasil"),
    "MottaselMaddRule": ("المد الواجب المتصل", "Madd Muttasil"),
    "MottaselMaddPauseRule": ("المد المتصل وقفاً", "Madd Muttasil (Waqf)"),
    "LazemMaddRule": ("المد اللازم", "Madd Lazim"),
    "AaredMaddRule": ("المد العارض للسكون", "Madd Aared"),
    "LeenMaddRule": ("مد اللين", "Madd Leen"),
}


def extract_acoustic_madd_spans(
    frame_ids: Sequence[int] | None,
    id_to_token: dict[int, str],
    duration_sec: float | None,
    wave: Any = None,
    sample_rate: int = 16000,
) -> list[dict[str, Any]]:
    """Extract frame-aligned noise-robust voiced durations for every emitted Madd run."""
    if not frame_ids or not duration_sec or duration_sec <= 0:
        return []

    _, emitted = decode_phonemes_with_spans(
        frame_ids, id_to_token, duration_sec=float(duration_sec), blank_id=0
    )
    if not emitted:
        return []

    noise_floor: float | None = None
    speech_rms: float | None = None
    if wave is not None:
        arr = np.asarray(wave, dtype=np.float32).reshape(-1)
        all_rms, _ = _frame_rms(arr, sample_rate=sample_rate)
        if len(all_rms) >= 5:
            noise_floor = float(np.percentile(all_rms, 10))
            speech_rms = float(np.percentile(all_rms, 90))

    raw_runs: list[dict[str, Any]] = []
    non_m_durs: list[float] = []
    i = 0
    n = len(emitted)
    while i < n:
        ch = emitted[i].char
        j = i + 1
        while j < n and emitted[j].char == ch:
            j += 1
        cnt = j - i
        t0 = emitted[i].start_sec
        t1 = emitted[j].start_sec if j < n else emitted[j - 1].end_sec

        is_pure_madd = ch in _PURE_MADD_CHARS and cnt >= 1
        is_leen_madd = (
            ch in _LEEN_MADD_CHARS
            and i > 0
            and emitted[i - 1].char == "َ"
            and j < n
            and emitted[j].char not in {"َ", "ُ", "ِ"}
            and (j + 1 >= n)
        )
        if is_pure_madd or is_leen_madd:
            voiced_ms, voiced_frac = _compute_voiced_span_ms(
                wave,
                t0,
                t1,
                sample_rate=sample_rate,
                noise_floor=noise_floor,
                speech_rms=speech_rms,
            )
            raw_runs.append(
                {
                    "symbol": ch,
                    "ctc_count": cnt,
                    "start_sec": round(t0, 3),
                    "end_sec": round(t1, 3),
                    "duration_ms": round(max(0.0, (t1 - t0) * 1000.0), 1),
                    "voiced_duration_ms": voiced_ms,
                    "voiced_frac": voiced_frac,
                }
            )
        else:
            dt = (t1 - t0) / max(1, cnt)
            if 0.02 <= dt <= 0.35:
                non_m_durs.append(dt)
        i = j

    med_tok_ms = round(float(np.median(non_m_durs)) * 1000.0, 1) if non_m_durs else 85.0
    for r in raw_runs:
        r["med_tok_ms"] = med_tok_ms
    return raw_runs


def _resolve_madd_type_labels(
    sym: str,
    exp_cnt: int,
    exp_ph_span: tuple[int, int] | None,
    exp_phonemes: str,
    uthmani_text: str,
    mappings: Any,
) -> tuple[str, str, str]:
    """Return ``(madd_type_key, label_ar, label_en)`` using mappings + Uthmani cues."""
    from .madd_dataset.madd_detector import (
        MADD_TYPE_ARABIC_NAME,
        MADD_TYPE_ENGLISH_NAME,
        _classify_madd_type,
    )

    # First check quran_transcript's exact TajweedRule from mappings if available
    rule_cls_name = ""
    if mappings is not None and exp_ph_span is not None:
        ps, pe = exp_ph_span
        for m in mappings:
            if m is None or m.pos is None:
                continue
            ms, me = m.pos
            if ms < pe and me > ps and getattr(m, "tajweed_rules", None):
                for tr in m.tajweed_rules:
                    cname = type(tr).__name__
                    if cname in _MADD_RULE_AR_FALLBACK:
                        rule_cls_name = cname
                        break
            if rule_cls_name:
                break

    # Refine fine-grained subtype (e.g. Badal, Iwad, Silah Sughra/Kubra, Lazim Harfi/Kalimi)
    if exp_ph_span is not None:
        ps, pe = exp_ph_span
        m_type = _classify_madd_type(
            symbol=sym,
            run_len=exp_cnt,
            spaced_phonemes=exp_phonemes,
            start=ps,
            end=pe,
            uthmani_text=uthmani_text,
            word_idx=0,
            total_words=max(1, len(uthmani_text.split())),
        )
    else:
        m_type = "madd_leen" if sym in _LEEN_MADD_CHARS else "madd_tabii"

    # Respect explicit quran_transcript rule when it's more specific on boundary cases
    if rule_cls_name == "MonfaselMaddRule" and m_type not in ("madd_munfasil", "madd_silah_kubra"):
        m_type = "madd_munfasil"
    elif rule_cls_name == "MottaselMaddPauseRule":
        m_type = "madd_muttasil_waqf"
    elif rule_cls_name == "MottaselMaddRule":
        m_type = "madd_muttasil"
    elif rule_cls_name == "AaredMaddRule":
        m_type = "madd_aared"
    elif rule_cls_name == "LeenMaddRule":
        m_type = "madd_leen"
    elif rule_cls_name == "LazemMaddRule" and m_type not in ("madd_lazim_kalimi", "madd_lazim_harfi"):
        m_type = "madd_lazim_kalimi"

    return (
        m_type,
        MADD_TYPE_ARABIC_NAME.get(m_type, "المد"),
        MADD_TYPE_ENGLISH_NAME.get(m_type, "Madd"),
    )


def analyze_madd_durations(
    pred_phonemes: str,
    exp_phonemes: str,
    uthmani_text: str = "",
    mappings: Any = None,
    acoustic_spans: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compare every expected Madd run in ``exp_phonemes`` against ``pred_phonemes``.

    Combines:
      1. Trained Joint 24-layer LoRA CTC vowel symbol count (-4..+10 harakat)
      2. Optional frame-aligned voiced duration safeguard scaled to the Madd's expected
         harakah count (2, 4, 5, or 6) so extreme real-mic vowel holds (1.5s–5s) expand
         accurately without falsely flagging normal 6-harakah Lazim Madd.
    """
    dmp_obj = dmp.diff_main if hasattr(dmp, "diff_main") else dmp.diff_match_patch().diff_main
    diffs = dmp_obj(exp_phonemes, pred_phonemes)
    exp_chunks = chunck_phonemes(exp_phonemes)
    pred_chunks = chunck_phonemes(pred_phonemes)
    if not exp_chunks:
        return []
    groups = segment_groups(ref_groups=exp_chunks, groups=pred_chunks, diffs=diffs)

    exp_offsets: list[tuple[int, int]] = []
    pos = 0
    for ch_grp in exp_chunks:
        exp_offsets.append((pos, pos + len(ch_grp)))
        pos += len(ch_grp)

    spans_by_symbol: dict[str, list[dict[str, Any]]] = {}
    if acoustic_spans:
        for sp in acoustic_spans:
            spans_by_symbol.setdefault(sp["symbol"], []).append(sp)

    findings: list[dict[str, Any]] = []
    used_neighbor_out: set[int] = set()
    idx = 0
    for gi, g in enumerate(groups):
        if not g.ref:
            continue
        sym = g.ref[0]
        if sym not in _ALL_MADD_CHARS:
            continue
        # Must be a pure vowel/glide chunk (automatically excludes Idgham Naqis like `يييَ`!)
        if set(g.ref) != {sym}:
            continue
        exp_cnt = len(g.ref)
        if sym in _PURE_MADD_CHARS and exp_cnt < 2:
            continue
        if sym in _LEEN_MADD_CHARS:
            # Verify Leen: preceded by fatha and at pause (followed by final consonant chunk)
            if g.ref_idx is None or g.ref_idx <= 0:
                continue
            prev_ch = exp_chunks[g.ref_idx - 1]
            if not prev_ch.endswith("َ"):
                continue
            if g.ref_idx + 1 >= len(exp_chunks) or g.ref_idx + 2 < len(exp_chunks):
                continue

        matched_out = g.out
        matched_out_idx = g.out_idx
        pred_cnt = 0
        if matched_out:
            if set(matched_out) == {sym}:
                pred_cnt = len(matched_out)
            else:
                runs = [len(m.group(0)) for m in re.finditer(re.escape(sym) + "+", matched_out)]
                pred_cnt = max(runs) if runs else 0

        if pred_cnt == 0:
            for step in (1, -1):
                nb_i = gi + step
                while 0 <= nb_i < len(groups):
                    nb = groups[nb_i]
                    if nb.ref and nb.out:
                        break
                    if (
                        not nb.ref
                        and nb.out
                        and nb_i not in used_neighbor_out
                        and nb.out[0] == sym
                        and set(nb.out) == {sym}
                    ):
                        matched_out = nb.out
                        matched_out_idx = nb.out_idx
                        pred_cnt = len(nb.out)
                        used_neighbor_out.add(nb_i)
                        break
                    nb_i += step
                if pred_cnt > 0:
                    break

        span = None
        if pred_cnt >= 1 and spans_by_symbol.get(sym):
            span = spans_by_symbol[sym].pop(0)

        duration_ms = span["duration_ms"] if span else None
        voiced_ms = span["voiced_duration_ms"] if span else None
        voiced_frac = span["voiced_frac"] if span else None
        med_tok_ms = span["med_tok_ms"] if span else None
        start_sec = span["start_sec"] if span else None
        end_sec = span["end_sec"] if span else None

        # Expected harakat (Leen emits len-1 symbols, so 3 `ي` = 4 harakat)
        exp_harakat = (exp_cnt + 1) if sym in _LEEN_MADD_CHARS else exp_cnt

        # Adaptive acoustic threshold scaled to expected harakat (2 vs 4 vs 6)
        # Generous enough never to false-trigger on slow Murattal/Mujawwad reciters,
        # while reliably catching extreme real-mic vowel holds (1.3s+ on Tabii, 2.2s+ on Muttasil, 3.0s+ on Lazim).
        acoustic_extended = False
        estimated_harakat: float | None = None
        if voiced_ms is not None and voiced_frac is not None:
            rate_ms = med_tok_ms if (med_tok_ms and med_tok_ms > 0) else 85.0
            per_harakah_ms = max(200.0, min(320.0, 3.0 * rate_ms))
            ref_normal_ms = exp_harakat * per_harakah_ms
            overlong_threshold_ms = max(1250.0, ref_normal_ms * 2.0, ref_normal_ms + 750.0)
            estimated_harakat = round(voiced_ms / per_harakah_ms, 1)
            if voiced_ms >= overlong_threshold_ms and voiced_frac >= 0.70:
                acoustic_extended = True

        ctc_extended = pred_cnt >= exp_cnt + 1
        delta = pred_cnt - exp_cnt
        detection_source = "ctc"

        if ctc_extended and acoustic_extended:
            status = "extended"
            detection_source = "ctc+acoustic"
            if estimated_harakat is not None:
                acoustic_delta = max(2, min(14, round(estimated_harakat - exp_harakat)))
                delta = max(delta, acoustic_delta)
        elif ctc_extended:
            status = "extended"
            detection_source = "ctc"
        elif acoustic_extended:
            status = "extended"
            detection_source = "acoustic"
            if estimated_harakat is not None:
                delta = max(2, min(14, round(estimated_harakat - exp_harakat)))
            else:
                delta = 2
        elif pred_cnt == exp_cnt:
            status = "normal"
        else:
            status = "short"

        exp_ph_span = (
            exp_offsets[g.ref_idx]
            if (g.ref_idx is not None and 0 <= g.ref_idx < len(exp_offsets))
            else None
        )
        madd_type, label_ar, label_en = _resolve_madd_type_labels(
            sym, exp_cnt, exp_ph_span, exp_phonemes, uthmani_text, mappings
        )

        idx += 1
        findings.append(
            {
                "index": idx,
                "symbol": sym,
                "madd_type": madd_type,
                "label": label_ar,
                "label_en": label_en,
                "expected_count": exp_cnt,
                "expected_harakat": exp_harakat,
                "predicted_count": pred_cnt,
                "delta": delta,
                "status": status,
                "detection_source": detection_source,
                "ref_group": g.ref,
                "pred_group": matched_out or "—",
                "pred_chunk_idx": matched_out_idx,
                "exp_ph_span": exp_ph_span,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_ms": duration_ms,
                "voiced_duration_ms": voiced_ms,
                "voiced_frac": voiced_frac,
                "estimated_harakat": estimated_harakat,
            }
        )
    return findings


def apply_acoustic_madd_to_phonemes(
    pred_phonemes: str,
    sifat: list | None,
    madd_findings: list[dict[str, Any]],
) -> tuple[str, list | None]:
    """Expand acoustically-detected overlong Madd runs directly in predicted phonemes & sifat."""
    to_expand: dict[int, tuple[str, int]] = {}
    for f in madd_findings:
        if f.get("status") != "extended" or f.get("detection_source") not in (
            "acoustic",
            "ctc+acoustic",
        ):
            continue
        c_idx = f.get("pred_chunk_idx")
        ctc_delta = max(
            0, int(f.get("predicted_count", 0)) - int(f.get("expected_count", 0))
        )
        extra = int(f.get("delta", 0)) - ctc_delta
        if c_idx is not None and extra > 0:
            to_expand[int(c_idx)] = (f["symbol"], extra)

    if not to_expand:
        return pred_phonemes, sifat

    pred_chunks = chunck_phonemes(pred_phonemes)
    new_chunks: list[str] = []
    for idx, ch_grp in enumerate(pred_chunks):
        if idx in to_expand:
            sym, extra = to_expand[idx]
            ch_grp = ch_grp + (sym * extra)
        new_chunks.append(ch_grp)

    new_phonemes = "".join(new_chunks)
    new_sifat = sifat
    if sifat:
        new_sifat = []
        for idx, s in enumerate(sifat):
            if idx in to_expand:
                sym, extra = to_expand[idx]
                new_sifat.append(_dc_replace(s, phonemes_group=s.phonemes_group + (sym * extra)))
            else:
                new_sifat.append(s)

    for f in madd_findings:
        c_idx = f.get("pred_chunk_idx")
        if c_idx is not None and int(c_idx) in to_expand:
            sym, extra = to_expand[int(c_idx)]
            f["predicted_count"] = int(f["predicted_count"]) + extra
            f["pred_group"] = f["pred_group"] + (sym * extra)

    return new_phonemes, new_sifat


def render_simple_ghunnah_and_madd_message_html(
    ghunnah_findings: list[dict[str, Any]],
    madd_findings: list[dict[str, Any]],
    uthmani_text: str = "",
    mappings: Any = None,
) -> str:
    """Render a clean, concise Arabic + English verdict box covering both Ghunnah and Madd."""
    if not ghunnah_findings and not madd_findings:
        return (
            '<div style="background:#111827;border:1px solid #374151;border-radius:10px;'
            'padding:12px 14px;margin-bottom:14px;direction:rtl;color:#cbd5e1;font-size:15px;">'
            'ℹ️ لا توجد غنة أو مد في هذا المقطع — No ghunnah or madd in this ayah.'
            '</div>'
        )

    g_issues = [f for f in ghunnah_findings if f["status"] != "normal"]
    m_issues = [f for f in madd_findings if f["status"] != "normal"]
    if not g_issues and not m_issues:
        return (
            '<div style="background:rgba(34,197,94,0.16);border:1.5px solid #22c55e;border-radius:10px;'
            'padding:12px 16px;margin-bottom:14px;direction:rtl;color:#dcfce7;font-size:16px;font-weight:700;">'
            '✅ الغنة والمد صحيحان وطبيعيان — Ghunnah &amp; Madd durations are normal.'
            '</div>'
        )

    has_extended = any(f["status"] == "extended" for f in g_issues + m_issues)
    border = "#ef4444" if has_extended else "#f59e0b"
    bg = "rgba(239,68,68,0.15)" if has_extended else "rgba(245,158,11,0.15)"

    lines: list[str] = []
    for f in g_issues:
        mapped = _lookup_uthmani_word_from_ph_span(uthmani_text, mappings, f.get("exp_ph_span"))
        word = mapped[0] if mapped else ""
        word_ar = f" في «{_html_escape(word)}»" if word else ""
        word_en = f" in «{_html_escape(word)}»" if word else ""
        dur_ms = f.get("voiced_duration_ms") or f.get("duration_ms")
        dur_tag = f" ({dur_ms / 1000.0:.2f}s)" if dur_ms is not None else ""
        target = _html_escape(f["ref_group"])
        said = _html_escape(f["pred_group"])
        if f["status"] == "extended":
            lines.append(
                f'<div style="margin:6px 0;line-height:1.7;">'
                f'<b>❌ الغنة طويلة زيادة{word_ar}{dur_tag}:</b> '
                f'نطقت <b>{said}</b> — '
                f'<span style="color:#86efac;"><b>التصحيح:</b> قصّرها إلى حركتين فقط (<b>{target}</b>).</span>'
                f'<div style="direction:ltr;text-align:left;font-size:13.5px;color:#fecaca;opacity:.92;">'
                f'Overlong ghunnah{word_en}{dur_tag} — shorten to 2 harakat ({target}).'
                f'</div></div>'
            )
        else:
            lines.append(
                f'<div style="margin:6px 0;line-height:1.7;">'
                f'<b>⚠️ الغنة قصيرة{word_ar}{dur_tag}:</b> '
                f'نطقت <b>{said}</b> — '
                f'<span style="color:#86efac;"><b>التصحيح:</b> أطِلها إلى حركتين (<b>{target}</b>).</span>'
                f'<div style="direction:ltr;text-align:left;font-size:13.5px;color:#fde68a;opacity:.92;">'
                f'Short ghunnah{word_en}{dur_tag} — hold for 2 harakat ({target}).'
                f'</div></div>'
            )

    for f in m_issues:
        mapped = _lookup_uthmani_word_from_ph_span(uthmani_text, mappings, f.get("exp_ph_span"))
        word = mapped[0] if mapped else ""
        word_ar = f" في «{_html_escape(word)}»" if word else ""
        word_en = f" in «{_html_escape(word)}»" if word else ""
        dur_ms = f.get("voiced_duration_ms") or f.get("duration_ms")
        dur_tag = f" ({dur_ms / 1000.0:.2f}s)" if dur_ms is not None else ""
        target = _html_escape(f["ref_group"])
        said = _html_escape(f["pred_group"])
        m_ar = _html_escape(f.get("label", "المد"))
        m_en = _html_escape(f.get("label_en", "Madd"))
        exp_h = int(f.get("expected_harakat", f["expected_count"]))
        h_ar = "حركتين" if exp_h == 2 else f"{exp_h} حركات"
        if f["status"] == "extended":
            lines.append(
                f'<div style="margin:6px 0;line-height:1.7;">'
                f'<b>❌ المد طويل زيادة ({m_ar}){word_ar}{dur_tag}:</b> '
                f'نطقت <b>{said}</b> — '
                f'<span style="color:#86efac;"><b>التصحيح:</b> قصّره إلى {h_ar} فقط (<b>{target}</b>).</span>'
                f'<div style="direction:ltr;text-align:left;font-size:13.5px;color:#fecaca;opacity:.92;">'
                f'Overlong {m_en}{word_en}{dur_tag} — shorten to {exp_h} harakat ({target}).'
                f'</div></div>'
            )
        else:
            lines.append(
                f'<div style="margin:6px 0;line-height:1.7;">'
                f'<b>⚠️ المد قصير ({m_ar}){word_ar}{dur_tag}:</b> '
                f'نطقت <b>{said}</b> — '
                f'<span style="color:#86efac;"><b>التصحيح:</b> أطِله إلى {h_ar} (<b>{target}</b>).</span>'
                f'<div style="direction:ltr;text-align:left;font-size:13.5px;color:#fde68a;opacity:.92;">'
                f'Short {m_en}{word_en}{dur_tag} — hold for {exp_h} harakat ({target}).'
                f'</div></div>'
            )

    return (
        f'<div style="background:{bg};border:1.5px solid {border};border-radius:10px;'
        f'padding:12px 16px;margin-bottom:14px;direction:rtl;color:#f8fafc;font-size:15.5px;">'
        + "".join(lines)
        + "</div>"
    )

