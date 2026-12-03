"""Targeted ghunnah symbol-count evaluation and CER metrics for CTC models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

CONTEXT_LEVELS = (
    "isolated_ghunnah",
    "window_2_words",
    "full_ayah",
    "multi_ayah_original",
)


@dataclass(frozen=True)
class EmittedToken:
    """Single non-blank token emitted by greedy CTC collapse with time span."""

    token_id: int
    char: str
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float

    @property
    def center_sec(self) -> float:
        return 0.5 * (self.start_sec + self.end_sec)


def levenshtein_distance(ref: str, hyp: str) -> int:
    """Exact character-level Levenshtein edit distance (O(min(N, M)) space)."""
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, start=1):
            cost = 0 if rc == hc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(ref: str, hyp: str) -> float:
    """Character Error Rate between reference and hypothesis phoneme strings."""
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / float(len(ref))


def decode_phonemes_with_spans(
    pred_frame_ids: Sequence[int] | np.ndarray,
    id_to_token: dict[int, str],
    duration_sec: float,
    blank_id: int = 0,
) -> tuple[str, list[EmittedToken]]:
    """Standard CTC greedy collapse returning full decoded text and per-token time spans."""
    arr = np.asarray(pred_frame_ids, dtype=np.int64)
    num_frames = len(arr)
    if num_frames == 0:
        return "", []

    frame_dur = duration_sec / float(num_frames)
    emitted: list[EmittedToken] = []

    i = 0
    while i < num_frames:
        tid = int(arr[i])
        j = i + 1
        while j < num_frames and int(arr[j]) == tid:
            j += 1
        if tid != blank_id:
            ch = id_to_token.get(tid, "")
            if ch:
                emitted.append(
                    EmittedToken(
                        token_id=tid,
                        char=ch,
                        start_frame=i,
                        end_frame=j,
                        start_sec=i * frame_dur,
                        end_sec=j * frame_dur,
                    )
                )
        i = j

    pred_text = "".join(t.char for t in emitted)
    return pred_text, emitted


def extract_target_ghunnah_count(
    emitted_tokens: Sequence[EmittedToken],
    ghunnah_symbol: str,
    ghunnah_start_sec: float,
    ghunnah_end_sec: float,
    context_level: str,
    pad_sec: float = 0.080,
) -> int:
    """Count emitted ``ghunnah_symbol`` CTC tokens belonging to the target ghunnah span.

    - For ``isolated_ghunnah``, counts all emitted occurrences of ``ghunnah_symbol``
      in the clip (the clip contains only the ghunnah).
    - For ``window_2_words``, ``full_ayah``, and ``multi_ayah_original``, groups
      contiguous runs of ``ghunnah_symbol`` tokens (terminated only by a different
      emitted phoneme, never by an arbitrary blank-gap threshold) and selects the run
      overlapping ``[ghunnah_start_sec - pad_sec, ghunnah_end_sec + pad_sec]``.
    """
    if not emitted_tokens:
        return 0

    if context_level == "isolated_ghunnah":
        return sum(1 for t in emitted_tokens if t.char == ghunnah_symbol)

    # Group contiguous runs of identical ghunnah_symbol tokens (no intervening phoneme)
    runs: list[list[EmittedToken]] = []
    curr: list[EmittedToken] = []
    for tok in emitted_tokens:
        if tok.char == ghunnah_symbol:
            curr.append(tok)
        else:
            if curr:
                runs.append(curr)
                curr = []
    if curr:
        runs.append(curr)

    if not runs:
        return 0

    win_start = ghunnah_start_sec - pad_sec
    win_end = ghunnah_end_sec + pad_sec
    target_center = 0.5 * (ghunnah_start_sec + ghunnah_end_sec)

    best_run: list[EmittedToken] | None = None
    best_score: tuple[float, float] = (-1.0, -1e9)

    for run in runs:
        r_start = run[0].start_sec
        r_end = run[-1].end_sec
        overlap = max(0.0, min(r_end, win_end) - max(r_start, win_start))
        # Also count tokens whose center falls in the window
        in_win = sum(1 for t in run if win_start <= t.center_sec <= win_end)
        if overlap > 0.0 or in_win > 0:
            r_center = 0.5 * (r_start + r_end)
            score = (overlap + 0.01 * in_win, -abs(r_center - target_center))
            if score > best_score:
                best_score = score
                best_run = run

    if best_run is None:
        return 0
    return len(best_run)


def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "binary_acc": 0.0,
            "exact_count_acc": 0.0,
            "normal_mean_pred": 0.0,
            "normal_mean_target": 0.0,
            "extended_mean_pred": 0.0,
            "extended_mean_target": 0.0,
            "mean_pred_gap": 0.0,
            "normal_specificity": 0.0,
            "extended_recall": 0.0,
            "pair_ranking_acc": 0.0,
            "cer": 0.0,
        }

    norm = [r for r in rows if r["duration_class"] == "normal_spliced"]
    ext = [r for r in rows if r["duration_class"] == "extended_plus2"]

    binary_acc = float(np.mean([r["binary_correct"] for r in rows]))
    exact_acc = float(np.mean([r["exact_count_correct"] for r in rows]))
    norm_pred = float(np.mean([r["pred_symbol_count"] for r in norm])) if norm else 0.0
    norm_targ = float(np.mean([r["target_symbol_count"] for r in norm])) if norm else 0.0
    ext_pred = float(np.mean([r["pred_symbol_count"] for r in ext])) if ext else 0.0
    ext_targ = float(np.mean([r["target_symbol_count"] for r in ext])) if ext else 0.0
    norm_spec = float(np.mean([r["binary_correct"] for r in norm])) if norm else 0.0
    ext_rec = float(np.mean([r["binary_correct"] for r in ext])) if ext else 0.0

    # Pairwise ranking: for matched (normal_spliced, extended_plus2) pairs, pred_ext > pred_norm
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], {})[r["duration_class"]] = r
    pair_wins = [
        1.0
        if p["extended_plus2"]["pred_symbol_count"] > p["normal_spliced"]["pred_symbol_count"]
        else 0.0
        for p in by_pair.values()
        if "normal_spliced" in p and "extended_plus2" in p
    ]
    pair_acc = float(np.mean(pair_wins)) if pair_wins else 0.0

    # Micro CER (total edit distance / total reference characters)
    total_edits = sum(int(r["edit_distance"]) for r in rows)
    total_ref_chars = sum(int(r["ref_char_len"]) for r in rows)
    cer = total_edits / float(max(1, total_ref_chars))

    return {
        "count": len(rows),
        "binary_acc": round(binary_acc, 4),
        "exact_count_acc": round(exact_acc, 4),
        "normal_mean_pred": round(norm_pred, 3),
        "normal_mean_target": round(norm_targ, 3),
        "extended_mean_pred": round(ext_pred, 3),
        "extended_mean_target": round(ext_targ, 3),
        "mean_pred_gap": round(ext_pred - norm_pred, 3),
        "normal_specificity": round(norm_spec, 4),
        "extended_recall": round(ext_rec, 4),
        "pair_ranking_acc": round(pair_acc, 4),
        "cer": round(cer, 4),
    }


def evaluate_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute full targeted ghunnah and CER metrics across contexts and consonants."""
    overall = _summarize_subset(rows)
    by_context = {
        ctx: _summarize_subset([r for r in rows if r["context_level"] == ctx])
        for ctx in CONTEXT_LEVELS
    }
    by_consonant = {
        c: _summarize_subset([r for r in rows if r["ghunnah_consonant"] == c])
        for c in ("ن", "م")
    }
    full_and_multi = _summarize_subset(
        [r for r in rows if r["context_level"] in ("full_ayah", "multi_ayah_original")]
    )

    # Macro-balanced selection score across active context levels
    active_ctxs = [ctx for ctx in CONTEXT_LEVELS if by_context[ctx]["count"] > 0]
    macro_binary_acc = float(
        np.mean([by_context[ctx]["binary_acc"] for ctx in active_ctxs])
    )
    macro_exact_acc = float(
        np.mean([by_context[ctx]["exact_count_acc"] for ctx in active_ctxs])
    )
    macro_pair_acc = float(
        np.mean([by_context[ctx]["pair_ranking_acc"] for ctx in active_ctxs])
    )
    selection_score = 0.60 * macro_binary_acc + 0.40 * macro_exact_acc

    return {
        "overall": overall,
        "by_context": by_context,
        "by_consonant": by_consonant,
        "full_and_multi_ayah": full_and_multi,
        "macro_binary_acc": round(macro_binary_acc, 4),
        "macro_exact_acc": round(macro_exact_acc, 4),
        "macro_pair_ranking_acc": round(macro_pair_acc, 4),
        "selection_score": round(selection_score, 4),
    }


def format_comparison_report(
    base_metrics: dict[str, Any],
    lora_metrics: dict[str, Any],
) -> str:
    """Format a clear Base Model vs. LoRA Fine-Tuned Model evaluation table."""
    lines = [
        "=" * 96,
        "BASE MODEL vs. 24-LAYER LoRA FINE-TUNED MODEL (VALIDATION SET)",
        "=" * 96,
        "",
        "1) Mean Predicted Ghunnah Symbol Count vs. Target Symbol Count (Overall)",
        f"  {'Metric':34s} | {'Base Model':>14s} | {'LoRA Model':>14s} | {'Delta':>10s}",
        "  " + "-" * 82,
    ]

    b_ov, l_ov = base_metrics["overall"], lora_metrics["overall"]
    summary_rows = [
        ("normal_spliced  (target avg)", f"{b_ov['normal_mean_target']:.3f}", f"{l_ov['normal_mean_target']:.3f}", "—"),
        ("normal_spliced  (pred avg)", f"{b_ov['normal_mean_pred']:.3f}", f"{l_ov['normal_mean_pred']:.3f}", f"{l_ov['normal_mean_pred'] - b_ov['normal_mean_pred']:+.3f}"),
        ("extended_plus2  (target avg)", f"{b_ov['extended_mean_target']:.3f}", f"{l_ov['extended_mean_target']:.3f}", "—"),
        ("extended_plus2  (pred avg)", f"{b_ov['extended_mean_pred']:.3f}", f"{l_ov['extended_mean_pred']:.3f}", f"{l_ov['extended_mean_pred'] - b_ov['extended_mean_pred']:+.3f}"),
        ("Pred separation (ext - norm)", f"{b_ov['mean_pred_gap']:+.3f}", f"{l_ov['mean_pred_gap']:+.3f}", f"{l_ov['mean_pred_gap'] - b_ov['mean_pred_gap']:+.3f}"),
        ("Overall Binary Det. Acc (%)", f"{100*b_ov['binary_acc']:.2f}%", f"{100*l_ov['binary_acc']:.2f}%", f"{100*(l_ov['binary_acc']-b_ov['binary_acc']):+.2f}%"),
        ("Overall Exact Count Acc (%)", f"{100*b_ov['exact_count_acc']:.2f}%", f"{100*l_ov['exact_count_acc']:.2f}%", f"{100*(l_ov['exact_count_acc']-b_ov['exact_count_acc']):+.2f}%"),
        ("Overall Pair Ranking Acc (%)", f"{100*b_ov['pair_ranking_acc']:.2f}%", f"{100*l_ov['pair_ranking_acc']:.2f}%", f"{100*(l_ov['pair_ranking_acc']-b_ov['pair_ranking_acc']):+.2f}%"),
        ("Macro-Balanced Score (%)", f"{100*base_metrics['selection_score']:.2f}%", f"{100*lora_metrics['selection_score']:.2f}%", f"{100*(lora_metrics['selection_score']-base_metrics['selection_score']):+.2f}%"),
    ]
    for label, bv, lv, dv in summary_rows:
        lines.append(f"  {label:34s} | {bv:>14s} | {lv:>14s} | {dv:>10s}")

    lines.extend(
        [
            "",
            "2) Breakdown by Context Level",
            f"  {'Context Level':20s} | {'N':>4s} | {'Base Bin%':>9s} | {'LoRA Bin%':>9s} | {'Base Exact%':>11s} | {'LoRA Exact%':>11s} | {'Base Gap':>8s} | {'LoRA Gap':>8s}",
            "  " + "-" * 92,
        ]
    )
    for ctx in CONTEXT_LEVELS:
        bc = base_metrics["by_context"][ctx]
        lc = lora_metrics["by_context"][ctx]
        lines.append(
            f"  {ctx:20s} | {lc['count']:4d} | {100*bc['binary_acc']:8.2f}% | {100*lc['binary_acc']:8.2f}% | "
            f"{100*bc['exact_count_acc']:10.2f}% | {100*lc['exact_count_acc']:10.2f}% | "
            f"{bc['mean_pred_gap']:+8.3f} | {lc['mean_pred_gap']:+8.3f}"
        )

    lines.extend(
        [
            "",
            "3) Breakdown by Ghunnah Consonant (ن vs. م)",
            f"  {'Consonant':20s} | {'N':>4s} | {'Base Bin%':>9s} | {'LoRA Bin%':>9s} | {'Base Exact%':>11s} | {'LoRA Exact%':>11s} | {'Base Gap':>8s} | {'LoRA Gap':>8s}",
            "  " + "-" * 92,
        ]
    )
    for cons in ("ن", "م"):
        bc = base_metrics["by_consonant"][cons]
        lc = lora_metrics["by_consonant"][cons]
        lines.append(
            f"  {cons:20s} | {lc['count']:4d} | {100*bc['binary_acc']:8.2f}% | {100*lc['binary_acc']:8.2f}% | "
            f"{100*bc['exact_count_acc']:10.2f}% | {100*lc['exact_count_acc']:10.2f}% | "
            f"{bc['mean_pred_gap']:+8.3f} | {lc['mean_pred_gap']:+8.3f}"
        )

    b_fm = base_metrics["full_and_multi_ayah"]
    l_fm = lora_metrics["full_and_multi_ayah"]
    b_fa = base_metrics["by_context"]["full_ayah"]
    l_fa = lora_metrics["by_context"]["full_ayah"]
    b_ma = base_metrics["by_context"]["multi_ayah_original"]
    l_ma = lora_metrics["by_context"]["multi_ayah_original"]

    lines.extend(
        [
            "",
            "4) Overall Transcript CER (Catastrophic Forgetting Check)",
            f"  {'Subset':34s} | {'Base CER':>14s} | {'LoRA CER':>14s} | {'Delta':>10s}",
            "  " + "-" * 82,
            f"  {'full_ayah':34s} | {100*b_fa['cer']:13.2f}% | {100*l_fa['cer']:13.2f}% | {100*(l_fa['cer']-b_fa['cer']):+9.2f}%",
            f"  {'multi_ayah_original':34s} | {100*b_ma['cer']:13.2f}% | {100*l_ma['cer']:13.2f}% | {100*(l_ma['cer']-b_ma['cer']):+9.2f}%",
            f"  {'full_ayah + multi_ayah_original':34s} | {100*b_fm['cer']:13.2f}% | {100*l_fm['cer']:13.2f}% | {100*(l_fm['cer']-b_fm['cer']):+9.2f}%",
            "=" * 96,
        ]
    )
    return "\n".join(lines)
