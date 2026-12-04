"""Stage 3 V2 Complete Model Evaluation using the unmodified Muaalem v3.2 pipeline."""

from __future__ import annotations

import html
import json
import logging
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import diff_match_patch as dmp_mod
import librosa
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from quran_transcript import MoshafAttributes, QuranPhoneticScriptOutput, quran_phonetizer

REPO_SRC = Path(r"D:\quran-muaalem\src")
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from quran_muaalem import Muaalem
from quran_muaalem.explain import expalin_sifat, segment_groups

BASE_DIR = Path(r"E:\Muaalem_Tajweed_Dataset")
META_DIR = BASE_DIR / "dataset_metadata"
OUT_META_DIR = BASE_DIR / "metadata"
REPORTS_DIR = BASE_DIR / "reports"
LOG_DIR = BASE_DIR / "logs"

MODEL_REPO_ID = "obadx/muaalem-model-v3_2"
TARGET_SR = 16000
SIFA_FIELDS = [
    "hams_or_jahr",
    "shidda_or_rakhawa",
    "tafkheem_or_taqeeq",
    "itbaq",
    "safeer",
    "qalqla",
    "tikraar",
    "tafashie",
    "istitala",
    "ghonna",
]


class CaptureLogHandler(logging.Handler):
    """Capture warning/info messages emitted by quran_muaalem during inference."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        self.records.append(msg)

    def drain(self) -> list[str]:
        out = list(self.records)
        self.records.clear()
        return out


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def build_crop_reference_output(
    uthmani_text: str,
    moshaf_row: dict,
    crop_phonemes: str,
    meem_char_offset_in_crop: int,
) -> tuple[QuranPhoneticScriptOutput, int]:
    """Slice exact connected-speech QuranPhoneticScriptOutput covering the cropped audio."""
    valid_fields = set(MoshafAttributes.model_fields.keys())
    attrs = MoshafAttributes(
        **{k: v for k, v in moshaf_row.items() if k in valid_fields and v is not None}
    )
    full_out = quran_phonetizer(str(uthmani_text), attrs, remove_spaces=True)

    pos = full_out.phonemes.find(crop_phonemes)
    if pos == -1:
        anchor = crop_phonemes[-18:]
        apos = full_out.phonemes.find(anchor)
        if apos == -1:
            raise ValueError(f"Could not align crop_phonemes '{crop_phonemes}' in '{full_out.phonemes}'")
        pos = max(0, apos - (len(crop_phonemes) - len(anchor)))
        end_pos = apos + len(anchor)
    else:
        end_pos = pos + len(crop_phonemes)

    meem_abs_pos = pos + int(meem_char_offset_in_crop)
    if full_out.phonemes[pos:end_pos] != crop_phonemes:
        tail_anchor = crop_phonemes[int(meem_char_offset_in_crop) :]
        located = full_out.phonemes.find(tail_anchor, max(0, pos - 2))
        if located == -1:
            raise ValueError(f"Could not locate target Meem tail '{tail_anchor}' in '{full_out.phonemes}'")
        meem_abs_pos = located

    cur = 0
    sub_sifat = []
    target_sifa_idx: int | None = None
    for s in full_out.sifat:
        s_end = cur + len(s.phonemes)
        if s_end > pos and cur < end_pos:
            if cur <= meem_abs_pos < s_end:
                target_sifa_idx = len(sub_sifat)
            sub_sifat.append(s)
        cur = s_end

    if target_sifa_idx is None:
        raise ValueError(f"Failed to locate target_sifa_idx for '{crop_phonemes}'")
    ref_obj = QuranPhoneticScriptOutput(
        phonemes="".join(s.phonemes for s in sub_sifat),
        sifat=sub_sifat,
        mappings=[],
    )
    return ref_obj, target_sifa_idx


def serialize_sifa(sifa) -> dict:
    """Losslessly serialize one predicted Sifa dataclass into JSON-ready dict."""
    out = {"phonemes_group": str(sifa.phonemes_group)}
    for k in SIFA_FIELDS:
        unit = getattr(sifa, k)
        out[k] = (
            None
            if unit is None
            else {"text": str(unit.text), "prob": round(float(unit.prob), 5), "idx": int(unit.idx)}
        )
    return out


def align_and_classify_sample(
    expected_label: str,
    ref_obj: QuranPhoneticScriptOutput,
    target_sifa_idx: int,
    out_obj,
) -> dict:
    """Align full Muaalem output against reference phonemes/sifat and classify target Meem."""
    pred_phonemes = str(out_obj.phonemes.text)
    pred_sifat_serialized = [serialize_sifa(s) for s in out_obj.sifat]
    ref_groups = [s.phonemes for s in ref_obj.sifat]
    pred_groups = [s.phonemes_group for s in out_obj.sifat]

    dmp_obj = dmp_mod.diff_match_patch()
    diffs = dmp_obj.diff_main(ref_obj.phonemes, pred_phonemes)
    seg_list = segment_groups(ref_groups=ref_groups, groups=pred_groups, diffs=diffs)
    sifat_diff_table = expalin_sifat(out_obj.sifat, ref_obj.sifat, diffs)

    # Locate target group index inside seg_list
    seg_pos = None
    for idx, g in enumerate(seg_list):
        if g.ref_idx == target_sifa_idx:
            seg_pos = idx
            break

    adj_inserted_nasal = False
    target_out_idx: int | None = None
    target_align_tag = "unaligned"
    target_pred_phoneme = ""
    target_pred_sifa: dict | None = None

    if seg_pos is not None:
        g_t = seg_list[seg_pos]
        tag_t = g_t.get_tag()
        # Check neighboring pure insertions (e.g., extra nasal inserted adjacent to Meem)
        for nb in (seg_pos - 1, seg_pos + 1):
            if 0 <= nb < len(seg_list):
                g_nb = seg_list[nb]
                if g_nb.get_tag() == "insert" and any(c in g_nb.out for c in "۾ںمن"):
                    adj_inserted_nasal = True

        if tag_t in ("exact", "partial") and g_t.out_idx is not None:
            target_align_tag = tag_t
            target_out_idx = int(g_t.out_idx)
            target_pred_phoneme = str(g_t.out)
            target_pred_sifa = pred_sifat_serialized[target_out_idx]
        elif tag_t == "delete":
            # Look immediately forward for direct replacement insert or merged partial next group
            next_g = seg_list[seg_pos + 1] if (seg_pos + 1) < len(seg_list) else None
            if next_g is not None and next_g.get_tag() == "insert" and next_g.out_idx is not None:
                target_align_tag = "replaced_by_insert"
                target_out_idx = int(next_g.out_idx)
                target_pred_phoneme = str(next_g.out)
                target_pred_sifa = pred_sifat_serialized[target_out_idx]
                adj_inserted_nasal = False  # this insert IS the target realization
            elif next_g is not None and next_g.get_tag() == "partial" and next_g.out_idx is not None:
                target_align_tag = "deleted_and_merged_next"
                target_out_idx = int(next_g.out_idx)
                target_pred_phoneme = f"<merged:{next_g.out}>"
                target_pred_sifa = pred_sifat_serialized[target_out_idx]
            else:
                target_align_tag = "deleted"
                target_pred_phoneme = "<deleted>"

    j_ref_groups = ref_groups[max(0, target_sifa_idx - 1) : min(len(ref_groups), target_sifa_idx + 2)]
    j_ref_str = "".join(j_ref_groups)

    # Extract junction predicted groups cleanly via seg_list around target reference window
    j_pred_parts: list[str] = []
    seen_out_ids: set[int] = set()
    ref_lo = max(0, target_sifa_idx - 1)
    ref_hi = min(len(ref_groups) - 1, target_sifa_idx + 1)
    seg_indices_in_window = [
        i for i, g in enumerate(seg_list) if g.ref_idx is not None and ref_lo <= g.ref_idx <= ref_hi
    ]
    if seg_indices_in_window:
        w0, w1 = min(seg_indices_in_window), max(seg_indices_in_window)
        # Include any sandwiched/following insert linked right after target Meem
        if (w1 + 1) < len(seg_list) and seg_list[w1 + 1].get_tag() == "insert":
            w1 += 1
        for si in range(w0, w1 + 1):
            g = seg_list[si]
            if g.out_idx is not None and g.out_idx not in seen_out_ids:
                seen_out_ids.add(int(g.out_idx))
                j_pred_parts.append(str(g.out))
    j_pred_str = "".join(j_pred_parts)

    gh_u = target_pred_sifa.get("ghonna") if target_pred_sifa else None
    sh_u = target_pred_sifa.get("shidda_or_rakhawa") if target_pred_sifa else None
    hm_u = target_pred_sifa.get("hams_or_jahr") if target_pred_sifa else None
    tf_u = target_pred_sifa.get("tafkheem_or_taqeeq") if target_pred_sifa else None
    it_u = target_pred_sifa.get("itbaq") if target_pred_sifa else None

    gh_txt = gh_u["text"] if gh_u else "None"
    gh_prob = gh_u["prob"] if gh_u else None
    sh_txt = sh_u["text"] if sh_u else "None"
    sh_prob = sh_u["prob"] if sh_u else None

    # Model-recognition taxonomy (strictly reflecting predicted tokens & Sifat, never ground truth)
    raw_grp = target_pred_sifa["phonemes_group"] if target_pred_sifa else ""
    if (
        target_align_tag == "exact"
        and raw_grp == "م"
        and sh_txt == "between"
        and gh_txt == "maghnoon"
        and not adj_inserted_nasal
    ):
        recog_cls = "izhar_consistent"
    elif "۾" in raw_grp:
        recog_cls = "ikhfa_explicit"
    elif "ں" in raw_grp and (gh_txt == "maghnoon" or sh_txt == "rikhw"):
        recog_cls = "concealed_nasal_ikhfa_haqiqi_shift"
    elif (
        target_align_tag in ("partial", "replaced_by_insert")
        and set(raw_grp).issubset({"م", "ن"})
        and len(raw_grp) >= 2
        and gh_txt == "maghnoon"
    ):
        recog_cls = "prolonged_nasal_shift"
    elif (
        target_align_tag == "deleted_and_merged_next"
        and (raw_grp.startswith("نن") or raw_grp.startswith("مم"))
        and gh_txt == "maghnoon"
    ):
        recog_cls = "prolonged_nasal_shift"
    else:
        recog_cls = "ambiguous_or_other"

    if expected_label == "Correct":
        strict_agree = recog_cls == "izhar_consistent"
        broad_agree = recog_cls == "izhar_consistent"
    else:
        strict_agree = recog_cls == "ikhfa_explicit"
        broad_agree = recog_cls in (
            "ikhfa_explicit",
            "concealed_nasal_ikhfa_haqiqi_shift",
            "prolonged_nasal_shift",
        )

    ph_probs = [round(float(p), 5) for p in out_obj.phonemes.probs]
    mean_ph_prob = round(float(np.mean(ph_probs)), 5) if ph_probs else 0.0
    cer = round(levenshtein_distance(ref_obj.phonemes, pred_phonemes) / max(1, len(ref_obj.phonemes)), 4)

    return {
        "ref_phonemes": ref_obj.phonemes,
        "pred_phonemes": pred_phonemes,
        "pred_phonemes_ids": [int(x) for x in out_obj.phonemes.ids],
        "pred_phonemes_probs": ph_probs,
        "pred_phonemes_mean_prob": mean_ph_prob,
        "phoneme_exact_match": pred_phonemes == ref_obj.phonemes,
        "phoneme_cer": cer,
        "target_ref_phoneme": ref_groups[target_sifa_idx],
        "target_pred_phoneme": target_pred_phoneme,
        "target_align_tag": target_align_tag,
        "target_junction_ref": j_ref_str,
        "target_junction_pred": j_pred_str,
        "target_out_sifa_idx": target_out_idx,
        "target_pred_ghonna": gh_txt,
        "target_pred_ghonna_prob": gh_prob,
        "target_pred_shidda": sh_txt,
        "target_pred_shidda_prob": sh_prob,
        "target_pred_hams": hm_u["text"] if hm_u else "None",
        "target_pred_tafkheem": tf_u["text"] if tf_u else "None",
        "target_pred_itbaq": it_u["text"] if it_u else "None",
        "target_sifat_all": target_pred_sifa,
        "model_recognition_class": recog_cls,
        "agrees_with_expected_strict": bool(strict_agree),
        "agrees_with_expected_broad_non_izhar": bool(broad_agree),
        "full_sifat_count": len(pred_sifat_serialized),
        "full_sifat": pred_sifat_serialized,
        "ref_sifat": [s.model_dump() for s in ref_obj.sifat],
        "dmp_diffs": [[int(op), str(txt)] for op, txt in diffs],
        "segment_groups": [
            {
                "tag": g.get_tag(),
                "ref": g.ref,
                "out": g.out,
                "ref_idx": g.ref_idx,
                "out_idx": g.out_idx,
            }
            for g in seg_list
        ],
        "explain_sifat_table": sifat_diff_table,
    }


def classify_pair_discrimination(c_row: dict, i_row: dict) -> tuple[str, bool]:
    """Compare matched Correct vs Incorrect model outputs strictly at the target location."""
    if c_row["inference_status"] != "success" or i_row["inference_status"] != "success":
        return "contradictory_or_failed", False

    outputs_differ = (
        c_row["target_pred_phoneme"] != i_row["target_pred_phoneme"]
        or c_row["target_pred_shidda"] != i_row["target_pred_shidda"]
        or c_row["target_pred_ghonna"] != i_row["target_pred_ghonna"]
        or c_row["target_junction_pred"] != i_row["target_junction_pred"]
    )

    c_cls = c_row["model_recognition_class"]
    i_cls = i_row["model_recognition_class"]

    if c_cls != "izhar_consistent":
        return "contradictory_or_failed", outputs_differ
    if i_cls == "ikhfa_explicit":
        return "explicit_ikhfa_discrimination", outputs_differ
    if i_cls in ("concealed_nasal_ikhfa_haqiqi_shift", "prolonged_nasal_shift"):
        return "non_izhar_nasal_shift_discrimination", outputs_differ
    if i_cls == "izhar_consistent":
        return "no_discrimination_identical_izhar", outputs_differ
    return "ambiguous_divergence", outputs_differ


def build_diff_html(diffs: list[list]) -> str:
    """Format diff-match-patch tuples identically to official explain_gradio coloring."""
    parts = ['<div dir="rtl" class="diffbox">']
    for op, data in diffs:
        esc = html.escape(str(data))
        if op == 0:
            parts.append(f'<span class="d-eq">{esc}</span>')
        elif op == 1:
            parts.append(f'<span class="d-ins">{esc}</span>')
        elif op == -1:
            parts.append(f'<span class="d-del">{esc}</span>')
    parts.append("</div>")
    return "".join(parts)


def format_sifat_summary_html(sifa_dict: dict | None) -> str:
    """Render all 10 Sifat attributes of the target predicted Meem realization cleanly."""
    if not sifa_dict:
        return "<em>Deleted / no predicted Sifa group at target Meem</em>"
    items = []
    for k in SIFA_FIELDS:
        val = sifa_dict.get(k)
        if val is None:
            items.append(f"<li><code>{k}</code>: <em>None</em></li>")
        else:
            items.append(f"<li><code>{k}</code>: <b>{html.escape(val['text'])}</b> ({val['prob']:.3f})</li>")
    return f"<ul class='sifa-list'>{''.join(items)}</ul>"


def build_evaluation_dashboard(rows: list[dict], full_outputs: list[dict], html_path: Path) -> None:
    """Create side-by-side HTML dashboard comparing Muaalem outputs on all 10 pairs."""
    full_by_sid = {r["sample_id"]: r for r in full_outputs}
    df = pd.DataFrame(rows)
    report_dir = html_path.parent

    def rel(p_str: str) -> str:
        try:
            p_rel = Path(p_str).resolve().relative_to(report_dir.parent.resolve()).as_posix()
            return f"../{p_rel}"
        except Exception:
            return Path(p_str).as_uri()

    row_blocks = []
    for pid, grp in df.groupby("pair_id", sort=True):
        c_row = grp[grp["expected_label"] == "Correct"].iloc[0]
        i_row = grp[grp["expected_label"] == "Incorrect"].iloc[0]
        c_full = full_by_sid[c_row["sample_id"]]
        i_full = full_by_sid[i_row["sample_id"]]

        disc = str(c_row["pair_discrimination_class"])
        badge_cls = {
            "explicit_ikhfa_discrimination": "ok",
            "non_izhar_nasal_shift_discrimination": "shift",
            "ambiguous_divergence": "warn",
            "no_discrimination_identical_izhar": "bad",
            "contradictory_or_failed": "bad",
        }.get(disc, "warn")

        c_diff_html = build_diff_html(c_full.get("dmp_diffs", [])) if c_row["inference_status"] == "success" else f"<em>{html.escape(str(c_row['inference_error']))}</em>"
        i_diff_html = build_diff_html(i_full.get("dmp_diffs", [])) if i_row["inference_status"] == "success" else f"<em>{html.escape(str(i_row['inference_error']))}</em>"

        row_blocks.append(
            f"""
            <tr>
              <td>
                <strong>{html.escape(str(pid))}</strong><br>
                <small>{html.escape(str(c_row['sample_type']))}</small><br>
                <span class="badge {badge_cls}">{html.escape(disc)}</span><br>
                <small>{html.escape(str(c_row['source_reader']))} (moshaf {html.escape(str(c_row['moshaf_id']))})</small><br>
                <small>Ayah: {html.escape(str(c_row['source_ayah']))} | Next letter: <b>{html.escape(str(c_row['next_letter']))}</b></small><br>
                <div dir="rtl" class="ar-ctx">{html.escape(str(c_row['word_uthmani']))} {html.escape(str(c_row['next_word_uthmani']))}</div>
                <small>Ref junction: <code dir="rtl">{html.escape(str(c_row['target_junction_ref']))}</code></small><br>
                <b>Correct Audio:</b><br><audio controls preload="none" src="{html.escape(rel(str(c_row['audio_path'])))}"></audio><br>
                <b>Incorrect Audio:</b><br><audio controls preload="none" src="{html.escape(rel(str(i_row['audio_path'])))}"></audio>
              </td>
              <td>
                <div><b>Status:</b> {html.escape(str(c_row['inference_status']))} | <b>Time:</b> {c_row['inference_time_ms']} ms | <b>Warn:</b> {c_row['warnings_count']}</div>
                <div><b>Recognition:</b> <code>{html.escape(str(c_row['model_recognition_class']))}</code> (Strict match: <b>{c_row['agrees_with_expected_strict']}</b>)</div>
                <div><b>Target Junction:</b> <code dir="rtl">{html.escape(str(c_row['target_junction_pred']))}</code> | <b>Group:</b> <code>{html.escape(str(c_row['target_pred_phoneme']))}</code> (<code>{html.escape(str(c_row['target_align_tag']))}</code>)</div>
                <div><b>Phoneme CER:</b> {c_row['phoneme_cer']} | <b>Mean P:</b> {c_row['pred_phonemes_mean_prob']}</div>
                <b>Phoneme Diff vs Reference:</b>
                {c_diff_html}
                <b>Predicted Target Sifat (all 10):</b>
                {format_sifat_summary_html(c_full.get('target_sifat_all'))}
              </td>
              <td>
                <div><b>Status:</b> {html.escape(str(i_row['inference_status']))} | <b>Time:</b> {i_row['inference_time_ms']} ms | <b>Warn:</b> {i_row['warnings_count']}</div>
                <div><b>Recognition:</b> <code>{html.escape(str(i_row['model_recognition_class']))}</code> (Strict: <b>{i_row['agrees_with_expected_strict']}</b> | Broad non-Izhar: <b>{i_row['agrees_with_expected_broad_non_izhar']}</b>)</div>
                <div><b>Target Junction:</b> <code dir="rtl">{html.escape(str(i_row['target_junction_pred']))}</code> | <b>Group:</b> <code>{html.escape(str(i_row['target_pred_phoneme']))}</code> (<code>{html.escape(str(i_row['target_align_tag']))}</code>)</div>
                <div><b>Phoneme CER:</b> {i_row['phoneme_cer']} | <b>Mean P:</b> {i_row['pred_phonemes_mean_prob']}</div>
                <b>Phoneme Diff vs Reference:</b>
                {i_diff_html}
                <b>Predicted Target Sifat (all 10):</b>
                {format_sifat_summary_html(i_full.get('target_sifat_all'))}
              </td>
            </tr>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Stage 3 V2 — Full Muaalem v3.2 Model Evaluation Dashboard (10 Pairs / 20 Samples)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 10px; vertical-align: top; text-align: left; }}
  th {{ background: #0f172a; color: #fff; position: sticky; top: 0; z-index: 2; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; margin: 4px 0; }}
  .ok {{ background: #dcfce7; color: #166534; }}
  .shift {{ background: #dbeafe; color: #1e40af; }}
  .warn {{ background: #fef3c7; color: #92400e; }}
  .bad {{ background: #fee2e2; color: #991b1b; }}
  .diffbox {{ background: #0f172a; padding: 6px 10px; border-radius: 4px; font-size: 18px; margin: 6px 0; line-height: 1.5; }}
  .d-eq {{ color: #f8fafc; }}
  .d-ins {{ color: #4ade80; font-weight: 700; }}
  .d-del {{ color: #f87171; text-decoration: line-through; }}
  .ar-ctx {{ font-size: 1.15em; margin: 4px 0; }}
  .sifa-list {{ margin: 4px 0 0 0; padding-left: 16px; columns: 2; font-size: 12px; }}
  audio {{ width: 235px; height: 28px; margin-top: 2px; }}
</style>
</head>
<body>
<h1>Stage 3 V2 — Full Muaalem v3.2 Model Evaluation (All 20 Samples)</h1>
<p>Unmodified <code>obadx/muaalem-model-v3_2</code> via <code>quran_muaalem.Muaalem</code> (connected-speech <code>quran_phonetizer</code> reference, default preprocessing, batched per pair).<br>
Diff colors: <span style="background:#0f172a;color:#f8fafc;padding:1px 4px">white=match</span>, <span style="background:#0f172a;color:#4ade80;padding:1px 4px">green=inserted by model</span>, <span style="background:#0f172a;color:#f87171;text-decoration:line-through;padding:1px 4px">red=deleted from ref</span>.</p>
<table>
  <thead>
    <tr>
      <th style="width:22%">Pair &amp; Audio</th>
      <th style="width:39%">Correct Member (Expected: Izhar Shafawi)</th>
      <th style="width:39%">Incorrect Member (Target Test: Ikhfa Shafawi in Izhar Context)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(row_blocks)}
  </tbody>
</table>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(doc, encoding="utf-8")


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "evaluate_stage3_v2_muaalem.log"
    eval_logger = logging.getLogger("eval_stage3_v2")
    eval_logger.setLevel(logging.INFO)
    eval_logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    eval_logger.addHandler(fh)
    eval_logger.addHandler(sh)

    # Root log capture handler for decode.py / inference.py warnings
    root_logger = logging.getLogger()
    if root_logger.level > logging.INFO or root_logger.level == logging.NOTSET:
        root_logger.setLevel(logging.INFO)
    log_cap = CaptureLogHandler()
    log_cap.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    root_logger.addHandler(log_cap)

    t0_all = time.perf_counter()
    proto_df = pd.read_csv(OUT_META_DIR / "prototype_samples.csv")
    moshaf_meta = {
        str(m["id"]): m
        for m in json.loads((META_DIR / "moshaf_metadata.json").read_text(encoding="utf-8"))
    }

    local_dir = snapshot_download(MODEL_REPO_ID, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    eval_logger.info("Loading unmodified Muaalem from %s on %s (%s)", local_dir, device, dtype)
    muaalem = Muaalem(model_name_or_path=local_dir, device=device, dtype=dtype)
    muaalem.model.eval()

    csv_rows: list[dict] = []
    full_outputs: list[dict] = []

    pair_ids = sorted(proto_df["pair_id"].unique().tolist())
    assert len(pair_ids) == 10 and len(proto_df) == 20, (len(pair_ids), len(proto_df))

    for batch_idx, pid in enumerate(pair_ids, start=1):
        grp = proto_df[proto_df["pair_id"] == pid]
        c_src = grp[grp["label"] == "Correct"].iloc[0].to_dict()
        i_src = grp[grp["label"] == "Incorrect"].iloc[0].to_dict()
        batch_id = f"batch_{batch_idx:02d}_{pid}"

        ref_obj, target_sifa_idx = build_crop_reference_output(
            uthmani_text=str(c_src["uthmani_text"]),
            moshaf_row=moshaf_meta[str(c_src["moshaf_id"])],
            crop_phonemes=str(c_src["crop_phonemes"]),
            meem_char_offset_in_crop=int(c_src["meem_char_offset_in_crop"]),
        )

        # Load waves with Muaalem's standard librosa mono 16kHz loader
        c_wave, _ = librosa.core.load(str(c_src["audio_path"]), sr=TARGET_SR, mono=True)
        i_wave, _ = librosa.core.load(str(i_src["audio_path"]), sr=TARGET_SR, mono=True)

        pair_items = [(c_src, c_wave), (i_src, i_wave)]
        pair_results: list[tuple[dict, object | None, str, str, list[str], float]] = []

        # Batched forward pass per matched pair [Correct, Incorrect]
        log_cap.drain()
        with warnings.catch_warnings(record=True) as caught_w:
            warnings.simplefilter("always")
            if device == "cuda":
                torch.cuda.synchronize()
            t_b0 = time.perf_counter()
            try:
                outs = muaalem(
                    [c_wave, i_wave],
                    [ref_obj, ref_obj],
                    sampling_rate=TARGET_SR,
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t_b0) * 1000.0
                batch_warns = [f"Warning:{type(w.message).__name__}:{w.message}" for w in caught_w] + log_cap.drain()
                assert len(outs) == 2
                for src, out in zip([c_src, i_src], outs):
                    pair_results.append((src, out, "success", "", batch_warns, round(elapsed_ms / 2.0, 2)))
            except Exception as batch_exc:
                if device == "cuda":
                    torch.cuda.synchronize()
                batch_warns = [f"BatchFallback:{type(batch_exc).__name__}:{batch_exc}"] + [
                    f"Warning:{type(w.message).__name__}:{w.message}" for w in caught_w
                ] + log_cap.drain()
                for src, wv in pair_items:
                    log_cap.drain()
                    with warnings.catch_warnings(record=True) as cw2:
                        warnings.simplefilter("always")
                        t_s0 = time.perf_counter()
                        try:
                            out_single = muaalem([wv], [ref_obj], sampling_rate=TARGET_SR)[0]
                            if device == "cuda":
                                torch.cuda.synchronize()
                            s_ms = (time.perf_counter() - t_s0) * 1000.0
                            s_warns = batch_warns + [f"Warning:{type(w.message).__name__}:{w.message}" for w in cw2] + log_cap.drain()
                            pair_results.append((src, out_single, "success", "", s_warns, round(s_ms, 2)))
                        except Exception as s_exc:
                            s_ms = (time.perf_counter() - t_s0) * 1000.0
                            s_warns = batch_warns + [f"Warning:{type(w.message).__name__}:{w.message}" for w in cw2] + log_cap.drain()
                            pair_results.append((src, None, "failed", f"{type(s_exc).__name__}:{s_exc}", s_warns, round(s_ms, 2)))

        # Sanity-check batch_01 unbatched vs batched determinism so padding has zero distortion
        if batch_idx == 1 and pair_results[0][2] == "success":
            unb_c = muaalem([c_wave], [ref_obj], sampling_rate=TARGET_SR)[0]
            log_cap.drain()
            assert unb_c.phonemes.text == pair_results[0][1].phonemes.text, (
                unb_c.phonemes.text,
                pair_results[0][1].phonemes.text,
            )
            assert len(unb_c.sifat) == len(pair_results[0][1].sifat)
            eval_logger.info("Batching parity sanity check on pair_01 Correct: EXACT match with single-sample inference.")

        pair_csv_pair: list[dict] = []
        pair_full_pair: list[dict] = []
        for src, out_obj, status, err_msg, warn_list, inf_ms in pair_results:
            base_meta = {
                "pair_id": str(src["pair_id"]),
                "sample_id": str(src["sample_id"]),
                "expected_label": str(src["label"]),
                "sample_type": str(src["sample_type"]),
                "moshaf_id": str(src["moshaf_id"]),
                "source_reader": str(src["source_reader"]),
                "source_ayah": str(src["source_ayah"]),
                "word_uthmani": str(src["word_uthmani"]),
                "next_word_uthmani": str(src["next_word_uthmani"]),
                "next_letter": str(src["next_letter"]),
                "audio_path": str(src["audio_path"]),
                "inference_status": status,
                "inference_error": err_msg,
                "warnings_count": len(warn_list),
                "warnings_text": " | ".join(warn_list),
                "inference_time_ms": inf_ms,
                "batch_id": batch_id,
            }
            if status == "success" and out_obj is not None:
                parsed = align_and_classify_sample(str(src["label"]), ref_obj, target_sifa_idx, out_obj)
            else:
                parsed = {
                    "ref_phonemes": ref_obj.phonemes,
                    "pred_phonemes": "",
                    "pred_phonemes_ids": [],
                    "pred_phonemes_probs": [],
                    "pred_phonemes_mean_prob": 0.0,
                    "phoneme_exact_match": False,
                    "phoneme_cer": 1.0,
                    "target_ref_phoneme": ref_obj.sifat[target_sifa_idx].phonemes,
                    "target_pred_phoneme": "<failed>",
                    "target_align_tag": "failed",
                    "target_junction_ref": "",
                    "target_junction_pred": "<failed>",
                    "target_out_sifa_idx": None,
                    "target_pred_ghonna": "None",
                    "target_pred_ghonna_prob": None,
                    "target_pred_shidda": "None",
                    "target_pred_shidda_prob": None,
                    "target_pred_hams": "None",
                    "target_pred_tafkheem": "None",
                    "target_pred_itbaq": "None",
                    "target_sifat_all": None,
                    "model_recognition_class": "ambiguous_or_other",
                    "agrees_with_expected_strict": False,
                    "agrees_with_expected_broad_non_izhar": False,
                    "full_sifat_count": 0,
                    "full_sifat": [],
                    "ref_sifat": [s.model_dump() for s in ref_obj.sifat],
                    "dmp_diffs": [],
                    "segment_groups": [],
                    "explain_sifat_table": [],
                }

            csv_rec = {
                **base_meta,
                "ref_phonemes": parsed["ref_phonemes"],
                "pred_phonemes": parsed["pred_phonemes"],
                "pred_phonemes_mean_prob": parsed["pred_phonemes_mean_prob"],
                "phoneme_exact_match": parsed["phoneme_exact_match"],
                "phoneme_cer": parsed["phoneme_cer"],
                "target_ref_phoneme": parsed["target_ref_phoneme"],
                "target_pred_phoneme": parsed["target_pred_phoneme"],
                "target_align_tag": parsed["target_align_tag"],
                "target_junction_ref": parsed["target_junction_ref"],
                "target_junction_pred": parsed["target_junction_pred"],
                "target_pred_ghonna": parsed["target_pred_ghonna"],
                "target_pred_ghonna_prob": parsed["target_pred_ghonna_prob"],
                "target_pred_shidda": parsed["target_pred_shidda"],
                "target_pred_shidda_prob": parsed["target_pred_shidda_prob"],
                "target_pred_hams": parsed["target_pred_hams"],
                "target_pred_tafkheem": parsed["target_pred_tafkheem"],
                "target_pred_itbaq": parsed["target_pred_itbaq"],
                "target_sifat_all_json": json.dumps(parsed["target_sifat_all"], ensure_ascii=False),
                "model_recognition_class": parsed["model_recognition_class"],
                "agrees_with_expected_strict": parsed["agrees_with_expected_strict"],
                "agrees_with_expected_broad_non_izhar": parsed["agrees_with_expected_broad_non_izhar"],
                "full_sifat_count": parsed["full_sifat_count"],
            }
            full_rec = {
                **base_meta,
                "warnings": warn_list,
                "target_sifa_idx_in_ref": target_sifa_idx,
                **parsed,
            }
            pair_csv_pair.append(csv_rec)
            pair_full_pair.append(full_rec)

        disc_cls, diff_target = classify_pair_discrimination(pair_csv_pair[0], pair_csv_pair[1])
        for cr, fr in zip(pair_csv_pair, pair_full_pair):
            cr["pair_discrimination_class"] = disc_cls
            cr["pair_outputs_differ_at_target"] = diff_target
            fr["pair_discrimination_class"] = disc_cls
            fr["pair_outputs_differ_at_target"] = diff_target

        csv_rows.extend(pair_csv_pair)
        full_outputs.extend(pair_full_pair)

        eval_logger.info(
            "%s (%s %s): C[%s junc=%s cls=%s] | I[%s junc=%s cls=%s] | pair=%s (warn=%d/%d)",
            pid,
            c_src["sample_type"],
            c_src["source_ayah"],
            pair_csv_pair[0]["target_pred_phoneme"],
            pair_csv_pair[0]["target_junction_pred"],
            pair_csv_pair[0]["model_recognition_class"],
            pair_csv_pair[1]["target_pred_phoneme"],
            pair_csv_pair[1]["target_junction_pred"],
            pair_csv_pair[1]["model_recognition_class"],
            disc_cls,
            pair_csv_pair[0]["warnings_count"],
            pair_csv_pair[1]["warnings_count"],
        )

    csv_out_path = OUT_META_DIR / "stage3_v2_muaalem_evaluation.csv"
    out_df = pd.DataFrame(csv_rows)
    out_df.to_csv(csv_out_path, index=False, encoding="utf-8")

    # Compute summary metrics
    c_sub = out_df[out_df["expected_label"] == "Correct"]
    i_sub = out_df[out_df["expected_label"] == "Incorrect"]
    p_sub = c_sub  # one row per pair for pair_discrimination_class

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo_id": MODEL_REPO_ID,
        "device": device,
        "dtype": str(dtype),
        "total_elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "total_samples": int(len(out_df)),
        "total_pairs": int(out_df["pair_id"].nunique()),
        "successful_inferences": int((out_df["inference_status"] == "success").sum()),
        "failed_inferences": int((out_df["inference_status"] != "success").sum()),
        "samples_with_warnings": int((out_df["warnings_count"] > 0).sum()),
        "correct_recognition_counts": {str(k): int(v) for k, v in c_sub["model_recognition_class"].value_counts().items()},
        "incorrect_recognition_counts": {str(k): int(v) for k, v in i_sub["model_recognition_class"].value_counts().items()},
        "pair_discrimination_counts": {str(k): int(v) for k, v in p_sub["pair_discrimination_class"].value_counts().items()},
        "correct_izhar_consistent_count": int((c_sub["model_recognition_class"] == "izhar_consistent").sum()),
        "incorrect_explicit_ikhfa_count": int((i_sub["model_recognition_class"] == "ikhfa_explicit").sum()),
        "incorrect_broad_non_izhar_shift_count": int(i_sub["agrees_with_expected_broad_non_izhar"].sum()),
        "incorrect_ambiguous_or_other_count": int((i_sub["model_recognition_class"] == "ambiguous_or_other").sum()),
        "incorrect_missed_izhar_count": int((i_sub["model_recognition_class"] == "izhar_consistent").sum()),
        "pair_strict_discrimination_count": int((p_sub["pair_discrimination_class"] == "explicit_ikhfa_discrimination").sum()),
        "pair_broad_nasal_discrimination_count": int(
            p_sub["pair_discrimination_class"].isin(
                ["explicit_ikhfa_discrimination", "non_izhar_nasal_shift_discrimination"]
            ).sum()
        ),
        "pair_outputs_differ_at_target_count": int(p_sub["pair_outputs_differ_at_target"].sum()),
    }

    full_payload = {"summary": summary, "samples": full_outputs}
    full_json_path = OUT_META_DIR / "stage3_v2_muaalem_full_outputs.json"
    full_json_path.write_text(json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    dash_path = REPORTS_DIR / "stage3_v2_muaalem_dashboard.html"
    build_evaluation_dashboard(csv_rows, full_outputs, dash_path)

    eval_logger.info("Evaluation COMPLETE in %.2fs | %s", time.perf_counter() - t0_all, json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
