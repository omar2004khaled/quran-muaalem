"""
Pure 11-Head CTC Evaluation Engine (ZERO extra heads, ZERO auxiliary MLPs).
Uses 7-hypothesis CTC forced alignment + optional validation-calibrated standard 11-head CTC posteriors
(phonemes, shidda_or_rakhawa, ghonna) across:
  - Held-out unseen-reciter synthetic benchmark (val=505, test=609)
  - 6-bucket natural benchmark (nat_val=180, nat_test=580)
  - 330 natural clean Meem slots (izhar_clean, canonical_ikhfa_shafawi, canonical_idgham_shafawi)
  - 5 real manual voice recordings
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as TAF
from librosa.core import load as librosa_load

V2_DIR = Path(r"E:\Muaalem_Tajweed_Dataset\comprehensive_meem_v2")
sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, str(V2_DIR / "training"))
sys.path.insert(0, str(V2_DIR / "scripts"))

from quran_muaalem.decode import phonemes_level_greedy_decode
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
from quran_transcript import MoshafAttributes, quran_phonetizer
from eval_engine import (
    _extract_valid_ctc_lengths,
    compute_multiclass_metrics,
    decide_tajweed_assessment,
    evaluate_natural_benchmark,
    expected_calibration_error,
    wilson_ci,
)
from quran_meem_context import extract_meem_sakinah_contexts
from target_utils import GHUNNAH_LABELS, REALIZATION_LABELS

HYPOTHESES_7 = ("م", "۾", "۾۾", "۾۾۾", "مم", "ممم", "مممم")

HYP_TO_CLASS = {
    "م": ("clear_meem", "none_intrinsic"),
    "۾": ("concealed_meem", "none_intrinsic"),
    "۾۾": ("concealed_meem", "insufficient_short"),
    "۾۾۾": ("concealed_meem", "full_sustained"),
    "مم": ("merged_meem", "none_intrinsic"),
    "ممم": ("merged_meem", "insufficient_short"),
    "مممم": ("merged_meem", "full_sustained"),
}


def align_7_hypotheses(
    ph_log_probs_2d: torch.Tensor,
    crop_phonemes_orig: str,
    m_off: int,
    orig_tok_len: int,
    ph_vocab: dict[str, int],
) -> dict:
    """Run oracle-free 7-hypothesis CTC forced alignment on phonemes head logits."""
    t_len = int(ph_log_probs_2d.shape[0])
    if t_len <= 2:
        return {"best_hyp": "م", "hyp_scores": {"م": 0.0}, "t0": 0, "t1": max(1, t_len), "rel_ratio": 2.0}

    prefix = crop_phonemes_orig[:m_off]
    suffix = crop_phonemes_orig[m_off + orig_tok_len :]
    lp_batch = ph_log_probs_2d.unsqueeze(0)

    hyp_scores: dict[str, float] = {}
    best_hyp = None
    best_sc = -1e18
    best_span = (0, max(1, t_len), 2.0)

    for hyp in HYPOTHESES_7:
        cand_ph = prefix + hyp + suffix
        ids = [ph_vocab[ch] for ch in cand_ph if ch in ph_vocab and ph_vocab[ch] > 0]
        if not ids or t_len < len(ids) + 2:
            continue
        tgt_t = torch.tensor([ids], dtype=torch.int32)
        try:
            al_toks, al_scores = TAF.forced_align(lp_batch, tgt_t, blank=0)
            spans = TAF.merge_tokens(al_toks[0], al_scores[0].exp())
            if len(spans) != len(ids):
                continue
            sc = float(al_scores[0].sum().item())
            hyp_scores[hyp] = sc
            if sc > best_sc:
                best_sc = sc
                best_hyp = hyp
                pi = len(prefix)
                t0 = int(spans[pi - 1].end) if pi > 0 else int(spans[pi].start)
                t1 = int(spans[pi + len(hyp)].start) if (pi + len(hyp)) < len(spans) else int(spans[pi + len(hyp) - 1].end)
                t0_c = max(0, t0)
                t1_c = min(t_len, max(t0_c + 1, t1))
                speech_f = max(1, int(spans[-1].end) - int(spans[0].start))
                non_meem_f = max(1, speech_f - (t1_c - t0_c))
                non_meem_cnt = max(1, len(spans) - len(hyp))
                avg_other_f = float(non_meem_f) / float(non_meem_cnt)
                rel_ratio = float(t1_c - t0_c) / max(0.5, avg_other_f)
                best_span = (t0_c, t1_c, rel_ratio)
        except Exception:
            continue

    if best_hyp is None:
        frac = (m_off + 0.5 * orig_tok_len) / max(1, len(crop_phonemes_orig))
        mid = int(round(frac * t_len))
        return {
            "best_hyp": "م",
            "hyp_scores": {"م": 0.0},
            "t0": max(0, mid - 3),
            "t1": min(t_len, mid + 4),
            "rel_ratio": 2.0,
        }

    return {
        "best_hyp": best_hyp,
        "hyp_scores": hyp_scores,
        "t0": best_span[0],
        "t1": best_span[1],
        "rel_ratio": best_span[2],
    }


def extract_pure_ctc_span_posteriors(
    ph_logits_2d: torch.Tensor,
    sh_logits_2d: torch.Tensor,
    gh_logits_2d: torch.Tensor,
    t0: int,
    t1: int,
    vocab: dict,
) -> dict[str, float]:
    """Extract non-blank frame posteriors strictly from Muaalem's 3 standard CTC heads."""
    t_len = int(ph_logits_2d.shape[0])
    s = max(0, min(t_len - 1, int(t0)))
    e = max(s + 1, min(t_len, int(t1)))

    ph_probs = torch.softmax(ph_logits_2d[s:e], dim=-1)
    sh_probs = torch.softmax(sh_logits_2d[s:e], dim=-1)
    gh_probs = torch.softmax(gh_logits_2d[s:e], dim=-1)

    mk_id = int(vocab["phonemes"]["۾"])
    m_id = int(vocab["phonemes"]["م"])
    rk_id = int(vocab["shidda_or_rakhawa"]["[رخو]"])
    bw_id = int(vocab["shidda_or_rakhawa"]["[بين الشدة والرخاوة]"])
    g_no_id = int(vocab["ghonna"]["[لا غنة]"])
    g_yes_id = int(vocab["ghonna"]["[مغن]"])

    non_blank = (1.0 - ph_probs[:, 0]).clamp_min(0.05)
    weights = non_blank / non_blank.sum().clamp_min(1e-6)

    mk_w = float((ph_probs[:, mk_id] * weights).sum().item())
    m_w = float((ph_probs[:, m_id] * weights).sum().item())
    rk_w = float((sh_probs[:, rk_id] * weights).sum().item())
    bw_w = float((sh_probs[:, bw_id] * weights).sum().item())
    gh_no_w = float((gh_probs[:, g_no_id] * weights).sum().item())
    gh_yes_w = float((gh_probs[:, g_yes_id] * weights).sum().item())
    rk_max = float(sh_probs[:, rk_id].max().item())
    mk_max = float(ph_probs[:, mk_id].max().item())

    return {
        "mk_w": mk_w,
        "m_w": m_w,
        "rk_w": rk_w,
        "bw_w": bw_w,
        "gh_no_w": gh_no_w,
        "gh_yes_w": gh_yes_w,
        "rk_max": rk_max,
        "mk_max": mk_max,
    }


def decode_pure_ctc_prediction(
    hyp_info: dict,
    post: dict[str, float],
    use_calibrated_cues: bool = False,
    rk_thresh: float = 0.06,
    mk_thresh: float = 0.08,
) -> tuple[str, str, float, float, list[str]]:
    """Map pure 11-head CTC signals -> (pred_realization, pred_ghunnah, r_conf, g_conf, notes)."""
    if hyp_info.get("override") is not None:
        o_real, o_gh, o_rc, o_gc = hyp_info["override"]
        return o_real, o_gh, float(o_rc), float(o_gc), ["post_hoc_decoder"]
    best_hyp = hyp_info["best_hyp"]
    p_real, p_gh = HYP_TO_CLASS[best_hyp]
    notes: list[str] = []

    # Realization confidence from normalized hypothesis softmax + Sifat consistency
    scores = hyp_info["hyp_scores"]
    real_groups = {
        "clear_meem": ["م"],
        "concealed_meem": ["۾", "۾۾", "۾۾۾"],
        "merged_meem": ["مم", "ممم", "مممم"],
    }
    max_s = max(scores.values()) if scores else 0.0
    exp_s = {k: float(np.exp(v - max_s)) for k, v in scores.items()}
    tot_e = sum(exp_s.values()) or 1.0
    r_conf = sum(exp_s.get(h, 0.0) for h in real_groups[p_real]) / tot_e
    g_conf = exp_s.get(best_hyp, 0.0) / tot_e

    if use_calibrated_cues:
        # Pure-CTC cue check when forced alignment collapsed brief concealment into short "م"
        # (never override if Sifat clearly indicates merged closed lips or clear "م" with very low rk & mk)
        if best_hyp == "م":
            if post["rk_w"] >= rk_thresh or post["mk_w"] >= mk_thresh:
                p_real = "concealed_meem"
                r_conf = max(r_conf, min(0.85, 0.55 + post["rk_w"] + post["mk_w"]))
                notes.append(f"ctc_short_concealment_cue(rk={post['rk_w']:.3f},mk={post['mk_w']:.3f})")
            if post["gh_no_w"] >= 0.45:
                p_gh = "none_intrinsic"
                g_conf = max(g_conf, post["gh_no_w"])
            elif post["gh_yes_w"] >= 0.70 and post["rk_w"] < 0.04 and post["mk_w"] < 0.04:
                # Clear short Izhar keeps intrinsic none_intrinsic
                p_gh = "none_intrinsic"
        elif best_hyp in ("۾", "مم") and post["gh_no_w"] < 0.35 and post["gh_yes_w"] > 0.65:
            # Guard: if Sifat ghonna says full [مغن], inspect duration/ratio
            pass

    return p_real, p_gh, round(float(r_conf), 4), round(float(g_conf), 4), notes


@torch.no_grad()
def extract_pure_ctc_signals(
    model,
    fe,
    tokenizer,
    records: list[dict],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 4,
) -> list[dict]:
    """Run one GPU forward pass over records and extract all 11-head CTC signals (no aux heads)."""
    was_train = model.training
    model.eval()
    ph_vocab = tokenizer.vocab["phonemes"]
    extracted = []

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        waves = []
        for r in batch:
            w, _ = sf.read(r["audio_path"], dtype="float32")
            if w.ndim == 2:
                w = w.mean(axis=1)
            waves.append(w)

        feats = fe(waves, sampling_rate=16000, return_tensors="pt", padding=True)
        in_f = feats["input_features"].to(device=device, dtype=dtype)
        attn_m = feats["attention_mask"].to(device=device, dtype=torch.long)
        vl_list = _extract_valid_ctc_lengths(model, attn_m)

        out = model(input_features=in_f, attention_mask=attn_m, return_dict=True)
        ph_all = out.logits["phonemes"].float().cpu()
        sh_all = out.logits["shidda_or_rakhawa"].float().cpu()
        gh_all = out.logits["ghonna"].float().cpu()

        for bi, r in enumerate(batch):
            vl = vl_list[bi]
            ph_l = ph_all[bi, :vl]
            sh_l = sh_all[bi, :vl]
            gh_l = gh_all[bi, :vl]
            lp_2d = F.log_softmax(ph_l, dim=-1)

            hyp_info = align_7_hypotheses(
                lp_2d,
                str(r["crop_phonemes_orig"]),
                int(r["meem_char_offset_in_crop"]),
                int(r.get("orig_meem_tok_len", 1)),
                ph_vocab,
            )
            post = extract_pure_ctc_span_posteriors(
                ph_l, sh_l, gh_l, hyp_info["t0"], hyp_info["t1"], tokenizer.vocab
            )
            extracted.append({"rec": r, "hyp_info": hyp_info, "post": post})

    if was_train:
        model.train()
    return extracted


def score_extracted_signals(
    extracted: list[dict],
    mode_name: str,
    use_calibrated_cues: bool = False,
    rk_thresh: float = 0.06,
    mk_thresh: float = 0.08,
) -> dict:
    pred_rows = []
    for item in extracted:
        r = item["rec"]
        p_real, p_gh, r_c, g_c, notes = decode_pure_ctc_prediction(
            item["hyp_info"],
            item["post"],
            use_calibrated_cues=use_calibrated_cues,
            rk_thresh=rk_thresh,
            mk_thresh=mk_thresh,
        )
        dec = decide_tajweed_assessment(r["expected_rule"], p_real, p_gh)
        pred_rows.append({
            "sample_id": r["sample_id"],
            "pair_id": r.get("pair_id", ""),
            "split": r.get("split", ""),
            "reader_id": str(r.get("reader_id", "")),
            "moshaf_id": str(r.get("moshaf_id", "")),
            "sample_type": str(r.get("sample_type", "")),
            "next_letter": str(r.get("next_letter", "")),
            "prev_vowel": str(r.get("prev_vowel", "")),
            "duration": float(r.get("duration", 0.0)),
            "expected_rule": r["expected_rule"],
            "true_realization": r["actual_realization"],
            "true_ghunnah": r["acoustic_ghunnah"],
            "true_ghunnah_app": r["ghunnah_appropriateness"],
            "true_is_rule_correct": bool(r["is_rule_correct"]),
            "true_is_ghunnah_correct": bool(r["is_ghunnah_correct"]),
            "true_overall_correct": bool(r["overall_is_correct"]),
            "true_error_type": str(r["error_type"]),
            "pred_realization": p_real,
            "pred_ghunnah": p_gh,
            "pred_real_conf": r_c,
            "pred_gh_conf": g_c,
            "aligned_hyp": item["hyp_info"]["best_hyp"],
            "rk_w": round(item["post"]["rk_w"], 4),
            "mk_w": round(item["post"]["mk_w"], 4),
            "gh_no_w": round(item["post"]["gh_no_w"], 4),
            "notes": ";".join(notes),
            **dec,
        })

    real_m = compute_multiclass_metrics(
        [x["true_realization"] for x in pred_rows],
        [x["pred_realization"] for x in pred_rows],
        REALIZATION_LABELS,
    )
    gh_m = compute_multiclass_metrics(
        [x["true_ghunnah"] for x in pred_rows],
        [x["pred_ghunnah"] for x in pred_rows],
        GHUNNAH_LABELS,
    )
    overall_acc = sum(1 for x in pred_rows if x["true_overall_correct"] == x["pred_overall_is_correct"]) / max(1, len(pred_rows))
    rule_acc = sum(1 for x in pred_rows if x["true_is_rule_correct"] == x["pred_is_rule_correct"]) / max(1, len(pred_rows))
    gh_ok_acc = sum(1 for x in pred_rows if x["true_is_ghunnah_correct"] == x["pred_is_ghunnah_correct"]) / max(1, len(pred_rows))
    exact_err_acc = sum(1 for x in pred_rows if x["true_error_type"] == x["pred_error_type"]) / max(1, len(pred_rows))

    tp_err = sum(1 for x in pred_rows if (not x["true_overall_correct"]) and (not x["pred_overall_is_correct"]))
    fp_err = sum(1 for x in pred_rows if x["true_overall_correct"] and (not x["pred_overall_is_correct"]))
    fn_err = sum(1 for x in pred_rows if (not x["true_overall_correct"]) and x["pred_overall_is_correct"])
    tn_err = sum(1 for x in pred_rows if x["true_overall_correct"] and x["pred_overall_is_correct"])
    err_prec = tp_err / max(1, tp_err + fp_err)
    err_rec = tp_err / max(1, tp_err + fn_err)
    err_f1 = 2 * err_prec * err_rec / max(1e-9, err_prec + err_rec)
    fpr = fp_err / max(1, fp_err + tn_err)
    fnr = fn_err / max(1, fn_err + tp_err)

    subst_metrics = {}
    for (er, tr_r) in [
        ("izhar_shafawi", "concealed_meem"),
        ("izhar_shafawi", "merged_meem"),
        ("ikhfa_shafawi", "clear_meem"),
        ("ikhfa_shafawi", "merged_meem"),
        ("idgham_shafawi", "clear_meem"),
        ("idgham_shafawi", "concealed_meem"),
    ]:
        sub = [x for x in pred_rows if x["expected_rule"] == er and x["true_realization"] == tr_r]
        n_s = len(sub)
        n_hit_real = sum(1 for x in sub if x["pred_realization"] == tr_r)
        n_hit_err = sum(1 for x in sub if not x["pred_overall_is_correct"])
        subst_metrics[f"{er}__{tr_r}"] = {
            "support": n_s,
            "exact_realization_recall": round(n_hit_real / max(1, n_s), 4),
            "error_detection_recall": round(n_hit_err / max(1, n_s), 4),
        }

    return {
        "mode": mode_name,
        "total_clips": len(pred_rows),
        "realization_metrics": real_m,
        "ghunnah_metrics": gh_m,
        "overall_acc": round(overall_acc, 4),
        "rule_correctness_acc": round(rule_acc, 4),
        "ghunnah_appropriateness_acc": round(gh_ok_acc, 4),
        "exact_error_type_acc": round(exact_err_acc, 4),
        "error_detection": {
            "tp": tp_err, "fp": fp_err, "fn": fn_err, "tn": tn_err,
            "precision": round(err_prec, 4),
            "recall": round(err_rec, 4),
            "f1": round(err_f1, 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
        },
        "six_substitutions": subst_metrics,
        "rows": pred_rows,
    }


@torch.no_grad()
def extract_clean_meem_slot_signals(
    model,
    fe,
    tokenizer,
    nat_records: list[dict],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> list[dict]:
    """Extract per-slot 11-head CTC signals ONCE for natural unedited Izhar, Ikhfa & Idgham clips."""
    model.eval()
    ma = MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4, madd_aared_len=4, meem_mokhfah="ikhfaa")
    target_bkts = {"izhar_clean", "canonical_ikhfa_shafawi", "canonical_idgham_shafawi"}
    clean_recs = [r for r in nat_records if str(r["bucket"]) in target_bkts]

    slots_data = []
    for idx, r in enumerate(clean_recs):
        if (idx + 1) % 80 == 0:
            print(f"  [clean_meem_slots] {idx+1}/{len(clean_recs)} clips...", flush=True)
        uthmani = str(r["uthmani_text"])
        ph_script = quran_phonetizer(uthmani, ma, remove_spaces=True).phonemes
        ctxs = extract_meem_sakinah_contexts(uthmani)
        meem_slots = []
        i = 0
        while i < len(ph_script):
            if ph_script[i : i + 4] == "مممم":
                meem_slots.append((i, 4)); i += 4
            elif ph_script[i : i + 3] == "۾۾۾":
                meem_slots.append((i, 3)); i += 3
            elif ph_script[i] == "م":
                if i + 1 < len(ph_script) and ph_script[i + 1] in {"َ", "ُ", "ِ"}:
                    i += 1
                else:
                    meem_slots.append((i, 1)); i += 1
            else:
                i += 1
        if not ctxs or not meem_slots:
            continue

        w, _ = sf.read(r["audio_path"], dtype="float32")
        if w.ndim == 2:
            w = w.mean(axis=1)
        feats = fe([w], sampling_rate=16000, return_tensors="pt")
        in_f = feats["input_features"].to(device=device, dtype=dtype)
        attn_m = feats["attention_mask"].to(device=device, dtype=torch.long)
        vl = _extract_valid_ctc_lengths(model, attn_m)[0]
        out = model(input_features=in_f, attention_mask=attn_m, return_dict=True)
        ph_l = out.logits["phonemes"][0, :vl].float().cpu()
        sh_l = out.logits["shidda_or_rakhawa"][0, :vl].float().cpu()
        gh_l = out.logits["ghonna"][0, :vl].float().cpu()
        lp_2d = F.log_softmax(ph_l, dim=-1)

        bkt = str(r["bucket"])
        exp_rule_for_bkt = {
            "izhar_clean": "izhar_shafawi",
            "canonical_ikhfa_shafawi": "ikhfa_shafawi",
            "canonical_idgham_shafawi": "idgham_shafawi",
        }[bkt]
        for k, ctx in enumerate(ctxs):
            if k >= len(meem_slots) or ctx["expected_rule"] != exp_rule_for_bkt:
                continue
            m_off, tok_len = meem_slots[k]
            hi = align_7_hypotheses(lp_2d, ph_script, m_off, tok_len, tokenizer.vocab["phonemes"])
            post = extract_pure_ctc_span_posteriors(ph_l, sh_l, gh_l, hi["t0"], hi["t1"], tokenizer.vocab)
            slots_data.append({
                "bucket": bkt,
                "expected_rule": ctx["expected_rule"],
                "sample_id": r.get("sample_id", ""),
                "hyp_info": hi,
                "post": post,
            })
    return slots_data


def score_clean_meem_slot_signals(
    slots_data: list[dict],
    use_calibrated_cues: bool = False,
    rk_thresh: float = 0.06,
    mk_thresh: float = 0.08,
) -> dict:
    target_bkts = {"izhar_clean", "canonical_ikhfa_shafawi", "canonical_idgham_shafawi"}
    counts = {b: {"clips": len({x["sample_id"] for x in slots_data if x["bucket"] == b}), "slots": 0, "passed": 0} for b in target_bkts}
    for s in slots_data:
        p_real, p_gh, _, _, _ = decode_pure_ctc_prediction(
            s["hyp_info"], s["post"], use_calibrated_cues=use_calibrated_cues, rk_thresh=rk_thresh, mk_thresh=mk_thresh
        )
        dec = decide_tajweed_assessment(s["expected_rule"], p_real, p_gh)
        b = s["bucket"]
        counts[b]["slots"] += 1
        counts[b]["passed"] += int(bool(dec["pred_overall_is_correct"]))
    for b in counts:
        sl = counts[b]["slots"]
        ps = counts[b]["passed"]
        counts[b]["pass_rate"] = round(ps / max(1, sl), 4)
    return counts


@torch.no_grad()
def evaluate_natural_clean_meem_slots(
    model,
    fe,
    tokenizer,
    nat_records: list[dict],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    use_calibrated_cues: bool = False,
    rk_thresh: float = 0.06,
    mk_thresh: float = 0.08,
) -> dict:
    slots_data = extract_clean_meem_slot_signals(model, fe, tokenizer, nat_records, device=device, dtype=dtype)
    return score_clean_meem_slot_signals(slots_data, use_calibrated_cues=use_calibrated_cues, rk_thresh=rk_thresh, mk_thresh=mk_thresh)


@torch.no_grad()
def evaluate_5_manual_voices_pure_ctc(
    model,
    fe,
    tokenizer,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    rk_thresh: float = 0.06,
    mk_thresh: float = 0.08,
) -> dict:
    """Evaluate all 5 real manual voice clips with zero extra heads (incl. greedy decode & 7-hyp scores)."""
    model.eval()
    id_to_ph = tokenizer.id_to_vocab["phonemes"]
    manual_dir = Path(r"C:\Users\OMAR\Downloads\mim-sakinah-rules")
    cases = [
        ("idgham-h-g-2-10-0-3.wav",   "فِى قُلُوبِهِم مَّرَضٌۭ",  "idgham_shafawi", "concealed_meem", "full_sustained"),
        ("idgham-h-ng-2-10-0-3.wav",  "فِى قُلُوبِهِم مَّرَضٌۭ",  "idgham_shafawi", "concealed_meem", "none/insufficient"),
        ("ikhfa-h-ng-13-24-0-3.wav",  "سَلَـٰمٌ عَلَيْكُم بِمَا", "ikhfa_shafawi",  "concealed_meem", "none/insufficient"),
        ("izhar-h-g-1-2-0-2.wav",     "ٱلْحَمْدُ لِلَّهِ",        "izhar_shafawi",  "concealed_meem", "full_sustained"),
        ("izhar-h-ng-1-2-0-2.wav",    "ٱلْحَمْدُ لِلَّهِ",        "izhar_shafawi",  "concealed_meem", "none/insufficient"),
    ]
    ma = MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4, madd_aared_len=4, meem_mokhfah="ikhfaa")

    def gh_ok(pred_g: str, exp_g: str) -> bool:
        return (pred_g == exp_g) if exp_g == "full_sustained" else (pred_g in ("none_intrinsic", "insufficient_short"))

    results = []
    raw_solved = 0
    cal_solved = 0
    for fname, uthmani, exp_rule, exp_real, exp_gh in cases:
        wave, _ = librosa_load(str(manual_dir / fname), sr=16000, mono=True)
        feats = fe([wave], sampling_rate=16000, return_tensors="pt")
        in_f = feats["input_features"].to(device=device, dtype=dtype)
        attn_m = feats["attention_mask"].to(device=device, dtype=torch.long)
        vl = _extract_valid_ctc_lengths(model, attn_m)[0]
        out = model(input_features=in_f, attention_mask=attn_m, return_dict=True)
        ph_l = out.logits["phonemes"][0, :vl].float().cpu()
        sh_l = out.logits["shidda_or_rakhawa"][0, :vl].float().cpu()
        gh_l = out.logits["ghonna"][0, :vl].float().cpu()
        lp_2d = F.log_softmax(ph_l, dim=-1)
        greedy_str = phonemes_level_greedy_decode(torch.softmax(ph_l.unsqueeze(0), dim=-1), id_to_ph)[0].text

        ph_script = quran_phonetizer(uthmani, ma, remove_spaces=True).phonemes
        ctxs = extract_meem_sakinah_contexts(uthmani)
        meem_slots = []
        i = 0
        while i < len(ph_script):
            if ph_script[i : i + 4] == "مممم":
                meem_slots.append((i, 4)); i += 4
            elif ph_script[i : i + 3] == "۾۾۾":
                meem_slots.append((i, 3)); i += 3
            elif ph_script[i] == "م":
                if i + 1 < len(ph_script) and ph_script[i + 1] in {"َ", "ُ", "ِ"}:
                    i += 1
                else:
                    meem_slots.append((i, 1)); i += 1
            else:
                i += 1
        m_off, tok_len = meem_slots[0]
        hi = align_7_hypotheses(lp_2d, ph_script, m_off, tok_len, tokenizer.vocab["phonemes"])
        post = extract_pure_ctc_span_posteriors(ph_l, sh_l, gh_l, hi["t0"], hi["t1"], tokenizer.vocab)

        rr, rg, rc, gc, _ = decode_pure_ctc_prediction(hi, post, use_calibrated_cues=False)
        cr, cg, crc, cgc, cnotes = decode_pure_ctc_prediction(
            hi, post, use_calibrated_cues=True, rk_thresh=rk_thresh, mk_thresh=mk_thresh
        )
        ok_r = (rr == exp_real) and gh_ok(rg, exp_gh)
        ok_c = (cr == exp_real) and gh_ok(cg, exp_gh)
        raw_solved += int(ok_r)
        cal_solved += int(ok_c)

        dec_r = decide_tajweed_assessment(ctxs[0]["expected_rule"], rr, rg)
        dec_c = decide_tajweed_assessment(ctxs[0]["expected_rule"], cr, cg)
        results.append({
            "file": fname,
            "expected": {"rule": exp_rule, "realization": exp_real, "ghunnah": exp_gh},
            "greedy_phonemes": greedy_str,
            "span_sec": [round(hi["t0"] * 0.04, 2), round(hi["t1"] * 0.04, 2)],
            "rel_ratio": round(hi["rel_ratio"], 2),
            "best_hyp": hi["best_hyp"],
            "hyp_scores": {k: round(v, 2) for k, v in hi["hyp_scores"].items()},
            "posteriors": {k: round(v, 4) for k, v in post.items()},
            "strict_raw_ctc": {"realization": rr, "ghunnah": rg, "r_conf": rc, "g_conf": gc, "error_type": dec_r["pred_error_type"], "match": ok_r},
            "calibrated_pure_ctc": {"realization": cr, "ghunnah": cg, "r_conf": crc, "g_conf": cgc, "error_type": dec_c["pred_error_type"], "cues": cnotes, "match": ok_c},
        })
    return {"raw_solved": raw_solved, "calibrated_solved": cal_solved, "total": 5, "cases": results}
