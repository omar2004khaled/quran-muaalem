"""Shared evaluation, decoding, chunk-alignment, and metric computation for Stage 3."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, r"D:\quran-muaalem\src")

from quran_transcript import QuranPhoneticScriptOutput, SifaOutput
from quran_muaalem.decode import multilevel_greedy_decode, phonemes_level_greedy_decode
from quran_muaalem.inference import chunck_phonemes, format_sifat
from quran_muaalem.modeling.vocab import SIFAT_ATTR_TO_ARABIC

SIFA_LEVELS = [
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


def levenshtein_distance(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i, ca in enumerate(seq_a, start=1):
        cur = [i]
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def align_chunks_map(ref_chunks: list[str], pred_chunks: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Align ref_chunks and pred_chunks cleanly using base character similarity + exact equality."""
    n, m = len(ref_chunks), len(pred_chunks)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "I"
    for i in range(1, n + 1):
        rc = ref_chunks[i - 1]
        for j in range(1, m + 1):
            pc = pred_chunks[j - 1]
            if rc == pc:
                sub_cost = 0.0
            elif rc[0] == pc[0]:
                sub_cost = 0.4
            elif (rc[0] in {"م", "۾"} and pc[0] in {"م", "۾", "ں", "ن"}):
                sub_cost = 0.6
            else:
                sub_cost = 1.0
            opts = [
                (dp[i - 1][j - 1] + sub_cost, "M" if rc == pc else "S"),
                (dp[i - 1][j] + 1.0, "D"),
                (dp[i][j - 1] + 1.0, "I"),
            ]
            dp[i][j], back[i][j] = min(opts, key=lambda x: x[0])

    i, j = n, m
    ops = []
    while i > 0 or j > 0:
        op = back[i][j]
        if op in ("M", "S"):
            ops.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "D":
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    return ops[::-1]


def strip_short_vowels(chunk: str) -> str:
    return "".join(ch for ch in chunk if ch not in {"َ", "ُ", "ِ"})


def compute_frame_aligned_shidda(
    ph_probs_2d: torch.Tensor,
    shidda_probs_2d: torch.Tensor,
    id_to_phoneme: dict[int, str],
    id_to_shidda: dict[int, str],
    pred_chunks: list[str],
) -> list[str]:
    """Map each chunk in pred_chunks to its CTC phoneme frame span and pick peak non-blank shidda class."""
    seq = ph_probs_2d.argmax(dim=-1).tolist()
    t_len = len(seq)
    if t_len == 0 or not pred_chunks:
        return ["[PAD]"] * len(pred_chunks)

    # Mirror decode.py ctc_decode span emission exactly
    spans: list[tuple[int, int, int]] = []
    start = 0
    if t_len == 1 and seq[0] != 0:
        spans.append((seq[0], 0, 1))
    for idx in range(t_len - 1):
        curr = seq[idx]
        nxt = seq[idx + 1]
        if idx == t_len - 2 and curr != 0:
            if curr == nxt:
                spans.append((curr, start, idx + 2))
            else:
                spans.append((curr, start, idx + 1))
                if nxt != 0:
                    spans.append((nxt, idx + 1, idx + 2))
        elif curr != nxt and curr != 0:
            spans.append((curr, start, idx + 1))
            start = idx + 1
        elif curr == 0:
            start = idx + 1

    non_blank_ids = sorted(k for k, v in id_to_shidda.items() if k != 0 and v != "[PAD]")
    out: list[str] = []
    pos = 0
    for ch in pred_chunks:
        if pos + len(ch) > len(spans) or len(ch) == 0:
            out.append("[PAD]")
            pos += len(ch)
            continue
        chunk_spans = spans[pos : pos + len(ch)]
        pos += len(ch)
        t0 = chunk_spans[0][1]
        t1 = chunk_spans[-1][2]
        w0 = max(0, t0 - 1)
        w1 = min(t_len, t1 + 2)
        win = shidda_probs_2d[w0:w1, non_blank_ids]
        if win.numel() == 0:
            out.append("[PAD]")
            continue
        best_pos = int(win.max(dim=0).values.argmax().item())
        out.append(id_to_shidda.get(non_blank_ids[best_pos], "[PAD]"))
    return out


def extract_target_prediction(
    ref_chunks: list[str],
    target_chunk_idx: int,
    pred_chunks: list[str],
    pred_sifa_list: list[Any],
    frame_shidda: list[str] | None = None,
) -> dict:
    """Locate predicted phoneme realization & Sifat at target_chunk_idx."""
    ops = align_chunks_map(ref_chunks, pred_chunks)
    pred_idx = None
    for op, ri, pi in ops:
        if ri == target_chunk_idx:
            pred_idx = pi
            break

    # If exact deletion, check adjacent insertion right next to target_chunk_idx
    if pred_idx is None:
        for k, (op, ri, pi) in enumerate(ops):
            if ri == target_chunk_idx and op == "D":
                if k + 1 < len(ops) and ops[k + 1][0] == "I":
                    pred_idx = ops[k + 1][2]
                elif k - 1 >= 0 and ops[k - 1][0] == "I":
                    pred_idx = ops[k - 1][2]
                break

    if pred_idx is None or pred_idx >= len(pred_chunks):
        return {
            "pred_idx": None,
            "pred_chunk": "<deleted>",
            "pred_base": "<deleted>",
            "pred_shidda": "none",
            "pred_ghonna": "none",
            "is_plain_izhar": False,
            "is_strict_concealed": False,
            "category": "deleted",
        }

    p_chunk = pred_chunks[pred_idx]
    p_base = strip_short_vowels(p_chunk)
    sifa_obj = pred_sifa_list[pred_idx] if pred_idx < len(pred_sifa_list) else None
    shidda_txt = sifa_obj.shidda_or_rakhawa.text if (sifa_obj and sifa_obj.shidda_or_rakhawa) else "[PAD]"
    ghonna_txt = sifa_obj.ghonna.text if (sifa_obj and sifa_obj.ghonna) else "[PAD]"

    # If decode.py:525 emitted [PAD], fallback to frame-aligned CTC peak shidda class at this chunk's frame span
    if shidda_txt == "[PAD]" and frame_shidda is not None and pred_idx < len(frame_shidda):
        shidda_txt = frame_shidda[pred_idx]

    is_plain_izhar = (p_base == "م") and (shidda_txt == "between")
    is_strict_concealed = (len(p_base) >= 1 and set(p_base) == {"۾"}) and (shidda_txt == "rikhw")

    if is_plain_izhar:
        cat = "izhar_m"
    elif set(p_base) == {"۾"}:
        cat = "meem_ikhfa_۾"
    elif "ں" in p_base:
        cat = "noon_ikhfa_ں"
    elif p_base.count("م") >= 2:
        cat = "geminated_meem_مم"
    elif "و" in p_base or "ي" in p_base:
        cat = "glide_وو_يي"
    else:
        cat = "other"

    return {
        "pred_idx": pred_idx,
        "pred_chunk": p_chunk,
        "pred_base": p_base,
        "pred_shidda": shidda_txt,
        "pred_ghonna": ghonna_txt,
        "is_plain_izhar": is_plain_izhar,
        "is_strict_concealed": is_strict_concealed,
        "category": cat,
    }


@torch.no_grad()
def run_inference_on_records(
    model,
    feature_extractor,
    tokenizer,
    records: list[dict],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 4,
) -> list[dict]:
    """Run batch forward inference with valid-length per-item CTC decoding (no batch padding corruption)."""
    from peft import PeftModel

    was_training = model.training
    model.eval()
    base_m = model.base_model.model if isinstance(model, PeftModel) else model
    id_to_shidda = tokenizer.sifat_to_en_vocab["shidda_or_rakhawa"]
    id_to_phoneme = tokenizer.id_to_vocab["phonemes"]

    # Pre-sort by duration for minimal padding overhead during GPU forward pass, then restore original order
    indexed = sorted(enumerate(records), key=lambda x: float(x[1]["duration"]))
    out_map: dict[int, dict] = {}

    for start in range(0, len(indexed), batch_size):
        chunk_items = indexed[start : start + batch_size]
        waves = []
        refs = []
        for _, r in chunk_items:
            w, _ = sf.read(r["audio_path"], dtype="float32")
            if w.ndim == 2:
                w = w.mean(axis=1)
            waves.append(w)
            raw_sifat = [dict(s) for s in r["target_sifat"]]
            if r.get("is_synthetic") and r.get("target_chunk_idx") is not None:
                # Pass strictly canonical Izhar reference ('م', 'between') so inference never peeks at oracle Incorrect labels!
                ti = int(r["target_chunk_idx"])
                raw_sifat[ti]["phonemes"] = "م"
                raw_sifat[ti]["shidda_or_rakhawa"] = "between"
            s_objs = [SifaOutput(**s) for s in raw_sifat]
            refs.append(QuranPhoneticScriptOutput(phonemes="".join(s.phonemes for s in s_objs), sifat=s_objs, mappings=[]))

        feats = feature_extractor(waves, sampling_rate=16000, return_tensors="pt", padding=True)
        inp = feats["input_features"].to(device=device, dtype=dtype)
        mask = feats["attention_mask"].to(device=device, dtype=torch.long)
        valid_lens = base_m._get_feat_extract_output_lengths(mask.sum(-1)).to(torch.long).cpu().tolist()
        outs = model(input_features=inp, attention_mask=mask, return_dict=True)
        probs = {lvl: torch.softmax(outs.logits[lvl].float(), dim=-1).cpu() for lvl in outs.logits}

        # Decode each clip strictly on its unpadded [:vlen] frames and unpadded single-item ref_ids
        for bi, (orig_idx, rec) in enumerate(chunk_items):
            vlen = max(1, int(valid_lens[bi]))
            probs_i = {lvl: probs[lvl][bi : bi + 1, :vlen, :] for lvl in probs}
            ref_i = refs[bi]
            level_to_ref_ids_i = tokenizer.tokenize(
                [ref_i.phonemes],
                [ref_i.sifat],
                to_dict=True,
                return_tensors="pt",
                padding=False,
            )["input_ids"]

            ph_units_i = phonemes_level_greedy_decode(probs_i["phonemes"], id_to_phoneme)
            chunked_i = chunck_phonemes(ph_units_i[0].text)
            level_to_units_i = multilevel_greedy_decode(
                level_to_probs=probs_i,
                level_to_id_to_vocab=tokenizer.id_to_vocab,
                level_to_ref_ids=level_to_ref_ids_i,
                chunked_phonemes_batch=[chunked_i],
                ref_chuncked_phonemes_batch=[[s.phonemes for s in ref_i.sifat]],
                phonemes_units=ph_units_i,
            )
            sifat_i = format_sifat(level_to_units_i, [chunked_i], tokenizer)[0]
            frame_shidda_i = compute_frame_aligned_shidda(
                probs_i["phonemes"][0],
                probs_i["shidda_or_rakhawa"][0],
                id_to_phoneme,
                id_to_shidda,
                chunked_i,
            )

            out_map[orig_idx] = {
                "record": rec,
                "pred_phonemes": ph_units_i[0].text,
                "pred_chunks": chunked_i,
                "pred_sifat": sifat_i,
                "frame_shidda": frame_shidda_i,
            }

    results = [out_map[i] for i in range(len(records))]
    if was_training:
        model.train()
    return results


def summarize_synthetic_eval(infer_outputs: list[dict], id_to_shidda: dict[int, str]) -> dict:
    """Compute strict + broad detection metrics, FPR, PER, and breakdowns on synthetic records."""
    rows_eval = []
    tot_edits = 0
    tot_ref_len = 0
    ctx_edits = 0
    ctx_ref_len = 0

    for item in infer_outputs:
        r = item["record"]
        ref_canonical = r.get("crop_phonemes") or r["target_phonemes"]
        ref_target = r["target_phonemes"]
        pred_ph = item["pred_phonemes"]

        # Canonical chunks use crop_phonemes ('م' at target_chunk_idx)
        canon_chunks = chunck_phonemes(ref_canonical)
        t_idx = int(r["target_chunk_idx"])
        t_ext = extract_target_prediction(
            canon_chunks,
            t_idx,
            item["pred_chunks"],
            item["pred_sifat"],
            frame_shidda=item.get("frame_shidda"),
        )

        # Phoneme Error Rate vs realization target
        ed = levenshtein_distance(ref_target, pred_ph)
        tot_edits += ed
        tot_ref_len += len(ref_target)

        # Context PER (excluding target chunk in ref and its aligned chunk in pred)
        pred_idx = t_ext["pred_idx"]
        ref_no_t = "".join(ch for ci, ch in enumerate(canon_chunks) if ci != t_idx)
        pred_no_t = (
            "".join(ch for ci, ch in enumerate(item["pred_chunks"]) if ci != pred_idx)
            if pred_idx is not None
            else pred_ph
        )
        ctx_edits += levenshtein_distance(ref_no_t, pred_no_t)
        ctx_ref_len += len(ref_no_t)

        # Binary non-Izhar prediction: either predicted chunk is NOT 'م' or shidda is NOT 'between'
        pred_concealed_broad = not t_ext["is_plain_izhar"]
        # Strict target match
        if r["label"] == "Correct":
            strict_ok = t_ext["is_plain_izhar"]
            broad_ok = t_ext["is_plain_izhar"]
        else:
            strict_ok = t_ext["is_strict_concealed"]
            broad_ok = pred_concealed_broad

        rows_eval.append(
            {
                "pair_id": r["pair_id"],
                "sample_id": r["sample_id"],
                "label": r["label"],
                "sample_type": r["sample_type"],
                "reader_id": r["reader_id"],
                "moshaf_id": r["moshaf_id"],
                "next_letter": r["next_letter"],
                "prev_vowel": r["prev_vowel"],
                "duration": float(r["duration"]),
                "ref_target_phonemes": ref_target,
                "pred_phonemes": pred_ph,
                "pred_chunk": t_ext["pred_chunk"],
                "pred_shidda": t_ext["pred_shidda"],
                "pred_ghonna": t_ext["pred_ghonna"],
                "pred_category": t_ext["category"],
                "strict_ok": strict_ok,
                "broad_ok": broad_ok,
                "is_strict_concealed": t_ext["is_strict_concealed"],
                "is_plain_izhar": t_ext["is_plain_izhar"],
                "phoneme_per": round(ed / max(1, len(ref_target)), 4),
            }
        )

    cor = [x for x in rows_eval if x["label"] == "Correct"]
    inc = [x for x in rows_eval if x["label"] == "Incorrect"]

    # Strict: Positive = Incorrect & strictly predicts '۾...' + rikhw; Correct positive = False Positive (not plain izhar 'م'+between)
    tp_strict = sum(1 for x in inc if x["is_strict_concealed"])
    fn_strict = len(inc) - tp_strict
    fp_strict = sum(1 for x in cor if x["is_strict_concealed"])
    fp_broad = sum(1 for x in cor if not x["is_plain_izhar"])  # any non-Izhar mistake on Correct!
    tp_broad = sum(1 for x in inc if not x["is_plain_izhar"])
    fn_broad = len(inc) - tp_broad

    def _prf(tp, fp, fn):
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    by_pair = defaultdict(list)
    for x in rows_eval:
        by_pair[x["pair_id"]].append(x)
    complete_pairs = [v for v in by_pair.values() if len(v) == 2]
    pair_strict = sum(1 for grp in complete_pairs if all(g["strict_ok"] for g in grp)) / max(1, len(complete_pairs))
    pair_broad = sum(1 for grp in complete_pairs if all(g["broad_ok"] for g in grp)) / max(1, len(complete_pairs))

    # Strict F1 using fp_broad (any mistake on Correct counts as false error flag)
    strict_prf_vs_broad_fp = _prf(tp_strict, fp_broad, fn_strict)
    strict_prf_class_only = _prf(tp_strict, fp_strict, fn_strict)
    broad_prf = _prf(tp_broad, fp_broad, fn_broad)

    return {
        "n_samples": len(rows_eval),
        "n_pairs": len(complete_pairs),
        "correct_izhar_specificity": round(1.0 - fp_broad / max(1, len(cor)), 4),
        "correct_izhar_fpr": round(fp_broad / max(1, len(cor)), 4),
        "incorrect_strict_recall": strict_prf_vs_broad_fp["recall"],
        "incorrect_strict_precision": strict_prf_vs_broad_fp["precision"],
        "incorrect_strict_f1": strict_prf_vs_broad_fp["f1"],
        "strict_vs_broad_fp": strict_prf_vs_broad_fp,
        "strict_class_only": strict_prf_class_only,
        "broad_detection": broad_prf,
        "pair_strict_consistency": round(pair_strict, 4),
        "pair_broad_consistency": round(pair_broad, 4),
        "phoneme_per": round(tot_edits / max(1, tot_ref_len), 4),
        "context_per": round(ctx_edits / max(1, ctx_ref_len), 4),
        "incorrect_categories": dict(Counter(x["pred_category"] for x in inc)),
        "correct_categories": dict(Counter(x["pred_category"] for x in cor)),
        "rows": rows_eval,
    }


def summarize_natural_eval(infer_outputs: list[dict], tokenizer) -> dict:
    """Compute overall PER, Sifat accuracy, and per-bucket Tajweed preservation rates on natural audio."""
    tot_edits = 0
    tot_ref_len = 0
    sifa_correct = Counter()
    sifa_total = Counter()

    bucket_stats: dict[str, dict] = defaultdict(lambda: {"clips": 0, "edits": 0, "ref_len": 0, "targets": 0, "preserved": 0})
    per_clip_rows = []

    for item in infer_outputs:
        r = item["record"]
        bkt = r["bucket"]
        ref_ph = r["target_phonemes"]
        pred_ph = item["pred_phonemes"]
        ref_chunks = chunck_phonemes(ref_ph)
        pred_chunks = item["pred_chunks"]

        ed = levenshtein_distance(ref_ph, pred_ph)
        tot_edits += ed
        tot_ref_len += len(ref_ph)

        st = bucket_stats[bkt]
        st["clips"] += 1
        st["edits"] += ed
        st["ref_len"] += len(ref_ph)

        ops = align_chunks_map(ref_chunks, pred_chunks)
        # Sifat accuracy across aligned chunks (skip [PAD])
        ref_sifat = r["target_sifat"]
        pred_sifat = item["pred_sifat"]
        for op, ri, pi in ops:
            if ri is None or pi is None or ri >= len(ref_sifat) or pi >= len(pred_sifat):
                continue
            rs = ref_sifat[ri]
            ps = pred_sifat[pi]
            for sk in SIFA_LEVELS:
                pu = getattr(ps, sk)
                if pu is not None and pu.text != "[PAD]":
                    sifa_total[sk] += 1
                    if pu.text == rs[sk]:
                        sifa_correct[sk] += 1

        # Bucket-specific Tajweed target preservation!
        ops_by_ri = {ri: pi for op, ri, pi in ops if ri is not None}
        for ci, rc in enumerate(ref_chunks):
            rc_base = strip_short_vowels(rc)
            rs = ref_sifat[ci] if ci < len(ref_sifat) else None
            pi = ops_by_ri.get(ci)
            pc = pred_chunks[pi] if (pi is not None and pi < len(pred_chunks)) else "<deleted>"
            pc_base = strip_short_vowels(pc) if pc != "<deleted>" else pc
            psh = (
                pred_sifat[pi].shidda_or_rakhawa.text
                if (pi is not None and pi < len(pred_sifat) and pred_sifat[pi].shidda_or_rakhawa)
                else "[PAD]"
            )

            if bkt == "izhar_clean":
                # Check strict unvowelized Izhar Meem Sakinah ('م', between)
                if rc == "م" and rs and rs["shidda_or_rakhawa"] == "between":
                    st["targets"] += 1
                    if pc_base == "م" and (psh in ("between", "[PAD]")):
                        st["preserved"] += 1
            elif bkt == "canonical_ikhfa_shafawi":
                # Check canonical Ikhfa Shafawi ('۾۾۾', rikhw)
                if len(rc_base) >= 1 and set(rc_base) == {"۾"}:
                    st["targets"] += 1
                    if set(pc_base) == {"۾"} and (psh in ("rikhw", "[PAD]")):
                        st["preserved"] += 1
            elif bkt == "noon_ikhfa_haqiqi":
                if len(rc_base) >= 1 and set(rc_base) == {"ں"}:
                    st["targets"] += 1
                    if set(pc_base) == {"ں"}:
                        st["preserved"] += 1
            elif bkt == "idgham_and_iqlab":
                if (set(rc_base) == {"۾"}) or (rc_base.count("م") >= 2):
                    st["targets"] += 1
                    if set(rc_base) == {"۾"} and set(pc_base) == {"۾"}:
                        st["preserved"] += 1
                    elif rc_base.count("م") >= 2 and pc_base.count("م") >= 2:
                        st["preserved"] += 1

        per_clip_rows.append(
            {
                "replay_id": r["replay_id"],
                "bucket": bkt,
                "subtype": r["subtype"],
                "reader_id": r["reader_id"],
                "moshaf_id": r["moshaf_id"],
                "duration": r["duration"],
                "per": round(ed / max(1, len(ref_ph)), 4),
            }
        )

    sifa_acc = {sk: round(sifa_correct[sk] / max(1, sifa_total[sk]), 4) for sk in SIFA_LEVELS}
    macro_sifa_acc = round(sum(sifa_acc.values()) / len(SIFA_LEVELS), 4)
    bucket_summary = {}
    for bkt, st in sorted(bucket_stats.items()):
        bucket_summary[bkt] = {
            "clips": st["clips"],
            "per": round(st["edits"] / max(1, st["ref_len"]), 4),
            "targets": st["targets"],
            "preserved": st["preserved"],
            "preservation_rate": round(st["preserved"] / max(1, st["targets"]), 4) if st["targets"] > 0 else None,
        }

    return {
        "n_clips": len(infer_outputs),
        "overall_per": round(tot_edits / max(1, tot_ref_len), 4),
        "macro_sifa_accuracy": macro_sifa_acc,
        "per_sifa_accuracy": sifa_acc,
        "buckets": bucket_summary,
        "clips": per_clip_rows,
    }
