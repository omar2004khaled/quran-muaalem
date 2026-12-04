"""Phase 7: Comprehensive Baseline vs. Fine-Tuned Evaluation across all 12 required dimensions."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoFeatureExtractor

sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
from dataset_utils import load_finetuned_for_eval, load_muaalem_base_model, load_stage3_records
from eval_utils import (
    SIFA_LEVELS,
    align_chunks_map,
    run_inference_on_records,
    strip_short_vowels,
    summarize_natural_eval,
    summarize_synthetic_eval,
)
from quran_muaalem.inference import chunck_phonemes

ROOT = Path(r"E:\Muaalem_Tajweed_Dataset\stage3_training")
DEFAULT_CFG = ROOT / "configs" / "stage3_training_config.json"

CAT_COLS = ["izhar_m", "meem_ikhfa_۾", "noon_ikhfa_ں", "geminated_meem_مم", "glide_وو_يي", "other", "deleted"]


def slice_metrics(rows: list[dict]) -> dict:
    """Compute strict + broad precision/recall/F1, FPR, pair consistency, PER for any subgroup."""
    if not rows:
        return {"n_samples": 0}
    cor = [x for x in rows if x["label"] == "Correct"]
    inc = [x for x in rows if x["label"] == "Incorrect"]
    tp_s = sum(1 for x in inc if x["is_strict_concealed"])
    fn_s = len(inc) - tp_s
    fp_b = sum(1 for x in cor if not x["is_plain_izhar"])
    tp_b = sum(1 for x in inc if not x["is_plain_izhar"])
    fn_b = len(inc) - tp_b

    def _prf(tp, fp, fn):
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    by_pid = defaultdict(list)
    for x in rows:
        by_pid[x["pair_id"]].append(x)
    comp = [v for v in by_pid.values() if len(v) == 2]
    return {
        "n_samples": len(rows),
        "n_pairs": len(comp),
        "n_correct": len(cor),
        "n_incorrect": len(inc),
        "correct_specificity": round(1.0 - fp_b / max(1, len(cor)), 4) if cor else None,
        "correct_fpr": round(fp_b / max(1, len(cor)), 4) if cor else None,
        "strict": _prf(tp_s, fp_b, fn_s) if inc else None,
        "broad": _prf(tp_b, fp_b, fn_b) if inc else None,
        "pair_strict_consistency": round(sum(1 for g in comp if all(i["strict_ok"] for i in g)) / len(comp), 4) if comp else None,
        "pair_broad_consistency": round(sum(1 for g in comp if all(i["broad_ok"] for i in g)) / len(comp), 4) if comp else None,
        "mean_per": round(sum(x["phoneme_per"] for x in rows) / len(rows), 4),
    }


def duration_bin(dur: float) -> str:
    if dur < 5.0:
        return "<5s"
    if dur < 12.0:
        return "5-12s"
    if dur <= 20.0:
        return "12-20s"
    return ">20s"


def detailed_synthetic_report(summary: dict) -> dict:
    """Compute confusion matrices + breakdowns by sample_type, next_letter, prev_vowel, reader, duration."""
    rows = summary["rows"]
    cm_binary = {
        "Correct": {
            "pred_izhar_m_between": sum(1 for x in rows if x["label"] == "Correct" and x["is_plain_izhar"]),
            "pred_non_izhar_error_flag": sum(1 for x in rows if x["label"] == "Correct" and not x["is_plain_izhar"]),
        },
        "Incorrect": {
            "pred_strict_meem_ikhfa_rikhw": sum(1 for x in rows if x["label"] == "Incorrect" and x["is_strict_concealed"]),
            "pred_other_non_izhar_shift": sum(1 for x in rows if x["label"] == "Incorrect" and (not x["is_strict_concealed"]) and (not x["is_plain_izhar"])),
            "pred_izhar_false_negative": sum(1 for x in rows if x["label"] == "Incorrect" and x["is_plain_izhar"]),
        },
    }
    cm_multiclass = {}
    for lbl in ("Correct", "Incorrect"):
        cnt = Counter(x["pred_category"] for x in rows if x["label"] == lbl)
        cm_multiclass[lbl] = {c: cnt.get(c, 0) for c in CAT_COLS}

    shidda_dist = {
        lbl: dict(Counter(x["pred_shidda"] for x in rows if x["label"] == lbl))
        for lbl in ("Correct", "Incorrect")
    }

    by_sample_type = {st: slice_metrics([x for x in rows if x["sample_type"] == st]) for st in ("word_level", "phrase_level", "ayah_level")}
    by_next_letter = {nl: slice_metrics([x for x in rows if x["next_letter"] == nl]) for nl in sorted({x["next_letter"] for x in rows})}
    by_prev_vowel = {pv: slice_metrics([x for x in rows if x["prev_vowel"] == pv]) for pv in sorted({x["prev_vowel"] for x in rows})}
    by_reader_moshaf = {}
    for (rid, mid) in sorted({(x["reader_id"], x["moshaf_id"]) for x in rows}):
        by_reader_moshaf[f"reader={rid}_moshaf={mid}"] = slice_metrics([x for x in rows if x["reader_id"] == rid and x["moshaf_id"] == mid])
    by_duration = {db: slice_metrics([x for x in rows if duration_bin(x["duration"]) == db]) for db in ["<5s", "5-12s", "12-20s", ">20s"] if any(duration_bin(x["duration"]) == db for x in rows)}

    out = dict(summary)
    out.pop("rows", None)
    out.update(
        {
            "confusion_matrix_binary": cm_binary,
            "confusion_matrix_multiclass": cm_multiclass,
            "target_shidda_distribution": shidda_dist,
            "by_sample_type": by_sample_type,
            "by_next_letter": by_next_letter,
            "by_prev_vowel": by_prev_vowel,
            "by_reader_moshaf": by_reader_moshaf,
            "by_duration_bin": by_duration,
        }
    )
    return out


def natural_extra_checks(nat_out: list[dict], tokenizer) -> dict:
    """Detailed natural check on Canonical Ikhfa Shafawi, Izhar by prev_vowel, and duration bins."""
    izhar_by_vowel = defaultdict(lambda: {"targets": 0, "preserved": 0, "flagged_concealed": 0})
    canon_ikhfa_detail = {"targets": 0, "preserved_strict": 0, "flagged_izhar": 0, "shifted_noon": 0, "other": 0}
    dur_per = defaultdict(lambda: {"clips": 0, "edits": 0, "ref_len": 0})

    for item in nat_out:
        r = item["record"]
        bkt = r["bucket"]
        ref_ph = r["target_phonemes"]
        ref_chunks = chunck_phonemes(ref_ph)
        pred_chunks = item["pred_chunks"]
        ops = align_chunks_map(ref_chunks, pred_chunks)
        ops_by_ri = {ri: pi for _, ri, pi in ops if ri is not None}
        ref_sifat = r["target_sifat"]
        pred_sifat = item["pred_sifat"]

        # Duration bin PER
        db = duration_bin(float(r["duration"]))
        dur_per[db]["clips"] += 1
        # count char edits via pred vs ref
        from eval_utils import levenshtein_distance
        dur_per[db]["edits"] += levenshtein_distance(ref_ph, item["pred_phonemes"])
        dur_per[db]["ref_len"] += len(ref_ph)

        if bkt == "canonical_ikhfa_shafawi":
            for ci, rc in enumerate(ref_chunks):
                if set(strip_short_vowels(rc)) == {"۾"}:
                    canon_ikhfa_detail["targets"] += 1
                    pi = ops_by_ri.get(ci)
                    pc_b = strip_short_vowels(pred_chunks[pi]) if (pi is not None and pi < len(pred_chunks)) else "<del>"
                    psh = pred_sifat[pi].shidda_or_rakhawa.text if (pi is not None and pi < len(pred_sifat) and pred_sifat[pi].shidda_or_rakhawa) else "[PAD]"
                    if set(pc_b) == {"۾"} and psh in ("rikhw", "[PAD]"):
                        canon_ikhfa_detail["preserved_strict"] += 1
                    elif pc_b == "م":
                        canon_ikhfa_detail["flagged_izhar"] += 1
                    elif "ں" in pc_b:
                        canon_ikhfa_detail["shifted_noon"] += 1
                    else:
                        canon_ikhfa_detail["other"] += 1
        elif bkt == "izhar_clean":
            sub = r["subtype"]
            for ci, rc in enumerate(ref_chunks):
                rs = ref_sifat[ci] if ci < len(ref_sifat) else None
                if rc == "م" and rs and rs["shidda_or_rakhawa"] == "between":
                    izhar_by_vowel[sub]["targets"] += 1
                    pi = ops_by_ri.get(ci)
                    pc_b = strip_short_vowels(pred_chunks[pi]) if (pi is not None and pi < len(pred_chunks)) else "<del>"
                    psh = pred_sifat[pi].shidda_or_rakhawa.text if (pi is not None and pi < len(pred_sifat) and pred_sifat[pi].shidda_or_rakhawa) else "[PAD]"
                    if pc_b == "م" and psh in ("between", "[PAD]"):
                        izhar_by_vowel[sub]["preserved"] += 1
                    else:
                        izhar_by_vowel[sub]["flagged_concealed"] += 1

    iz_fmt = {
        k: {**v, "specificity": round(v["preserved"] / max(1, v["targets"]), 4)}
        for k, v in sorted(izhar_by_vowel.items())
    }
    dur_fmt = {
        k: {"clips": v["clips"], "per": round(v["edits"] / max(1, v["ref_len"]), 4)}
        for k, v in sorted(dur_per.items())
    }
    return {
        "canonical_ikhfa_shafawi_detail": canon_ikhfa_detail,
        "natural_izhar_by_subtype": iz_fmt,
        "natural_per_by_duration": dur_fmt,
    }


def evaluate_one_model(
    model,
    model_tag: str,
    fe,
    tokenizer,
    data: dict,
    device: torch.device,
    dtype: torch.dtype,
    all_pred_rows: list[dict],
) -> dict:
    id_to_shidda = tokenizer.sifat_to_en_vocab["shidda_or_rakhawa"]
    out = {}
    for split_key in ("syn_test", "syn_val"):
        print(f"[Eval:{model_tag}] Running inference on {split_key} ({len(data[split_key])} samples)...", flush=True)
        raw_out = run_inference_on_records(model, fe, tokenizer, data[split_key], device=device, dtype=dtype, batch_size=4)
        summ = summarize_synthetic_eval(raw_out, id_to_shidda)
        for r in summ["rows"]:
            all_pred_rows.append({"model": model_tag, "dataset": split_key, **r})
        out[split_key] = detailed_synthetic_report(summ)

    print(f"[Eval:{model_tag}] Running inference on nat_eval ({len(data['nat_eval'])} natural clips)...", flush=True)
    nat_raw = run_inference_on_records(model, fe, tokenizer, data["nat_eval"], device=device, dtype=dtype, batch_size=4)
    nat_summ = summarize_natural_eval(nat_raw, tokenizer)
    nat_summ.pop("clips", None)
    nat_summ.update(natural_extra_checks(nat_raw, tokenizer))
    out["nat_eval"] = nat_summ

    # Also compute ALL unseen reciter pairs check if different from syn_test
    if len(data.get("syn_ext_test", [])) > len(data["syn_test"]):
        ext_raw = run_inference_on_records(model, fe, tokenizer, data["syn_ext_test"], device=device, dtype=dtype, batch_size=4)
        ext_summ = summarize_synthetic_eval(ext_raw, id_to_shidda)
        out["syn_ext_test"] = detailed_synthetic_report(ext_summ)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "adapters" / "best_lora")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    fe = AutoFeatureExtractor.from_pretrained(cfg["base_model_snapshot"])
    tokenizer = MultiLevelTokenizer(cfg["base_model_snapshot"])
    data = load_stage3_records(cfg)

    all_pred_rows: list[dict] = []

    print("=== 1. EVALUATING PRETRAINED BASELINE (obadx/muaalem-model-v3_2) ===", flush=True)
    base_model = load_muaalem_base_model(cfg, device=device)
    base_model.eval()
    baseline_res = evaluate_one_model(base_model, "baseline_v3_2", fe, tokenizer, data, device, dtype, all_pred_rows)
    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"=== 2. EVALUATING FINE-TUNED MODEL ({args.adapter_dir}) ===", flush=True)
    ft_model = load_finetuned_for_eval(cfg, args.adapter_dir, device=device)
    ft_res = evaluate_one_model(ft_model, "finetuned_best_lora", fe, tokenizer, data, device, dtype, all_pred_rows)

    eval_dir = Path(cfg["paths"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    full_json = {
        "adapter_dir": str(args.adapter_dir),
        "baseline_v3_2": baseline_res,
        "finetuned_best_lora": ft_res,
    }
    (eval_dir / "stage3_eval_results.json").write_text(json.dumps(full_json, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(eval_dir / "stage3_eval_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_pred_rows[0].keys()))
        w.writeheader()
        w.writerows(all_pred_rows)

    # Concise comparison print
    for ds in ("syn_test", "syn_val"):
        b = baseline_res[ds]
        t = ft_res[ds]
        print(
            f"\n[{ds}] BASE vs FINETUNED:\n"
            f"  Strict Rec={b['incorrect_strict_recall']:.4f}->{t['incorrect_strict_recall']:.4f}, "
            f"Strict Prec={b['incorrect_strict_precision']:.4f}->{t['incorrect_strict_precision']:.4f}, "
            f"Strict F1={b['incorrect_strict_f1']:.4f}->{t['incorrect_strict_f1']:.4f}\n"
            f"  Broad  Rec={b['broad_detection']['recall']:.4f}->{t['broad_detection']['recall']:.4f}, "
            f"Broad  F1={b['broad_detection']['f1']:.4f}->{t['broad_detection']['f1']:.4f}, "
            f"Correct FPR={b['correct_izhar_fpr']:.4f}->{t['correct_izhar_fpr']:.4f}\n"
            f"  PER={b['phoneme_per']:.4f}->{t['phoneme_per']:.4f}, ctx_PER={b['context_per']:.4f}->{t['context_per']:.4f}, "
            f"Pair Strict={b['pair_strict_consistency']:.4f}->{t['pair_strict_consistency']:.4f}",
            flush=True,
        )
    bn, tn = baseline_res["nat_eval"], ft_res["nat_eval"]
    print(
        f"\n[nat_eval 500 unseen-reciter/unseen-Ayah clips] BASE vs FINETUNED:\n"
        f"  PER={bn['overall_per']:.4f}->{tn['overall_per']:.4f}, macro_Sifat={bn['macro_sifa_accuracy']:.4f}->{tn['macro_sifa_accuracy']:.4f}\n"
        f"  Izhar Spec={bn['buckets']['izhar_clean']['preservation_rate']}->{tn['buckets']['izhar_clean']['preservation_rate']}, "
        f"Canon Ikhfa={bn['buckets']['canonical_ikhfa_shafawi']['preservation_rate']}->{tn['buckets']['canonical_ikhfa_shafawi']['preservation_rate']}, "
        f"Noon={bn['buckets']['noon_ikhfa_haqiqi']['preservation_rate']}->{tn['buckets']['noon_ikhfa_haqiqi']['preservation_rate']}, "
        f"Idgham/Iqlab={bn['buckets']['idgham_and_iqlab']['preservation_rate']}->{tn['buckets']['idgham_and_iqlab']['preservation_rate']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
