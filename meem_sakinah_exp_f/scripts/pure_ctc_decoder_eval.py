"""
Post-hoc lightweight decoder on top of the 11 standard CTC heads of exp_f_ctc_only.
NOT a model head: it is a small logistic-regression on CTC-derived features (hypothesis scores,
Sifat posteriors, span length). Fit ONLY on syn_val + nat_val; evaluated on syn_test + nat_test.
The 5 manual recordings are never used for fitting or threshold selection.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from librosa.core import load as librosa_load
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from transformers import AutoFeatureExtractor

V2_DIR = Path(r"E:\Muaalem_Tajweed_Dataset\comprehensive_meem_v2")
sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, str(V2_DIR / "training"))
sys.path.insert(0, str(V2_DIR / "scripts"))

from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
from quran_transcript import MoshafAttributes, quran_phonetizer
from dataset_loader import load_v2_training_data
from eval_engine import _extract_valid_ctc_lengths, decide_tajweed_assessment, evaluate_natural_benchmark
from quran_meem_context import extract_meem_sakinah_contexts
from target_utils import GHUNNAH_LABELS, REALIZATION_LABELS
from train_pure_ctc import build_pure_ctc_model, load_pure_checkpoint
from eval_pure_ctc import (
    HYPOTHESES_7,
    align_7_hypotheses,
    extract_clean_meem_slot_signals,
    extract_pure_ctc_signals,
    extract_pure_ctc_span_posteriors,
    score_clean_meem_slot_signals,
    score_extracted_signals,
)

CACHE = V2_DIR / "cache" / "exp_f_signals.pkl"
REAL_ID = {k: i for i, k in enumerate(REALIZATION_LABELS)}
GH_ID = {k: i for i, k in enumerate(GHUNNAH_LABELS)}
FLOOR = -40.0


def featurize(hyp_info: dict, post: dict) -> np.ndarray:
    sc = hyp_info["hyp_scores"]
    arr = np.array([sc.get(h, FLOOR) for h in HYPOTHESES_7], dtype=np.float64)
    arr = np.clip(arr, FLOOR, 0.0)
    rel = arr - arr.max()
    lse = lambda x: float(np.log(np.exp(x - np.max(x)).sum()) + np.max(x))
    g_clear = arr[0]
    g_conc = lse(arr[1:4])
    g_merg = lse(arr[4:7])
    grp = np.array([g_clear, g_conc, g_merg])
    grp = grp - grp.max()
    span = hyp_info["t1"] - hyp_info["t0"]
    extra = [
        hyp_info["rel_ratio"], span, np.log1p(span),
        post["mk_w"], post["m_w"], post["rk_w"], post["bw_w"], post["gh_no_w"], post["gh_yes_w"],
        post["rk_max"], post["mk_max"],
    ]
    return np.concatenate([rel, grp, np.array(extra)])


def extract_manual(model, fe, tok, device, dtype):
    manual_dir = Path(r"C:\Users\OMAR\Downloads\mim-sakinah-rules")
    cases = [
        ("idgham-h-g-2-10-0-3.wav", "فِى قُلُوبِهِم مَّرَضٌۭ", "full_sustained"),
        ("idgham-h-ng-2-10-0-3.wav", "فِى قُلُوبِهِم مَّرَضٌۭ", "none/insufficient"),
        ("ikhfa-h-ng-13-24-0-3.wav", "سَلَـٰمٌ عَلَيْكُم بِمَا", "none/insufficient"),
        ("izhar-h-g-1-2-0-2.wav", "ٱلْحَمْدُ لِلَّهِ", "full_sustained"),
        ("izhar-h-ng-1-2-0-2.wav", "ٱلْحَمْدُ لِلَّهِ", "none/insufficient"),
    ]
    ma = MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4, madd_aared_len=4, meem_mokhfah="ikhfaa")
    out = []
    for fname, uthmani, exp_gh in cases:
        wave, _ = librosa_load(str(manual_dir / fname), sr=16000, mono=True)
        feats = fe([wave], sampling_rate=16000, return_tensors="pt")
        in_f = feats["input_features"].to(device=device, dtype=dtype)
        attn_m = feats["attention_mask"].to(device=device, dtype=torch.long)
        vl = _extract_valid_ctc_lengths(model, attn_m)[0]
        with torch.no_grad():
            o = model(input_features=in_f, attention_mask=attn_m, return_dict=True)
        ph_l = o.logits["phonemes"][0, :vl].float().cpu()
        sh_l = o.logits["shidda_or_rakhawa"][0, :vl].float().cpu()
        gh_l = o.logits["ghonna"][0, :vl].float().cpu()
        lp = F.log_softmax(ph_l, dim=-1)
        ph_script = quran_phonetizer(uthmani, ma, remove_spaces=True).phonemes
        ctxs = extract_meem_sakinah_contexts(uthmani)
        slots, i = [], 0
        while i < len(ph_script):
            if ph_script[i:i + 4] == "مممم":
                slots.append((i, 4)); i += 4
            elif ph_script[i:i + 3] == "۾۾۾":
                slots.append((i, 3)); i += 3
            elif ph_script[i] == "م":
                if i + 1 < len(ph_script) and ph_script[i + 1] in {"َ", "ُ", "ِ"}:
                    i += 1
                else:
                    slots.append((i, 1)); i += 1
            else:
                i += 1
        m_off, tl = slots[0]
        hi = align_7_hypotheses(lp, ph_script, m_off, tl, tok.vocab["phonemes"])
        post = extract_pure_ctc_span_posteriors(ph_l, sh_l, gh_l, hi["t0"], hi["t1"], tok.vocab)
        out.append({"file": fname, "expected_rule": ctxs[0]["expected_rule"], "exp_gh": exp_gh, "hyp_info": hi, "post": post})
    return out


def main() -> None:
    cfg = json.loads((V2_DIR / "configs" / "exp_f_ctc_only_config.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    fe = AutoFeatureExtractor.from_pretrained(cfg["base_model_snapshot"])
    tok = MultiLevelTokenizer(cfg["base_model_snapshot"])
    data = load_v2_training_data(cfg)

    if CACHE.exists():
        sig = pickle.loads(CACHE.read_bytes())
        print("Loaded cached signals", flush=True)
    else:
        model = build_pure_ctc_model(cfg, device=device)
        load_pure_checkpoint(model, V2_DIR / "adapters/exp_f_ctc_only/best_lora", V2_DIR / "checkpoints/exp_f_ctc_only/best_ctc_heads.pt", device)
        model.eval()
        sig = {
            "syn_val": extract_pure_ctc_signals(model, fe, tok, data["syn_val"], device=device, dtype=dtype, batch_size=4),
            "syn_test": extract_pure_ctc_signals(model, fe, tok, data["syn_test"], device=device, dtype=dtype, batch_size=4),
            "nat_val_slots": extract_clean_meem_slot_signals(model, fe, tok, data["nat_val"], device=device, dtype=dtype),
            "nat_test_slots": extract_clean_meem_slot_signals(model, fe, tok, data["nat_test"], device=device, dtype=dtype),
            "manual": extract_manual(model, fe, tok, device, dtype),
        }
        CACHE.write_bytes(pickle.dumps(sig))
        print("Extracted + cached signals", flush=True)

    # ---- Build training set: syn_val + nat_val clean slots (labels from bucket) ----
    X, yr, yg = [], [], []
    for it in sig["syn_val"]:
        X.append(featurize(it["hyp_info"], it["post"]))
        yr.append(REAL_ID[it["rec"]["actual_realization"]])
        yg.append(GH_ID[it["rec"]["acoustic_ghunnah"]])
    bucket_lbl = {"izhar_clean": ("clear_meem", "none_intrinsic"), "canonical_ikhfa_shafawi": ("concealed_meem", "full_sustained"), "canonical_idgham_shafawi": ("merged_meem", "full_sustained")}
    for s in sig["nat_val_slots"]:
        X.append(featurize(s["hyp_info"], s["post"]))
        r_, g_ = bucket_lbl[s["bucket"]]
        yr.append(REAL_ID[r_]); yg.append(GH_ID[g_])
    X, yr, yg = np.array(X), np.array(yr), np.array(yg)
    print(f"Decoder training rows (val only): {len(X)}", flush=True)

    best = {}
    for name, y in (("real", yr), ("gh", yg)):
        bestC, bestAcc = None, -1
        for C in (0.03, 0.1, 0.3, 1.0, 3.0):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
            pred = cross_val_predict(pipe, X, y, cv=5)
            acc = float((pred == y).mean())
            if acc > bestAcc:
                bestAcc, bestC = acc, C
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=bestC, max_iter=2000, class_weight="balanced")).fit(X, y)
        best[name] = pipe
        print(f"  {name}: best C={bestC} CV acc={bestAcc:.4f}", flush=True)

    def predict(hyp_info, post):
        f = featurize(hyp_info, post)[None]
        pr = best["real"].predict_proba(f)[0]
        pg = best["gh"].predict_proba(f)[0]
        return REALIZATION_LABELS[int(pr.argmax())], GHUNNAH_LABELS[int(pg.argmax())], float(pr.max()), float(pg.max())

    def with_override(items, key_rec=False):
        res = []
        for it in items:
            o = predict(it["hyp_info"], it["post"])
            new = dict(it)
            new["hyp_info"] = {**it["hyp_info"], "override": o}
            res.append(new)
        return res

    # ---- Evaluate on syn_test ----
    strict = score_extracted_signals(sig["syn_test"], "strict_raw", use_calibrated_cues=False)
    dec = score_extracted_signals(with_override(sig["syn_test"]), "post_hoc_decoder", use_calibrated_cues=False)
    rows_s = strict.pop("rows"); rows_d = dec.pop("rows")
    for nm, r in (("Strict raw best-hyp", strict), ("Post-hoc decoder", dec)):
        print(f"609 test | {nm:20s}: RealF1={r['realization_metrics']['macro_f1']:.4f} GhF1={r['ghunnah_metrics']['macro_f1']:.4f} OvAcc={r['overall_acc']:.4f} ErrF1={r['error_detection']['f1']:.4f} FPR={r['error_detection']['fpr']:.4f} FNR={r['error_detection']['fnr']:.4f}", flush=True)
    print("  decoder Realization CM:", dec["realization_metrics"]["confusion_matrix"], flush=True)
    print("  decoder Ghunnah CM    :", dec["ghunnah_metrics"]["confusion_matrix"], flush=True)
    print("  decoder six substitutions:", dec["six_substitutions"], flush=True)

    # ---- Natural clean slots ----
    def override_slots(slots):
        out = []
        for s in slots:
            o = predict(s["hyp_info"], s["post"])
            n = dict(s); n["hyp_info"] = {**s["hyp_info"], "override": o}
            out.append(n)
        return out
    cl_raw = score_clean_meem_slot_signals(sig["nat_test_slots"])
    cl_dec = score_clean_meem_slot_signals(override_slots(sig["nat_test_slots"]))
    for b in ("izhar_clean", "canonical_ikhfa_shafawi", "canonical_idgham_shafawi"):
        print(f"nat_test clean {b:26s}: raw {cl_raw[b]['passed']}/{cl_raw[b]['slots']} | decoder {cl_dec[b]['passed']}/{cl_dec[b]['slots']}", flush=True)

    # ---- Manual 5 (held out) ----
    solved = 0
    man_rows = []
    for m in sig["manual"]:
        pr, pg, rc, gc = predict(m["hyp_info"], m["post"])
        dec_ = decide_tajweed_assessment(m["expected_rule"], pr, pg)
        ok_gh = (pg == "full_sustained") if m["exp_gh"] == "full_sustained" else (pg in ("none_intrinsic", "insufficient_short"))
        ok = (pr == "concealed_meem") and ok_gh
        solved += int(ok)
        man_rows.append({"file": m["file"], "pred_realization": pr, "pred_ghunnah": pg, "conf": [round(rc, 3), round(gc, 3)], "error_type": dec_["pred_error_type"], "match": ok})
        print(f"  MANUAL {m['file']}: {pr} / {pg} ({rc:.2f}/{gc:.2f}) -> {dec_['pred_error_type']} | match={ok}", flush=True)
    print(f"MANUAL (held-out, never used for fitting): {solved}/5", flush=True)

    out = {"extra_heads": 0, "decoder": "logistic regression on 11-head CTC features, fit on syn_val+nat_val only",
           "syn_test_strict": strict, "syn_test_decoder": dec, "nat_test_clean_raw": cl_raw, "nat_test_clean_decoder": cl_dec,
           "manual": {"solved": solved, "cases": man_rows}}
    (V2_DIR / "evaluation" / "exp_f_decoder_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved evaluation/exp_f_decoder_eval.json", flush=True)


if __name__ == "__main__":
    main()
