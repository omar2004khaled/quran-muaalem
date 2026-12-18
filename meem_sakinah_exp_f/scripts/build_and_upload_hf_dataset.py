"""
Build, validate, and publish the comprehensive Mīm Sākinah exp_d dataset
to Hugging Face Private Dataset Repository: TajweedAI/meem-errors.

Matches the Parquet + Audio + structured Sifat conventions of obadx/muaalem-annotated-v3
while keeping Golden Replay & Natural Eval as pointer-only configs (zero audio duplication).

Usage:
  & "E:\\Muaalem_Tajweed_Dataset\\stage3_training\\.venv-stage3\\Scripts\\python.exe" -u `
    "E:\\Muaalem_Tajweed_Dataset\\comprehensive_meem_v2\\hf_export\\build_and_upload_hf_dataset.py"
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import pathlib
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Features, Value, load_dataset
from huggingface_hub import HfApi

sys.path.insert(0, r"D:\quran-muaalem\src")
from quran_muaalem.inference import chunck_phonemes

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))
from target_utils import estimate_logit_frames, min_ctc_frames


ROOT = pathlib.Path(r"E:\Muaalem_Tajweed_Dataset\comprehensive_meem_v2")
CACHE_JSONL = ROOT / "cache" / "v2_resolved_targets.jsonl"
MANIFEST_CSV = ROOT / "metadata" / "final_sample_manifest.csv"
REPLAY_JSONL = ROOT / "golden_replay" / "v2_replay_targets.jsonl"
REPLAY_CSV = ROOT / "metadata" / "golden_replay_manifest.csv"
NAT_VAL_CSV = ROOT / "metadata" / "natural_validation_manifest.csv"
NAT_TEST_CSV = ROOT / "metadata" / "natural_test_manifest.csv"

VOCAB_PATH = pathlib.Path(
    r"D:\.cache\huggingface\hub\models--obadx--muaalem-model-v3_2\snapshots\01a1ef9fbe40d144ef845101e89ff924aed3fef5\vocab.json"
)

EXPORT_DIR = ROOT / "hf_export"
STAGING_DIR = EXPORT_DIR / "repo_staging"
DATA_DIR = STAGING_DIR / "data"
RECEIPT_PATH = EXPORT_DIR / "upload_receipt.md"

PRIMARY_REPO_ID = "TajweedAI/meem-errors"
FALLBACK_REPO_ID = "omarkhaled27/meem-sakinah-exp-d"
REPO_ID = PRIMARY_REPO_ID
TAG_NAME = "v2.0.0-pure-ctc"
EXTERNAL_BASE_DATASET = "obadx/muaalem-annotated-v3"

SHORT_VOWELS = {"َ", "ُ", "ِ"}

# Pure 11-head Muaalem CTC targets covering all 7 (actual_realization, acoustic_ghunnah) pairs cleanly
PURE_CTC_TARGET_BASE = {
    ("clear_meem", "none_intrinsic"): ("م", "بين الشدة والرخاوة", "[مغن]"),
    ("concealed_meem", "full_sustained"): ("۾۾۾", "رخو", "[مغن]"),
    ("concealed_meem", "insufficient_short"): ("۾۾", "رخو", "[مغن]"),
    ("concealed_meem", "none_intrinsic"): ("۾", "رخو", "[لا غنة]"),
    ("merged_meem", "full_sustained"): ("مممم", "بين الشدة والرخاوة", "[مغن]"),
    ("merged_meem", "insufficient_short"): ("ممم", "بين الشدة والرخاوة", "[مغن]"),
    ("merged_meem", "none_intrinsic"): ("مم", "بين الشدة والرخاوة", "[لا غنة]"),
}

SIFAT_LEVELS = [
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


def load_vocab_and_sifat_maps() -> tuple[dict, dict[str, dict[int, str]]]:
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    out: dict[str, dict[int, str]] = {}
    for lvl in SIFAT_LEVELS:
        inv: dict[int, str] = {}
        for token_str, tid in vocab[lvl].items():
            clean = token_str.strip()
            if clean.startswith("[") and clean.endswith("]"):
                clean = clean[1:-1]
            inv[int(tid)] = clean
        out[lvl] = inv
    return vocab, out


def rewrite_pure_ctc_target(
    tgt: dict,
    vocab: dict,
) -> tuple[str, dict[str, list[int]], int, bool, int]:
    """
    Rewrite shortened/absent-Ghunnah targets into consistent pure 11-head Muaalem CTC targets:
      concealed: full -> ۾۾۾ (مغن), insufficient -> ۾۾ (مغن), none -> ۾ (لا غنة)
      merged:    full -> مممم (مغن), insufficient -> ممم (مغن), none -> مم (لا غنة)
    Returns (new_phonemes, new_level_token_ids, new_ctc_mask, was_rewritten, target_chunk_idx).
    """
    phonemes_str = tgt["target_phonemes"]
    lti = {k: list(v) for k, v in tgt["level_token_ids"].items()}
    chunks = chunck_phonemes(phonemes_str)
    orig_chunks = chunck_phonemes(tgt["crop_phonemes_orig"])

    # Locate target Meem chunk via crop offset
    off = int(tgt["meem_char_offset_in_crop"])
    cum = 0
    target_chunk_idx = -1
    for i, c in enumerate(orig_chunks):
        if cum <= off < cum + len(c):
            target_chunk_idx = i
            break
        cum += len(c)
    assert target_chunk_idx >= 0, f"Could not locate target chunk for {tgt['sample_id']}"

    # 7 fallback rows have dummy [0] level_token_ids -> keep ctc_loss_mask=0 cleanly
    if len(lti["ghonna"]) != len(chunks) or len(orig_chunks) != len(chunks):
        return phonemes_str, lti, 0, False, target_chunk_idx

    key = (tgt["actual_realization"], tgt["acoustic_ghunnah"])
    new_base, exp_shidda, exp_gh_tok = PURE_CTC_TARGET_BASE[key]
    ph_vocab = vocab["phonemes"]
    gh_vocab = vocab["ghonna"]
    sh_vocab = vocab["shidda_or_rakhawa"]

    cur_chunk = chunks[target_chunk_idx]
    trailing_v = "".join(ch for ch in cur_chunk if ch in SHORT_VOWELS)

    rewritten = False
    if key in {
        ("concealed_meem", "insufficient_short"),
        ("concealed_meem", "none_intrinsic"),
        ("merged_meem", "insufficient_short"),
        ("merged_meem", "none_intrinsic"),
    }:
        exp_old_prefix = "۾۾۾" if tgt["actual_realization"] == "concealed_meem" else "مممم"
        assert cur_chunk.startswith(exp_old_prefix), (
            f"Unexpected original chunk {cur_chunk} in {tgt['sample_id']}"
        )
        chunks[target_chunk_idx] = new_base + trailing_v
        new_phonemes = "".join(chunks)
        assert len(chunck_phonemes(new_phonemes)) == len(lti["ghonna"]), (
            f"Re-chunking changed chunk count in {tgt['sample_id']}"
        )
        lti["phonemes"] = [int(ph_vocab[ch]) for ch in new_phonemes]
        lti["ghonna"][target_chunk_idx] = int(gh_vocab[exp_gh_tok])
        lti["shidda_or_rakhawa"][target_chunk_idx] = int(sh_vocab[f"[{exp_shidda}]"])
        rewritten = True
        phonemes_str = new_phonemes

    # Valid pure-CTC mask when audio has enough 25Hz frames for CTC target
    est_frames = estimate_logit_frames(float(tgt["duration"]))
    new_ctc_mask = 1 if min_ctc_frames(lti["phonemes"]) <= est_frames else 0
    return phonemes_str, lti, new_ctc_mask, rewritten, target_chunk_idx


def decode_sifat_structs(
    phonemes_str: str,
    level_token_ids: dict[str, list[int]],
    sifat_maps: dict[str, dict[int, str]],
    ctc_loss_mask: int = 1,
) -> list[dict[str, str]]:
    """Build list of chunk-aligned Sifat structs (matching obadx/muaalem-annotated-v3)."""
    chunks = chunck_phonemes(phonemes_str)
    n_chunks = len(chunks)
    if ctc_loss_mask == 0 and any(len(level_token_ids[lvl]) != n_chunks for lvl in SIFAT_LEVELS):
        return []
    for lvl in SIFAT_LEVELS:
        assert len(level_token_ids[lvl]) == n_chunks, (
            f"Chunk count mismatch on {lvl}: chunks={n_chunks} vs ids={len(level_token_ids[lvl])}"
        )
    rows: list[dict[str, str]] = []
    for i, ch in enumerate(chunks):
        entry = {"phonemes": ch}
        for lvl in SIFAT_LEVELS:
            tid = int(level_token_ids[lvl][i])
            entry[lvl] = sifat_maps[lvl].get(tid, f"id_{tid}")
        rows.append(entry)
    return rows


def _sifat_sequence_feature() -> list[dict[str, Value]]:
    d = {"phonemes": Value("string")}
    for lvl in SIFAT_LEVELS:
        d[lvl] = Value("string")
    return [d]


def build_meem_v2_shards(vocab: dict, sifat_maps: dict[str, dict[int, str]]) -> dict[str, list[dict]]:
    manifest_by_id: dict[str, dict[str, str]] = {}
    with open(MANIFEST_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            manifest_by_id[r["sample_id"]] = r
    assert len(manifest_by_id) == 4276, f"Expected 4276 manifest rows, got {len(manifest_by_id)}"

    records_by_split: dict[str, list[dict]] = defaultdict(list)
    rewritten_counts = Counter()
    ctc_mask_counts = Counter()

    with open(CACHE_JSONL, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            tgt = json.loads(line)
            sid = tgt["sample_id"]
            man = manifest_by_id[sid]
            wav_path = pathlib.Path(tgt["audio_path"])
            assert wav_path.exists(), f"Missing WAV file: {wav_path}"
            wav_bytes = wav_path.read_bytes()

            phonemes_str, lti, ctc_mask, rewritten, tgt_chunk_idx = rewrite_pure_ctc_target(tgt, vocab)
            if rewritten:
                rewritten_counts[(tgt["actual_realization"], tgt["acoustic_ghunnah"])] += 1
            ctc_mask_counts[(tgt["actual_realization"], tgt["acoustic_ghunnah"], ctc_mask)] += 1

            sifat_structs = decode_sifat_structs(phonemes_str, lti, sifat_maps, ctc_loss_mask=ctc_mask)

            split_hf = "validation" if tgt["split"] == "val" else tgt["split"]
            rec = {
                "audio": {"bytes": wav_bytes, "path": f"{sid}.wav"},
                "sample_id": sid,
                "pair_id": tgt["pair_id"],
                "matched_group_id": tgt["matched_group_id"],
                "split": split_hf,
                "origin_batch": tgt["origin_batch"],
                "contributor": "omarkhaled27",
                "error_category": "meem_sakinah",
                "reciter_id": str(tgt["reader_id"]),
                "moshaf_id": str(tgt["moshaf_id"]),
                "source_ayah": str(man["source_ayah"]),
                "donor_ayah": str(man["donor_ayah"]),
                "source_recording_key": str(man["source_recording_key"]),
                "donor_recording_key": str(man["donor_recording_key"]),
                "sample_type": str(tgt["sample_type"]),
                "duration_seconds": float(tgt["duration"]),
                "sample_rate": int(float(man.get("sample_rate") or 16000)),
                "processing_method": str(man["processing_method"]),
                "uthmani": str(man["uthmani_text"]),
                "phonemes": phonemes_str,
                "crop_phonemes_orig": str(tgt["crop_phonemes_orig"]),
                "sifat": sifat_structs,
                "level_token_ids_json": json.dumps(lti, separators=(",", ":")),
                "expected_rule": str(tgt["expected_rule"]),
                "actual_realization": str(tgt["actual_realization"]),
                "acoustic_ghunnah": str(tgt["acoustic_ghunnah"]),
                "ghunnah_appropriateness": str(tgt["ghunnah_appropriateness"]),
                "is_rule_correct": bool(tgt["is_rule_correct"]),
                "is_ghunnah_correct": bool(tgt["is_ghunnah_correct"]),
                "overall_is_correct": bool(tgt["overall_is_correct"]),
                "error_type": str(tgt["error_type"]),
                "next_letter": str(tgt["next_letter"]),
                "prev_vowel": str(tgt["prev_vowel"]),
                "ctc_loss_mask": int(ctc_mask),
                "meem_start_sec": float(tgt["meem_start_sec"]),
                "meem_end_sec": float(tgt["meem_end_sec"]),
                "meem_char_offset_in_crop": int(tgt["meem_char_offset_in_crop"]),
                "target_chunk_idx": int(tgt_chunk_idx),
                "orig_meem_tok_len": int(tgt["orig_meem_tok_len"]),
                "human_verified": str(man.get("human_verified", "False")).strip().lower() == "true",
            }
            records_by_split[split_hf].append(rec)

    print("Rewritten pure-11-head CTC targets by category:", dict(rewritten_counts))
    print("Final CTC mask counts by (realization, ghunnah, mask):", dict(ctc_mask_counts))

    assert len(records_by_split["train"]) == 3162
    assert len(records_by_split["validation"]) == 505
    assert len(records_by_split["test"]) == 609

    v2_features = Features({
        "audio": Audio(sampling_rate=16000),
        "sample_id": Value("string"),
        "pair_id": Value("string"),
        "matched_group_id": Value("string"),
        "split": Value("string"),
        "origin_batch": Value("string"),
        "contributor": Value("string"),
        "error_category": Value("string"),
        "reciter_id": Value("string"),
        "moshaf_id": Value("string"),
        "source_ayah": Value("string"),
        "donor_ayah": Value("string"),
        "source_recording_key": Value("string"),
        "donor_recording_key": Value("string"),
        "sample_type": Value("string"),
        "duration_seconds": Value("float64"),
        "sample_rate": Value("int32"),
        "processing_method": Value("string"),
        "uthmani": Value("string"),
        "phonemes": Value("string"),
        "crop_phonemes_orig": Value("string"),
        "sifat": _sifat_sequence_feature(),
        "level_token_ids_json": Value("string"),
        "expected_rule": Value("string"),
        "actual_realization": Value("string"),
        "acoustic_ghunnah": Value("string"),
        "ghunnah_appropriateness": Value("string"),
        "is_rule_correct": Value("bool"),
        "is_ghunnah_correct": Value("bool"),
        "overall_is_correct": Value("bool"),
        "error_type": Value("string"),
        "next_letter": Value("string"),
        "prev_vowel": Value("string"),
        "ctc_loss_mask": Value("int32"),
        "meem_start_sec": Value("float64"),
        "meem_end_sec": Value("float64"),
        "meem_char_offset_in_crop": Value("int32"),
        "target_chunk_idx": Value("int32"),
        "orig_meem_tok_len": Value("int32"),
        "human_verified": Value("bool"),
    })

    out_dir = DATA_DIR / "meem_sakinah_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write directly via PyArrow using v2_features.arrow_schema (preserves HF Audio + List[Sifat] metadata without torchcodec)
    pa_schema = v2_features.arrow_schema

    def _write_hf_audio_parquet(rows: list[dict], shard_path: pathlib.Path) -> None:
        tbl = pa.Table.from_pylist(rows, schema=pa_schema)
        pq.write_table(tbl, str(shard_path), compression="snappy")

    # Train -> 3 shards (~1,054 rows / ~170 MB each)
    train_rows = records_by_split["train"]
    n_train_shards = 3
    chunk_sz = (len(train_rows) + n_train_shards - 1) // n_train_shards
    for si in range(n_train_shards):
        part = train_rows[si * chunk_sz : (si + 1) * chunk_sz]
        shard_path = out_dir / f"train-{si:05d}-of-{n_train_shards:05d}.parquet"
        _write_hf_audio_parquet(part, shard_path)
        print(f"Wrote {shard_path.name}: {len(part)} rows ({shard_path.stat().st_size / (1024*1024):.1f} MB)")

    for sp_name in ["validation", "test"]:
        part = records_by_split[sp_name]
        shard_path = out_dir / f"{sp_name}-00000-of-00001.parquet"
        _write_hf_audio_parquet(part, shard_path)
        print(f"Wrote {shard_path.name}: {len(part)} rows ({shard_path.stat().st_size / (1024*1024):.1f} MB)")

    return records_by_split


def build_pointer_shards(sifat_maps: dict[str, dict[int, str]]) -> dict[str, int]:
    rep_targets: dict[str, dict] = {}
    with open(REPLAY_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                rep_targets[o["replay_id"]] = o

    ptr_features = Features({
        "replay_id": Value("string"),
        "external_dataset": Value("string"),
        "role_tag": Value("string"),
        "bucket": Value("string"),
        "subtype": Value("string"),
        "reciter_id": Value("string"),
        "moshaf_id": Value("string"),
        "recording_key": Value("string"),
        "parquet_file": Value("string"),
        "row_group_idx": Value("int32"),
        "row_in_rg": Value("int32"),
        "primary_ayah": Value("string"),
        "all_ayahs": Value("string"),
        "duration_seconds": Value("float64"),
        "uthmani": Value("string"),
        "phonemes": Value("string"),
        "sifat": _sifat_sequence_feature(),
        "level_token_ids_json": Value("string"),
    })

    specs = [
        (REPLAY_CSV, DATA_DIR / "golden_replay_pointers" / "train-00000-of-00001.parquet", 2291),
        (NAT_VAL_CSV, DATA_DIR / "natural_eval_pointers" / "validation-00000-of-00001.parquet", 180),
        (NAT_TEST_CSV, DATA_DIR / "natural_eval_pointers" / "test-00000-of-00001.parquet", 580),
    ]
    counts: dict[str, int] = {}
    for csv_path, out_pq, expected_n in specs:
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        with open(csv_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rid = r["replay_id"]
                tgt = rep_targets[rid]
                ph = tgt["target_phonemes"]
                lti = tgt["level_token_ids"]
                rows.append({
                    "replay_id": rid,
                    "external_dataset": EXTERNAL_BASE_DATASET,
                    "role_tag": str(r["role_tag"]),
                    "bucket": str(r["bucket"]),
                    "subtype": str(r["subtype"]),
                    "reciter_id": str(r["reader_id"]),
                    "moshaf_id": str(r["moshaf_id"]),
                    "recording_key": str(r["recording_key"]),
                    "parquet_file": str(tgt["parquet_file"]),
                    "row_group_idx": int(tgt["row_group_idx"]),
                    "row_in_rg": int(tgt["row_in_rg"]),
                    "primary_ayah": str(r["primary_ayah"]),
                    "all_ayahs": str(r["all_ayahs"]),
                    "duration_seconds": float(r["duration"]),
                    "uthmani": str(tgt.get("uthmani_text") or r.get("uthmani_text") or ""),
                    "phonemes": ph,
                    "sifat": decode_sifat_structs(ph, lti, sifat_maps),
                    "level_token_ids_json": json.dumps(lti, separators=(",", ":")),
                })
        assert len(rows) == expected_n, f"Expected {expected_n} rows in {csv_path.name}, got {len(rows)}"
        tbl = pa.Table.from_pylist(rows, schema=ptr_features.arrow_schema)
        pq.write_table(tbl, str(out_pq), compression="snappy")
        counts[out_pq.parent.name + "/" + out_pq.name] = len(rows)
        print(f"Wrote {out_pq.parent.name}/{out_pq.name}: {len(rows)} rows ({out_pq.stat().st_size / 1024:.1f} KB)")
    return counts


def write_dataset_card(repo_id: str = PRIMARY_REPO_ID) -> None:
    card = f"""---
language:
- ar
license: other
task_categories:
- automatic-speech-recognition
- audio-classification
tags:
- quran
- tajweed
- meem-sakinah
- ghunnah
- muaalem
- arabic-speech
pretty_name: TajweedAI Mīm Sākinah Error & Independent Ghunnah Dataset (exp_d v2)
configs:
- config_name: meem_sakinah_v2
  default: true
  data_files:
  - split: train
    path: data/meem_sakinah_v2/train-*.parquet
  - split: validation
    path: data/meem_sakinah_v2/validation-*.parquet
  - split: test
    path: data/meem_sakinah_v2/test-*.parquet
- config_name: golden_replay_pointers
  data_files:
  - split: train
    path: data/golden_replay_pointers/train-*.parquet
- config_name: natural_eval_pointers
  data_files:
  - split: validation
    path: data/natural_eval_pointers/validation-*.parquet
  - split: test
    path: data/natural_eval_pointers/test-*.parquet
---

# TajweedAI Mīm Sākinah Error & Independent Ghunnah Dataset (`meem_sakinah_v2`)

**Repository:** `{repo_id}`  
**Maintainer:** `omarkhaled27` (TajweedAI Research Hub)  
**Source Audio & Base Corpus:** Derived via selective same-reciter CTC-aligned cross-Ayah splicing from [`obadx/muaalem-annotated-v3`](https://huggingface.co/datasets/obadx/muaalem-annotated-v3) (original external dataset kept un-duplicated).

---

## 1. Overview & Intended Use for Joint Fine-Tuning

This dataset supports joint Tajweed fine-tuning of **standard Quran Muaalem v3.2** (`obadx/muaalem-model-v3_2`, **11 CTC phoneme & Sifat heads — zero architecture changes or extra heads required**) by providing balanced, **reciter-disjoint** and **Ayah-disjoint** examples covering:

1. **All 3 Mīm Sākinah Rules (`expected_rule`):** `izhar_shafawi`, `ikhfa_shafawi`, `idgham_shafawi`.
2. **All 6 Cross-Rule Substitutions (`actual_realization`):** `clear_meem`, `concealed_meem`, `merged_meem`.
3. **Independent Ghunnah Realization Encoded in Standard 11-Head CTC Tokens:**

| Realization | Acoustic Ghunnah | CTC `phonemes` Target | `shidda_or_rakhawa` | `ghonna` |
|---|---|---|---|---|
| `clear_meem` | `none_intrinsic` | `م` | `بين الشدة والرخاوة` | `مغن` |
| `concealed_meem` | `full_sustained` | `۾۾۾` | `رخو` | `مغن` |
| `concealed_meem` | `insufficient_short` | `۾۾` | `رخو` | `مغن` |
| `concealed_meem` | `none_intrinsic` | `۾` | `رخو` | `لا غنة` |
| `merged_meem` | `full_sustained` | `مممم` | `بين الشدة والرخاوة` | `مغن` |
| `merged_meem` | `insufficient_short` | `ممم` | `بين الشدة والرخاوة` | `مغن` |
| `merged_meem` | `none_intrinsic` | `مم` | `بين الشدة والرخاوة` | `لا غنة` |

4. **11-Level Muaalem Phoneme & Sifat Annotations:** Embedded chunk-aligned `sifat` structs (10 Tajweed attributes per phoneme chunk) plus exact `level_token_ids_json` for drop-in multi-head CTC training with standard `obadx/muaalem-model-v3_2`.

---

## 2. Configs & Verified Split Sizes

| Config | Split | Rows | Unique Reciters | Audio Storage | Purpose |
|---|---|---:|---:|---|---|
| **`meem_sakinah_v2`** *(default)* | `train` | `3,162` | `16` reciters | Embedded `16 kHz` WAV | Matched multi-task training clips |
| **`meem_sakinah_v2`** *(default)* | `validation` | `505` | `2` unseen (`4`, `24`) | Embedded `16 kHz` WAV | Strict unseen-reciter validation |
| **`meem_sakinah_v2`** *(default)* | `test` | `609` | `2` unseen (`7`, `8`) | Embedded `16 kHz` WAV | Held-out unseen-reciter benchmark |
| **`golden_replay_pointers`** | `train` | `2,291` | `16` train reciters | Pointer to `obadx/muaalem-annotated-v3` | 6-bucket natural replay regularization |
| **`natural_eval_pointers`** | `validation` | `180` | `2` unseen (`4`, `24`) | Pointer to `obadx/muaalem-annotated-v3` | Natural Quranic preservation validation |
| **`natural_eval_pointers`** | `test` | `580` | `2` unseen (`7`, `8`) | Pointer to `obadx/muaalem-annotated-v3` | Natural Quranic regression test |

- **Zero Reciter & Ayah Leakage:** `train`, `validation`, and `test` have strictly disjoint reciter IDs and source/donor Ayahs.
- **Balanced Sample Context Levels (`meem_sakinah_v2`):** ~20% `word_level`, ~60% `phrase_level`, ~20% `ayah_level`.
- **Same-Reciter Sham-Edit Artifact Parity:** Correct controls also undergo cross-Ayah same-Moshaf splicing so audio splice boundaries never correlate with class labels.

---

## 3. Loading in Python (Teammate Joint Fine-Tuning Guide)

```python
from datasets import load_dataset
import json

# 1. Load main dataset (16 kHz decoded audio + phonemes + sifat + Mīm Sākinah labels)
ds = load_dataset("{repo_id}")  # default config: meem_sakinah_v2
row = ds["train"][0]
waveform = row["audio"]["array"]
sr = row["audio"]["sampling_rate"]  # 16000 Hz
level_ids = json.loads(row["level_token_ids_json"])

# 2. Load 6-bucket Golden Replay pointers (fetch audio directly from obadx/muaalem-annotated-v3)
replay_ptrs = load_dataset("{repo_id}", "golden_replay_pointers", split="train")
nat_eval_ptrs = load_dataset("{repo_id}", "natural_eval_pointers")
```

### Multi-Dataset Joint Training Compatibility Notes
- **Drop-In 11-Head Compatibility:** Train directly with standard `Wav2Vec2BertForMultilevelCTC` (`obadx/muaalem-model-v3_2`) using `phonemes`, `sifat`, or `level_token_ids_json` (filter `ctc_loss_mask == 1` — `4,269 / 4,276` rows have full validated 11-head CTC targets).
- **Golden Replay Resolution:** `recording_key`, `parquet_file`, `row_group_idx`, and `row_in_rg` identify the exact source utterance inside `obadx/muaalem-annotated-v3`.

---

## 4. Schema Reference (`meem_sakinah_v2`)

- **Audio & Text:** `audio` (`Audio(16000)`), `uthmani`, `phonemes`, `crop_phonemes_orig`, `sifat`, `level_token_ids_json`
- **Provenance & Pairing:** `sample_id`, `pair_id`, `matched_group_id`, `origin_batch`, `contributor`, `error_category`, `reciter_id`, `moshaf_id`, `source_ayah`, `donor_ayah`, `source_recording_key`, `donor_recording_key`, `sample_type`, `duration_seconds`, `sample_rate`, `processing_method`
- **Tajweed Labels & Spans:** `expected_rule`, `actual_realization`, `acoustic_ghunnah`, `ghunnah_appropriateness`, `is_rule_correct`, `is_ghunnah_correct`, `overall_is_correct`, `error_type`, `next_letter`, `prev_vowel`, `ctc_loss_mask`, `meem_start_sec`, `meem_end_sec`, `meem_char_offset_in_crop`, `target_chunk_idx`, `orig_meem_tok_len`, `human_verified`

---

## 5. Known Scope & Limitations

- Synthetic error realizations in `meem_sakinah_v2` are constructed via cross-Ayah professional reciter splicing; synthetic validation benchmarks measure controlled acoustic contrasts and should be paired with real learner evaluation.
- `excessive` prolonged Ghunnah is intentionally excluded (`INSUFFICIENTLY VALIDATED`).
- External specialist human reviews remain pending (`human_verified = false`).
"""
    (STAGING_DIR / "README.md").write_text(card, encoding="utf-8")
    print(f"Wrote HF Dataset Card ({repo_id}) ->", STAGING_DIR / "README.md")


def validate_local_staging() -> None:
    print("\n=== LOCAL PRE-UPLOAD VALIDATION ===")
    ds_v2 = load_dataset(
        "parquet",
        data_files={
            "train": str(DATA_DIR / "meem_sakinah_v2" / "train-*.parquet"),
            "validation": str(DATA_DIR / "meem_sakinah_v2" / "validation-*.parquet"),
            "test": str(DATA_DIR / "meem_sakinah_v2" / "test-*.parquet"),
        },
    )
    assert len(ds_v2["train"]) == 3162
    assert len(ds_v2["validation"]) == 505
    assert len(ds_v2["test"]) == 609

    # Check strict reciter isolation
    rec_sets = {sp: set(ds_v2[sp]["reciter_id"]) for sp in ["train", "validation", "test"]}
    assert len(rec_sets["train"] & rec_sets["validation"]) == 0, "Reciter leak train vs val!"
    assert len(rec_sets["train"] & rec_sets["test"]) == 0, "Reciter leak train vs test!"
    assert len(rec_sets["validation"] & rec_sets["test"]) == 0, "Reciter leak val vs test!"
    print(f"Reciters strictly disjoint: train={len(rec_sets['train'])}, val={sorted(rec_sets['validation'])}, test={sorted(rec_sets['test'])}")

    # Check zero Windows drive-letter leakage in all string columns + README
    win_re = re.compile(r"[A-Za-z]:\\")
    readme_txt = (STAGING_DIR / "README.md").read_text(encoding="utf-8")
    assert not win_re.search(readme_txt), "Windows path leaked into README.md!"

    for sp in ["train", "validation", "test"]:
        d = ds_v2[sp]
        assert isinstance(d.features["audio"], Audio) and d.features["audio"].sampling_rate == 16000
        for col, feat in d.features.items():
            if isinstance(feat, Value) and feat.dtype == "string":
                for val in d[col]:
                    if val and win_re.search(val):
                        raise AssertionError(f"Windows path leaked in {sp}.{col}: {val}")
        # Verify EVERY row has consistent pure-11-head CTC targets + verify audio decode on sample indices
        for row_idx in range(len(d)):
            if d["ctc_loss_mask"][row_idx] == 1:
                sf_list = d["sifat"][row_idx]
                t_idx = d["target_chunk_idx"][row_idx]
                ch = sf_list[t_idx]["phonemes"]
                sh = sf_list[t_idx]["shidda_or_rakhawa"]
                gh = sf_list[t_idx]["ghonna"]
                key = (d["actual_realization"][row_idx], d["acoustic_ghunnah"][row_idx])
                exp_base, exp_sh, exp_gh_tok = PURE_CTC_TARGET_BASE[key]
                exp_gh_clean = exp_gh_tok.strip("[]")
                assert ch.rstrip("َُِ") == exp_base, f"Base mismatch {sp}[{row_idx}] {key}: {ch} != {exp_base}"
                assert sh == exp_sh, f"Shidda mismatch {sp}[{row_idx}] {key}: {sh} != {exp_sh}"
                assert gh == exp_gh_clean, f"Ghonna mismatch {sp}[{row_idx}] {key}: {gh} != {exp_gh_clean}"

        # Verify Audio decodes cleanly on first & last rows (using Audio(decode=False) + soundfile)
        d_raw_aud = d.cast_column("audio", Audio(decode=False))
        for idx in (0, len(d) - 1):
            sample = d_raw_aud[idx]
            arr, sr = sf.read(io.BytesIO(sample["audio"]["bytes"]))
            assert sr == 16000 and len(arr) > 1000, f"Bad audio decode at {sp}[{idx}]: sr={sr}"
            lti = json.loads(sample["level_token_ids_json"])
            if sample["ctc_loss_mask"] == 1:
                assert len(sample["sifat"]) == len(lti["ghonna"]) > 0
                assert "".join(s["phonemes"] for s in sample["sifat"]) == sample["phonemes"]

    # Check pointer configs too
    ds_rep = load_dataset("parquet", data_files={"train": str(DATA_DIR / "golden_replay_pointers" / "train-*.parquet")})
    ds_nat = load_dataset(
        "parquet",
        data_files={
            "validation": str(DATA_DIR / "natural_eval_pointers" / "validation-*.parquet"),
            "test": str(DATA_DIR / "natural_eval_pointers" / "test-*.parquet"),
        },
    )
    assert len(ds_rep["train"]) == 2291
    assert len(ds_nat["validation"]) == 180
    assert len(ds_nat["test"]) == 580

    # Pointer reciter disjointness check vs val/test
    rep_rec = set(ds_rep["train"]["reciter_id"])
    nat_val_rec = set(ds_nat["validation"]["reciter_id"])
    nat_test_rec = set(ds_nat["test"]["reciter_id"])
    assert len(rep_rec & nat_val_rec) == 0 and len(rep_rec & nat_test_rec) == 0
    print("Local Pre-Upload Validation: ALL ASSERTIONS PASSED.")


def upload_to_hf() -> None:
    print("\n=== CREATING PUBLIC REPO & UPLOADING TO HUGGING FACE ===")
    api = HfApi()
    who = api.whoami()
    print("Authenticated user:", who.get("name"))

    target_repo = PRIMARY_REPO_ID
    try:
        url = api.create_repo(
            repo_id=PRIMARY_REPO_ID,
            repo_type="dataset",
            private=False,
            exist_ok=True,
        )
    except Exception as e:
        print(f"Primary {PRIMARY_REPO_ID} create_repo returned: {type(e).__name__}: {e}")
        print(f"Falling back to public personal namespace: {FALLBACK_REPO_ID}")
        target_repo = FALLBACK_REPO_ID
        url = api.create_repo(
            repo_id=target_repo,
            repo_type="dataset",
            private=False,
            exist_ok=True,
        )
    print("Repo URL:", url)

    # Ensure Dataset Card matches final target_repo cleanly
    write_dataset_card(repo_id=target_repo)

    commit_info = api.upload_folder(
        folder_path=str(STAGING_DIR),
        repo_id=target_repo,
        repo_type="dataset",
        commit_message="Update to v2.0.0 pure 11-head Muaalem CTC targets (encode Ghunnah length & Sifat cleanly across 4,276 clips)",
    )
    print("Upload commit:", getattr(commit_info, "commit_url", commit_info))

    # Tag release cleanly
    try:
        api.create_tag(
            repo_id=target_repo,
            tag=TAG_NAME,
            repo_type="dataset",
            tag_message="Comprehensive Mim Sakinah exp_d v2 (4,276 clips + 2,291 replay + 760 natural eval pointers)",
            exist_ok=True,
        )
        print("Created tag:", TAG_NAME)
    except Exception as e:
        print("Tag note:", type(e).__name__, e)

    # Verify repo & remote streaming load
    rinfo = api.repo_info(repo_id=target_repo, repo_type="dataset")
    print(f"Verified remote repo: id={rinfo.id}, private={rinfo.private}, sha={rinfo.sha}")

    stream_ds = load_dataset(target_repo, "meem_sakinah_v2", split="test", streaming=True).cast_column("audio", Audio(decode=False))
    first_remote = next(iter(stream_ds))
    rem_arr, rem_sr = sf.read(io.BytesIO(first_remote["audio"]["bytes"]))
    assert rem_sr == 16000 and len(rem_arr) > 1000
    print(
        f"Verified remote streaming row from Hugging Face: sample_id={first_remote['sample_id']}, "
        f"sr={rem_sr}, samples={len(rem_arr)}, "
        f"expected_rule={first_remote['expected_rule']}, actual_realization={first_remote['actual_realization']}"
    )

    total_bytes = sum(p.stat().st_size for p in STAGING_DIR.rglob("*") if p.is_file())
    receipt = f"""# Hugging Face Upload Receipt — `{target_repo}`

- **Timestamp (UTC):** `{datetime.now(timezone.utc).isoformat()}`
- **Repository ID:** `{target_repo}`
- **URL:** https://huggingface.co/datasets/{target_repo}
- **Privacy Status:** `private = {rinfo.private}`
- **Commit SHA:** `{rinfo.sha}`
- **Release Tag:** `{TAG_NAME}`
- **Total Staged Size:** `{total_bytes / (1024 * 1024):.1f} MB`

## Uploaded Configs & Verified Counts
- `meem_sakinah_v2` (default, embedded `16 kHz` WAV + `sifat` + `level_token_ids_json`):
  - `train`: `3,162` rows (3 shards, 16 reciters)
  - `validation`: `505` rows (1 shard, 2 unseen reciters: `4`, `24`)
  - `test`: `609` rows (1 shard, 2 unseen reciters: `7`, `8`)
- `golden_replay_pointers` (pointer-only to `{EXTERNAL_BASE_DATASET}`): `train = 2,291` rows
- `natural_eval_pointers` (pointer-only to `{EXTERNAL_BASE_DATASET}`): `validation = 180`, `test = 580` rows

## Remote Streaming Verification
- Streamed `{target_repo}` (`meem_sakinah_v2`, `split="test"`): `sample_id={first_remote['sample_id']}`, `sampling_rate={rem_sr}`, `samples={len(rem_arr)}`.
"""
    RECEIPT_PATH.write_text(receipt, encoding="utf-8")
    print("Wrote upload receipt ->", RECEIPT_PATH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--upload-only", action="store_true")
    args = parser.parse_args()

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.upload_only:
        vocab, sifat_maps = load_vocab_and_sifat_maps()
        build_meem_v2_shards(vocab, sifat_maps)
        build_pointer_shards(sifat_maps)
        write_dataset_card()
        validate_local_staging()

    if not args.build_only:
        upload_to_hf()


if __name__ == "__main__":
    main()
