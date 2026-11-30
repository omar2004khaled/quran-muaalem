"""Train a two-output-row adapter from authorized, human-labeled IqraEval data.

The base Muaalem checkpoint is loaded read-only. Only the ذ/ز classifier rows
are trainable; dataset audio is read from the Hugging Face cache and is not
copied into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from torch.nn import functional as F
from transformers import AutoFeatureExtractor

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quran_muaalem.modeling.modeling_multi_level_ctc import (
    Wav2Vec2BertForMultilevelCTC,
)
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
from quran_muaalem.modeling.phoneme_pair_adapter import (
    ZayDhalOutputAdapter,
    phoneme_rows_fingerprint,
)


DATASET_ID = "IqraEval/Iqra_Extra_IS26"
MODEL_ID = "obadx/muaalem-model-v3_2"
REF_PHONE = "*"  # Buckwalter for ذ
ZAY_PHONE = "z"   # Buckwalter for ز
PAIR = (REF_PHONE, ZAY_PHONE)
BW_CONSONANTS = set("b*TmrZn^zEhljsgHqfXS$Dd<>}&'wypk")
ARABIC_TO_BW = {
    "ء": "<", "ٲ": "|", "ب": "b", "ت": "t", "ث": "^", "ج": "j",
    "ح": "H", "خ": "x", "د": "d", "ذ": "*", "ر": "r", "ز": "z",
    "س": "s", "ش": "$", "ص": "S", "ض": "D", "ط": "T", "ظ": "Z",
    "ع": "E", "غ": "g", "ف": "f", "ق": "q", "ك": "k", "ل": "l",
    "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "y",
}
BW_TO_LABEL = {REF_PHONE: 0, ZAY_PHONE: 1}


def _align(a: list[str], b: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment, preferring substitutions over delete+insert ties."""
    n, m = len(a), len(b)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[str | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0], back[i][0] = i, "D"
    for j in range(1, m + 1):
        score[0][j], back[0][j] = j, "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            equal = a[i - 1] == b[j - 1]
            options = [
                (score[i - 1][j - 1] + (not equal), "M" if equal else "S"),
                (score[i - 1][j] + 1, "D"),
                (score[i][j - 1] + 1, "I"),
            ]
            score[i][j], back[i][j] = min(options, key=lambda item: item[0])
    i, j, result = n, m, []
    while i or j:
        op = back[i][j]
        if op in ("M", "S"):
            result.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "D":
            result.append((op, i - 1, None))
            i -= 1
        else:
            result.append(("I", None, j - 1))
            j -= 1
    return list(reversed(result))


def _expand_consonants(phones: list[str]) -> tuple[list[str], list[int]]:
    expanded, source_token = [], []
    for index, phone in enumerate(phones):
        # Doubled Buckwalter consonants represent gemination.
        if phone and all(char in BW_CONSONANTS for char in phone):
            for char in phone:
                expanded.append(char)
                source_token.append(index)
    return expanded, source_token


def _direct_substitution_positions(row: dict[str, Any]) -> list[int]:
    ref = row["phoneme_ref"].split()
    actual = row["phoneme_mis"].split()
    _, actual_sources = _expand_consonants(actual)
    target_positions = []
    for op, i, j in _align(ref, actual):
        if op == "S" and ref[i] == REF_PHONE and actual[j] == ZAY_PHONE:
            target_positions.extend(
                index for index, source in enumerate(actual_sources) if source == j
            )
    return target_positions


def _audio_wave(audio: dict[str, Any]) -> np.ndarray:
    wave, rate = sf.read(BytesIO(audio["bytes"]), dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != 16_000:
        raise ValueError(f"Dataset audio must be 16 kHz; got {rate}")
    return np.asarray(wave, dtype=np.float32)


def _ctc_runs(ids: list[int], id_to_phone: dict[int, str]):
    runs: list[tuple[str, int, int]] = []
    previous = 0
    for frame, token_id in enumerate(ids):
        if token_id == 0:
            previous = 0
            continue
        if token_id == previous:
            phone, start, _ = runs[-1]
            runs[-1] = (phone, start, frame + 1)
        else:
            runs.append((id_to_phone[token_id], frame, frame + 1))
        previous = token_id
    consonants = []
    for run_index, (phone, start, end) in enumerate(runs):
        bw = ARABIC_TO_BW.get(phone)
        if bw in BW_CONSONANTS:
            consonants.append((bw, run_index, start, end))
    return runs, consonants


@dataclass
class Event:
    feature: torch.Tensor
    label: int
    kind: str
    speaker: str
    row_id: str


def _extract_events(
    row: dict[str, Any], hidden: torch.Tensor, logits: torch.Tensor,
    id_to_phone: dict[int, str], *, allow_direct: bool,
) -> tuple[list[Event], dict[str, Any]]:
    ref_tokens = row["phoneme_ref"].split()
    actual_tokens = row["phoneme_mis"].split()
    actual, _ = _expand_consonants(actual_tokens)
    target_positions = _direct_substitution_positions(row) if allow_direct else []
    kind_by_position = {i: "direct_substitution" for i in target_positions}
    if not target_positions and row["phoneme_ref"] == row["phoneme_mis"]:
        target_positions = [i for i, phone in enumerate(actual) if phone in PAIR]
        kind_by_position = {i: "clean" for i in target_positions}

    ids = logits.argmax(dim=-1).tolist()
    runs, predicted = _ctc_runs(ids, id_to_phone)
    predicted_phones = [item[0] for item in predicted]
    alignment = _align(actual, predicted_phones)
    actual_to_pred = {
        i: j for op, i, j in alignment if op in ("M", "S")
    }
    events = []
    for actual_index in target_positions:
        if actual_index >= len(actual) or actual[actual_index] not in PAIR:
            continue
        kind = kind_by_position[actual_index]
        pred_index = actual_to_pred.get(actual_index)
        if pred_index is None or pred_index >= len(predicted):
            continue
        predicted_phone, run_index, _, _ = predicted[pred_index]
        expected = actual[actual_index]
        # Clean examples are accepted only when the base model identified the
        # target class correctly; labeled substitutions may start as ذ.
        if kind == "clean" and predicted_phone != expected:
            continue
        if kind == "direct_substitution" and predicted_phone not in PAIR:
            continue
        _, start, end = runs[run_index]
        feature = hidden[max(0, start):max(start + 1, end)].float().mean(dim=0)
        events.append(Event(
            feature=feature.detach().cpu(), label=BW_TO_LABEL[expected], kind=kind,
            speaker=row["id"].split("_")[0], row_id=row["id"],
        ))

    ref_consonants, _ = _expand_consonants(ref_tokens)
    actual_consonants, _ = _expand_consonants(actual_tokens)
    stats = {
        "row_id": row["id"],
        "sentence": row["sentence"],
        "actual_consonants": actual_consonants,
        "predicted_consonants": predicted_phones,
        "ref_consonant_count": len(ref_consonants),
    }
    return events, stats


def _decode_ids(ids: torch.Tensor, id_to_phone: dict[int, str]) -> list[int]:
    result, previous = [], 0
    for token_id in ids.tolist():
        if token_id != previous and token_id != 0:
            result.append(token_id)
        previous = token_id
    return result


def _weight_events(events: list[Event]) -> torch.Tensor:
    weights = torch.zeros(len(events), dtype=torch.float32)
    groups: dict[tuple[int, str], list[int]] = {}
    for i, event in enumerate(events):
        groups.setdefault((event.label, event.kind), []).append(i)
    # Give direct human substitutions half the ز class's training mass; clean
    # ز and ذ examples provide the other half and protect ordinary phones.
    class_groups = {
        0: [(0, "clean")],
        1: [(1, "clean"), (1, "direct_substitution")],
    }
    for label, members in class_groups.items():
        present = [(key, groups[key]) for key in members if key in groups]
        if not present:
            continue
        mass_per_group = 1.0 / len(present)
        for _, indices in present:
            for index in indices:
                weights[index] = mass_per_group / len(indices)
    return weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/zay_dhal_adapter"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--heldout-speakers", type=int, default=3)
    parser.add_argument("--dhal-audio", type=Path, default=Path(r"C:\Users\OMAR\Downloads\الذي.ogg"))
    parser.add_argument("--zay-audio", type=Path, default=Path(r"C:\Users\OMAR\Downloads\الزي.ogg"))
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.manual_seed(42)

    parquet_path = hf_hub_download(
        DATASET_ID, "data/train-00000-of-00001.parquet", repo_type="dataset"
    )
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    direct_rows = [r for r in rows if _direct_substitution_positions(r)]
    speakers = sorted({r["id"].split("_")[0] for r in direct_rows})
    test_speakers = set(speakers[:args.heldout_speakers])
    train_speakers = set(speakers) - test_speakers
    if len(direct_rows) < 4 or not train_speakers or not test_speakers:
        raise RuntimeError("Not enough speaker-disjoint ذ→ز examples to train/evaluate")

    clean_rows = [
        r for r in rows
        if r["phoneme_ref"] == r["phoneme_mis"]
        and (REF_PHONE in r["phoneme_ref"].split() or ZAY_PHONE in r["phoneme_ref"].split())
        and "@" not in r["sentence"]
    ]
    train_rows = [r for r in direct_rows if r["id"].split("_")[0] in train_speakers]
    train_rows += [r for r in clean_rows if r["id"].split("_")[0] in train_speakers]
    test_rows = [r for r in direct_rows if r["id"].split("_")[0] in test_speakers]
    test_rows += [r for r in clean_rows if r["id"].split("_")[0] not in train_speakers]

    data_commit = HfApi().dataset_info(DATASET_ID).sha
    print(f"device={args.device} train_target={len([r for r in train_rows if _direct_substitution_positions(r)])} "
          f"heldout_target={len([r for r in test_rows if _direct_substitution_positions(r)])} "
          f"train_speakers={sorted(train_speakers)} test_speakers={sorted(test_speakers)}", flush=True)
    model = Wav2Vec2BertForMultilevelCTC.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16
    ).to(args.device).eval()
    processor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    tokenizer = MultiLevelTokenizer(MODEL_ID)
    phone_ids = [tokenizer.vocab["phonemes"]["ذ"], tokenizer.vocab["phonemes"]["ز"]]
    id_to_phone = tokenizer.id_to_vocab["phonemes"]
    head = model.level_to_lm_head["phonemes"]
    base_weight = head.weight.detach()[phone_ids].float().clone()
    base_bias = head.bias.detach()[phone_ids].float().clone()

    # Store hidden vectors per labeled consonant and raw outputs only for test
    # examples, so the encoder remains frozen and no full checkpoint is saved.
    all_rows = {r["id"]: r for r in train_rows + test_rows}
    events: list[Event] = []
    test_outputs: dict[str, tuple[torch.Tensor, torch.Tensor, dict[str, Any]]] = {}
    unique_rows = list(all_rows.values())
    for offset in range(0, len(unique_rows), args.batch_size):
        batch = unique_rows[offset:offset + args.batch_size]
        waves = [_audio_wave(r["audio"]) for r in batch]
        features = processor(waves, sampling_rate=16_000, return_tensors="pt", padding=True)
        features = {
            k: (v.to(args.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(args.device))
            for k, v in features.items()
        }
        with torch.inference_mode():
            encoded = model.wav2vec2_bert(**features, return_dict=True).last_hidden_state
            head_input = model.dropout(encoded)
            logits = head(head_input)
        if "attention_mask" in features:
            lengths = model._get_feat_extract_output_lengths(
                features["attention_mask"].sum(-1)
            ).tolist()
        else:
            lengths = [logits.shape[1]] * len(batch)
        for i, row in enumerate(batch):
            length = int(lengths[i])
            row_hidden, row_logits = encoded[i, :length], logits[i, :length]
            row_events, stats = _extract_events(
                row, row_hidden, row_logits, id_to_phone, allow_direct=True
            )
            if row in train_rows:
                events.extend(row_events)
            else:
                events.extend(row_events)
            if row in test_rows:
                test_outputs[row["id"]] = (
                    row_hidden.detach().float().cpu(),
                    row_logits.detach().float().cpu(), stats,
                )
        print(f"processed={min(offset + len(batch), len(unique_rows))}/{len(unique_rows)}", flush=True)

    # Keep only training speaker events; test speaker events were extracted for
    # metrics but are never fed into optimizer steps.
    train_events = [e for e in events if e.speaker in train_speakers]
    direct_train = [e for e in train_events if e.kind == "direct_substitution"]
    clean_train = [e for e in train_events if e.kind == "clean"]
    train_events = direct_train + clean_train
    counts = Counter((e.kind, e.label) for e in train_events)
    if counts[("direct_substitution", 1)] < max(2, len(train_speakers) // 2):
        raise RuntimeError(f"Too few aligned direct substitutions for training: {dict(counts)}")
    if counts[("clean", 0)] < 8 or counts[("clean", 1)] < 8:
        raise RuntimeError(f"Too few clean ذ/ز examples for training: {dict(counts)}")

    x = torch.stack([e.feature for e in train_events]).to(args.device)
    y = torch.tensor([e.label for e in train_events], dtype=torch.long, device=args.device)
    weights = _weight_events(train_events).to(args.device)
    delta_weight = torch.nn.Parameter(torch.zeros_like(base_weight, device=args.device))
    delta_bias = torch.nn.Parameter(torch.zeros_like(base_bias, device=args.device))
    optimizer = torch.optim.AdamW([delta_weight, delta_bias], lr=args.lr, weight_decay=0.0)
    base_weight, base_bias = base_weight.to(args.device), base_bias.to(args.device)
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        pair_scores = F.linear(x, base_weight + delta_weight, base_bias + delta_bias)
        loss = (F.cross_entropy(pair_scores, y, reduction="none") * weights).sum()
        loss = loss + 1e-3 * (delta_weight.square().mean() + delta_bias.square().mean())
        loss.backward()
        optimizer.step()
        if epoch in (0, 9, 29, args.epochs - 1):
            print(f"epoch={epoch + 1} loss={loss.item():.6f}", flush=True)

    adapter = ZayDhalOutputAdapter(
        phone_ids, delta_weight.detach().cpu(), delta_bias.detach().cpu()
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_model_id": MODEL_ID,
        "base_model_revision": HfApi().model_info(MODEL_ID).sha,
        "base_rows_fingerprint": phoneme_rows_fingerprint(head, phone_ids),
        "dataset_id": DATASET_ID,
        "dataset_revision": data_commit,
        "dataset_license": "cc-by-nc-4.0",
        "phone_ids": phone_ids,
        "phone_symbols": ["ذ", "ز"],
        "delta_weight": delta_weight.detach().float().cpu(),
        "delta_bias": delta_bias.detach().float().cpu(),
        "train_speakers": sorted(train_speakers),
        "heldout_speakers": sorted(test_speakers),
        "training_event_counts": {f"{kind}:{label}": count for (kind, label), count in counts.items()},
    }
    adapter_path = args.output_dir / "adapter.pt"
    torch.save(payload, adapter_path)

    def predictions(logits: torch.Tensor, hidden: torch.Tensor):
        base_ids = logits.argmax(dim=-1)
        adapted_logits = adapter.apply(logits, hidden, head.weight, head.bias)
        adapted_ids = adapted_logits.argmax(dim=-1)
        return base_ids, adapted_ids, adapted_logits

    id_to_phone = tokenizer.id_to_vocab["phonemes"]
    target_eval = []
    nonpair_equal = True
    for row in test_rows:
        direct = _direct_substitution_positions(row)
        if not direct or row["id"] not in test_outputs:
            continue
        hidden, logits, stats = test_outputs[row["id"]]
        base_ids, adapted_ids, adapted_logits = predictions(logits, hidden)
        base_runs, base_cons = _ctc_runs(base_ids.tolist(), id_to_phone)
        adapted_runs, adapted_cons = _ctc_runs(adapted_ids.tolist(), id_to_phone)
        actual, _ = _expand_consonants(row["phoneme_mis"].split())
        def target_actual_index():
            return _direct_substitution_positions(row)[0]
        target_index = target_actual_index()
        def aligned_phone(cons):
            pairs = _align(actual, [x[0] for x in cons])
            mapping = {i: j for op, i, j in pairs if op in ("M", "S")}
            pi = mapping.get(target_index)
            return cons[pi][0] if pi is not None and pi < len(cons) else None
        before, after = aligned_phone(base_cons), aligned_phone(adapted_cons)
        target_eval.append({"id": row["id"], "speaker": row["id"].split("_")[0], "before": before, "after": after, "expected": "z"})
        base_sequence = _decode_ids(base_ids, id_to_phone)
        adapted_sequence = _decode_ids(adapted_ids, id_to_phone)
        nonpair_equal &= [x for x in base_sequence if x not in phone_ids] == [x for x in adapted_sequence if x not in phone_ids]
        nonpair_equal &= torch.equal(
            logits[..., [i for i in range(logits.shape[-1]) if i not in phone_ids]],
            adapted_logits[..., [i for i in range(logits.shape[-1]) if i not in phone_ids]],
        )

    external_eval = []
    for path, expected in ((args.dhal_audio, "ذ"), (args.zay_audio, "ز")):
        if not path.is_file():
            continue
        wave, rate = sf.read(path, dtype="float32")
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        if rate != 16_000:
            import torchaudio
            wave = torchaudio.functional.resample(torch.from_numpy(wave), rate, 16_000).numpy()
        features = processor([wave], sampling_rate=16_000, return_tensors="pt")
        features = {
            k: (v.to(args.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(args.device))
            for k, v in features.items()
        }
        with torch.inference_mode():
            h = model.wav2vec2_bert(**features, return_dict=True).last_hidden_state
            lg = head(model.dropout(h))
        bl, ad, adapted_lg = predictions(lg, h)
        def first_pair(ids):
            for token_id in _decode_ids(ids[0], id_to_phone):
                phone = id_to_phone[token_id]
                if phone in ("ذ", "ز"):
                    return phone
            return None
        external_eval.append({
            "file": path.name,
            "expected": expected,
            "before": first_pair(bl),
            "after": first_pair(ad),
            "unrelated_ids_equal": [i for i in _decode_ids(bl[0], id_to_phone) if i not in phone_ids]
            == [i for i in _decode_ids(ad[0], id_to_phone) if i not in phone_ids],
        })

    report = {
        "base_model": MODEL_ID,
        "base_model_revision": payload["base_model_revision"],
        "dataset": DATASET_ID,
        "dataset_revision": data_commit,
        "dataset_license": "cc-by-nc-4.0",
        "rows": len(rows),
        "direct_dhal_to_zay_examples": len(direct_rows),
        "direct_examples_prompts": sorted({r["sentence"] for r in direct_rows}),
        "train_speakers": sorted(train_speakers),
        "heldout_speakers": sorted(test_speakers),
        "training_event_counts": {f"{kind}:{label}": count for (kind, label), count in counts.items()},
        "heldout_direct_substitutions": target_eval,
        "user_recordings": external_eval,
        "unrelated_outputs_exactly_equal": nonpair_equal,
        "adapter_path": str(adapter_path.resolve()),
    }
    report_path = args.output_dir / "evaluation.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
