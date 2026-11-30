"""Isolated, inference-only context experiment for the two user audio samples.

Reads the original Muaalem v3.2 checkpoint from the local HF cache. It does not
modify model weights, project inference defaults, or source recordings.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from quran_transcript import MoshafAttributes, quran_phonetizer  # noqa: E402
from quran_muaalem import Muaalem  # noqa: E402
from quran_muaalem.decode import phonemes_level_greedy_decode  # noqa: E402


CHECKPOINT = Path(
    r"C:\Users\OMAR\.cache\huggingface\hub\models--obadx--muaalem-model-v3_2"
    r"\snapshots\01a1ef9fbe40d144ef845101e89ff924aed3fef5"
)
SAMPLE_RATE = 16_000
BLANK = 0
MARGIN_CONDITIONS = ((200, "target_phone_plus_200ms"), (50, "target_phone_plus_50ms"))


def read_resampled(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd

        factor = gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // factor, sr // factor).astype(
            np.float32, copy=False
        )
    return audio


def trim_silence(audio: np.ndarray) -> tuple[np.ndarray, float, float]:
    hop = int(0.02 * SAMPLE_RATE)
    rms = np.array(
        [np.sqrt(np.mean(audio[i : i + hop] ** 2)) for i in range(0, len(audio), hop)]
    )
    active = np.flatnonzero(rms > max(float(rms.max()) * 0.015, 1e-4))
    if not len(active):
        return audio, 0.0, len(audio) / SAMPLE_RATE
    start = max(0, int(active[0] * hop - 0.08 * SAMPLE_RATE))
    end = min(len(audio), int((active[-1] + 1) * hop + 0.08 * SAMPLE_RATE))
    return audio[start:end], start / SAMPLE_RATE, end / SAMPLE_RATE


def ctc_forced_alignment(logp: torch.Tensor, labels: list[int]) -> list[int] | None:
    """Viterbi CTC path; returned list maps frame to blank/label-state index."""
    t_count = int(logp.shape[0])
    if t_count < len(labels):
        return None
    states = [BLANK]
    for label in labels:
        states.extend((int(label), BLANK))
    n = len(states)
    neg_inf = -1e30
    score = torch.full((t_count, n), neg_inf, dtype=torch.float32)
    back = torch.full((t_count, n), -1, dtype=torch.int32)
    score[0, 0] = logp[0, BLANK]
    if n > 1:
        score[0, 1] = logp[0, states[1]]
    for t in range(1, t_count):
        for s, tok in enumerate(states):
            candidates = [(float(score[t - 1, s]), s)]
            if s > 0:
                candidates.append((float(score[t - 1, s - 1]), s - 1))
            if s > 1 and tok != BLANK and tok != states[s - 2]:
                candidates.append((float(score[t - 1, s - 2]), s - 2))
            prev_score, prev_state = max(candidates, key=lambda x: x[0])
            score[t, s] = prev_score + logp[t, tok]
            back[t, s] = prev_state
    finals = [n - 1, n - 2] if n > 1 else [0]
    end_state = max(finals, key=lambda s: float(score[-1, s]))
    if float(score[-1, end_state]) <= neg_inf / 2:
        return None
    path = [0] * t_count
    state = end_state
    for t in range(t_count - 1, -1, -1):
        path[t] = state
        if t:
            state = int(back[t, state])
            if state < 0:
                return None
    return path


def align_decoded_to_reference(ref: list[int], hyp: list[int], target_index: int):
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0], bt[i][0] = i, "del"
    for j in range(1, m + 1):
        dp[0][j], bt[0][j] = j, "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = [
                (dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), "diag"),
                (dp[i - 1][j] + 1, "del"),
                (dp[i][j - 1] + 1, "ins"),
            ]
            dp[i][j], bt[i][j] = min(opts, key=lambda x: x[0])
    mapping: dict[int, int | None] = {}
    i, j = n, m
    while i or j:
        op = bt[i][j]
        if op == "diag":
            mapping[i - 1] = hyp[j - 1]
            i -= 1
            j -= 1
        elif op == "del":
            mapping[i - 1] = None
            i -= 1
        else:
            j -= 1
    return mapping.get(target_index), dp[n][m]


def apply_local_attention_mask(model, radius_ms: int, duration: float):
    """Runtime-only per-layer attention mask; returns a restoration callback."""
    saved = []
    for module in model.modules():
        if module.__class__.__name__ != "Wav2Vec2BertSelfAttention":
            continue
        old_forward = module.forward

        def local_forward(
            hidden_states,
            attention_mask=None,
            relative_position_embeddings=None,
            output_attentions=False,
            *,
            _original=old_forward,
            _duration=duration,
            _radius_ms=radius_ms,
        ):
            length = hidden_states.shape[1]
            frame_rate = length / max(_duration, 1e-6)
            radius = max(1, int(round(frame_rate * _radius_ms / 1000.0)))
            positions = torch.arange(length, device=hidden_states.device)
            allowed = (positions[:, None] - positions[None, :]).abs() <= radius
            local_mask = torch.zeros(
                (1, 1, length, length),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            ).masked_fill(~allowed[None, None], torch.finfo(hidden_states.dtype).min)
            attention_mask = local_mask if attention_mask is None else attention_mask + local_mask
            return _original(
                hidden_states,
                attention_mask=attention_mask,
                relative_position_embeddings=relative_position_embeddings,
                output_attentions=output_attentions,
            )

        module.forward = local_forward
        saved.append((module, old_forward))

    def restore():
        for module, old_forward in saved:
            module.forward = old_forward

    return restore, len(saved)


def encode_and_predict(muaalem, audio: np.ndarray, vocab: dict[int, str],
                       radius_ms: int | None = None) -> dict:
    from quran_muaalem.noise_reduction import preprocess_waveform

    processed = preprocess_waveform(audio, enabled=None, sample_rate=SAMPLE_RATE)
    feats = muaalem.processor(
        processed, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )
    feats = {k: v.to(muaalem.device, dtype=muaalem.dtype) for k, v in feats.items()}
    duration = len(audio) / SAMPLE_RATE
    restore = None
    layer_count = 0
    if radius_ms is not None:
        restore, layer_count = apply_local_attention_mask(
            muaalem.model, radius_ms, duration
        )
    try:
        with torch.inference_mode():
            output = muaalem.model(**feats, return_dict=True)
    finally:
        if restore:
            restore()
    logits = output.logits["phonemes"][0].float().cpu()
    logp = F.log_softmax(logits, dim=-1)
    probs = logp.exp()
    ids = logits.argmax(-1).tolist()
    # Greedy CTC collapse (with the model's PAD index as blank).
    collapsed = []
    last = None
    for token in ids:
        if token != last and token != BLANK:
            collapsed.append(int(token))
        last = token
    unit = phonemes_level_greedy_decode(probs.unsqueeze(0), vocab)[0]
    return {
        "logits": logits,
        "logp": logp,
        "probs": probs,
        "ids": collapsed,
        "decoded": unit.text,
        "unit_probs": [float(x) for x in unit.probs],
        "frames": len(logits),
        "attention_layers_masked": layer_count,
    }


def score_phone(result: dict, alignment_labels: list[int], target_index: int,
                class_ids: dict[str, int], target_time: tuple[float, float] | None = None):
    path = ctc_forced_alignment(result["logp"], alignment_labels)
    if target_time is None:
        if path is None:
            return {"alignment": "failed: too few frames for full reference", "frames": []}
        frame_ids = [i for i, state in enumerate(path) if state == 2 * target_index + 1]
    else:
        duration = result["frames"]
        # Output feature frames are approximately uniformly spaced across the crop.
        start_s, end_s = target_time
        crop_start = result["crop_start"]
        crop_end = result["crop_end"]
        rel_start = max(0.0, start_s - crop_start)
        rel_end = min(crop_end - crop_start, end_s - crop_start)
        left = int(np.floor(rel_start / (crop_end - crop_start) * duration))
        right = int(np.ceil(rel_end / (crop_end - crop_start) * duration))
        frame_ids = list(range(max(0, left), min(duration, max(left + 1, right))))
    if not frame_ids:
        return {"alignment": "failed: target phone got no frames", "frames": []}
    frame_probs = result["probs"][frame_ids]
    p_dhal = float(frame_probs[:, class_ids["ذ"]].mean())
    p_zay = float(frame_probs[:, class_ids["ز"]].mean())
    return {
        "alignment": "forced CTC reference path" if target_time is None else "time-mapped target interval",
        "frame_indices": [int(frame_ids[0]), int(frame_ids[-1])],
        "frames": len(frame_ids),
        "dhal_score": p_dhal,
        "zay_score": p_zay,
        "pair_argmax": "ذ" if p_dhal >= p_zay else "ز",
    }


def token_name(idx: int | None, vocab: dict[int, str]):
    return None if idx is None else vocab.get(int(idx), f"<id:{idx}>")


def main():
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.manual_seed(0)
    checkpoint_hash_before = __import__("hashlib").sha256(
        (CHECKPOINT / "model.safetensors").read_bytes()
    ).hexdigest()
    muaalem = Muaalem(
        model_name_or_path=str(CHECKPOINT), device="cpu", dtype=torch.bfloat16
    )
    muaalem.model.eval()
    vocab = muaalem.multi_level_tokenizer.id_to_vocab["phonemes"]
    dhal_id = next(k for k, v in vocab.items() if v == "ذ")
    moshaf = MoshafAttributes(
        rewaya="hafs",
        madd_monfasel_len=2,
        madd_mottasel_len=4,
        madd_mottasel_waqf=4,
        madd_aared_len=2,
    )
    ref = quran_phonetizer("ٱلَّذِي", moshaf, remove_spaces=True)
    ref_ids = muaalem.multi_level_tokenizer.get_tokenizer()(ref.phonemes)["input_ids"]
    target_index = ref_ids.index(dhal_id)
    class_ids = {"ذ": dhal_id, "ز": next(k for k, v in vocab.items() if v == "ز")}

    samples = [
        {
            "name": "الذي.ogg",
            "path": Path(r"C:\Users\OMAR\Downloads\الذي.ogg"),
            "user_actual_label": "ذ (user-described correct pronunciation; not independently replay-adjudicated)",
            "time_alignment_reference": "ٱلَّذِي",
            "time_alignment_target": "ذ",
        },
        {
            "name": "الزي.ogg",
            "path": Path(r"C:\Users\OMAR\Downloads\الزي.ogg"),
            "user_actual_label": "ز replacing expected ذ (user-described error; not independently replay-adjudicated)",
            "time_alignment_reference": "ٱلَّزِي",
            "time_alignment_target": "ز",
        },
    ]
    result = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "device": "cpu",
        "dtype": "bfloat16 (Muaalem default; checkpoint parameters unchanged)",
        "sampling_rate_hz": SAMPLE_RATE,
        "reference_text": "ٱلَّذِي",
        "reference_phonemes": ref.phonemes,
        "reference_token_ids": ref_ids,
        "target_reference_token_index": target_index,
        "target_token_id": dhal_id,
        "target_class_ids": {"ذ": dhal_id, "ز": next(k for k,v in vocab.items() if v=="ز")},
        "noise_reduction_env": os.environ.get("QURAN_MUAALEM_NOISE_REDUCTION", "false (default)"),
        "samples": [],
    }

    for sample in samples:
        if not sample["path"].is_file():
            result["samples"].append({"name": sample["name"], "status": "file not found"})
            continue
        wave = read_resampled(sample["path"])
        word, word_start, word_end = trim_silence(wave)
        time_ref = quran_phonetizer(sample["time_alignment_reference"], moshaf, remove_spaces=True)
        time_ids = muaalem.multi_level_tokenizer.get_tokenizer()(time_ref.phonemes)["input_ids"]
        time_target_id = class_ids[sample["time_alignment_target"]]
        time_target_index = time_ids.index(time_target_id)
        full = encode_and_predict(muaalem, wave, vocab)
        full_align = ctc_forced_alignment(full["logp"], ref_ids)
        time_align = ctc_forced_alignment(full["logp"], time_ids)
        full_score = score_phone(full, time_ids, time_target_index, class_ids)
        target_frames = [
            i for i, state in enumerate(time_align or []) if state == 2 * time_target_index + 1
        ]
        if target_frames:
            fps = full["frames"] / (len(wave) / SAMPLE_RATE)
            t0 = target_frames[0] / fps
            t1 = (target_frames[-1] + 1) / fps
            target_time = (t0, t1)
        else:
            target_time = None
        mapped_pair, edit_distance = align_decoded_to_reference(ref_ids, full["ids"], target_index)
        sample_result = {
            "name": sample["name"],
            "path": str(sample["path"]),
            "user_actual_label": sample["user_actual_label"],
            "original_source_rate_hz": int(sf.info(sample["path"]).samplerate),
            "duration_seconds": len(wave) / SAMPLE_RATE,
            "word_only_trim_interval_seconds": [word_start, word_end],
            "user_label_conditioned_target_interval_seconds": list(target_time) if target_time else None,
            "timing_alignment_transcript": sample["time_alignment_reference"],
            "timing_alignment_target": sample["time_alignment_target"],
            "conditions": [],
        }
        conditions = [("full_context", wave, 0.0, len(wave)/SAMPLE_RATE, None),
                      ("word_only_vad_trim", word, word_start, word_end, None)]
        for margin_ms, name in MARGIN_CONDITIONS:
            if target_time is None:
                continue
            start = max(0.0, target_time[0] - margin_ms/1000)
            end = min(len(wave)/SAMPLE_RATE, target_time[1] + margin_ms/1000)
            crop = wave[int(start*SAMPLE_RATE):max(int(start*SAMPLE_RATE)+1,int(end*SAMPLE_RATE))]
            conditions.append((name, crop, start, end, target_time))
        for name, clip, crop_start, crop_end, target_range in conditions:
            raw = full if name == "full_context" else encode_and_predict(muaalem, clip, vocab)
            raw["crop_start"], raw["crop_end"] = crop_start, crop_end
            if target_range is None:
                target_score = score_phone(raw, time_ids, time_target_index, class_ids)
            else:
                target_score = score_phone(raw, time_ids, time_target_index, class_ids, target_range)
            aligned_prediction, distance = align_decoded_to_reference(ref_ids, raw["ids"], target_index)
            sample_result["conditions"].append({
                "condition": name,
                "duration_seconds": (crop_end-crop_start),
                "decoded_phonemes": raw["decoded"],
                "decoded_target_token_aligned_to_reference": token_name(aligned_prediction, vocab),
                "reference_alignment": "sequence edit alignment; distance %d" % distance if name in ("full_context", "word_only_vad_trim") else "not word-aligned (phoneme-context crop)",
                "target_scores": target_score,
                "changed_from_full_pair_argmax": target_score.get("pair_argmax") != full_score.get("pair_argmax"),
            })
        # Runtime-only local attention ablations; preserve original forwards after each run.
        for radius in (200, 50):
            local = encode_and_predict(muaalem, wave, vocab, radius_ms=radius)
            local["crop_start"], local["crop_end"] = 0.0, len(wave)/SAMPLE_RATE
            score = score_phone(local, time_ids, time_target_index, class_ids)
            aligned_prediction, distance = align_decoded_to_reference(ref_ids, local["ids"], target_index)
            sample_result["conditions"].append({
                "condition": f"full_audio_local_self_attention_±{radius}ms_per_layer",
                "duration_seconds": len(wave)/SAMPLE_RATE,
                "decoded_phonemes": local["decoded"],
                "decoded_target_token_aligned_to_reference": token_name(aligned_prediction, vocab),
                "reference_alignment": f"sequence edit alignment; distance {distance}",
                "target_scores": score,
                "attention_layers_masked": local["attention_layers_masked"],
                "changed_from_full_pair_argmax": score.get("pair_argmax") != full_score.get("pair_argmax"),
                "note": "Self-attention is locally masked per layer; conformer convolutions remain contextual.",
            })
        sample_result["full_greedy_ctc_phoneme_ids"] = full["ids"]
        sample_result["full_greedy_ctc_phonemes"] = full["decoded"]
        sample_result["full_ref_aligned_target_token"] = token_name(mapped_pair, vocab)
        sample_result["full_ref_alignment_edit_distance"] = edit_distance
        result["samples"].append(sample_result)

    result["missing_requested_sample"] = {
        "name": "الزيتون recording",
        "status": "no matching file found in C:\\Users\\OMAR\\Downloads; not evaluated",
    }
    result["checkpoint_sha256_after"] = __import__("hashlib").sha256(
        (CHECKPOINT / "model.safetensors").read_bytes()
    ).hexdigest()
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
