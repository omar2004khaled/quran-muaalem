"""Stage 2/3 Audio Alignment Module using Muaalem v3.2 CTC Forced Alignment.

Provides `MuaalemForcedAligner` using locally cached `obadx/muaalem-model-v3_2`
and `torchaudio.functional.forced_align`, plus `--poc` mode that fetches ONLY
4 real utterances (2 Izhar + 2 Ikhfa across 2 reciters) to verify phoneme-level
boundary extraction, confidence, and acoustic properties before synthesis.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoFeatureExtractor

# Ensure local repo package `quran_muaalem` is importable regardless of cwd.
REPO_SRC = Path(r"D:\quran-muaalem\src")
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from quran_muaalem.decode import phonemes_level_greedy_decode
from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
from quran_muaalem.modeling.vocab import SIFAT_ATTR_TO_ARABIC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_parquet_io import fetch_rows_audio_from_rg

BASE_DIR = Path(r"E:\Muaalem_Tajweed_Dataset")
META_DIR = BASE_DIR / "dataset_metadata"
POC_AUDIO_DIR = BASE_DIR / "original_audio" / "alignment_poc"
LOG_DIR = BASE_DIR / "logs"

MODEL_REPO_ID = "obadx/muaalem-model-v3_2"
TARGET_SR = 16000


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "align_audio.log"
    logger = logging.getLogger("align_audio")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def detect_container_format(raw: bytes) -> str:
    """Identify audio container format from header magic bytes."""
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "WAV"
    if raw[:4] == b"fLaC":
        return "FLAC"
    if raw[:4] == b"OggS":
        return "OGG"
    if raw[:3] == b"ID3" or (len(raw) >= 2 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return "MP3"
    return f"UNKNOWN({raw[:4].hex()})"


def decode_audio_bytes(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int, str]:
    """Decode embedded Parquet audio bytes to mono float32 waveform at target_sr."""
    fmt = detect_container_format(raw)
    wave, orig_sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = np.mean(wave, axis=-1).astype(np.float32)
    if orig_sr != target_sr:
        wave = librosa.resample(wave, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    return wave, int(orig_sr), fmt


def snap_to_zero_crossing(wave: np.ndarray, sample_idx: int, max_shift_samples: int = 160) -> int:
    """Snap sample index to nearest zero-crossing within +-max_shift_samples."""
    n = len(wave)
    center = max(0, min(n - 1, int(sample_idx)))
    lo = max(0, center - max_shift_samples)
    hi = min(n - 2, center + max_shift_samples)
    if hi <= lo:
        return center
    window = wave[lo : hi + 1]
    crossings = np.where((window[:-1] <= 0) & (window[1:] >= 0) | (window[:-1] >= 0) & (window[1:] <= 0))[0]
    if len(crossings) == 0:
        # Fallback: minimum absolute amplitude sample near target boundary.
        return int(lo + np.argmin(np.abs(window)))
    candidates = lo + crossings
    best = int(candidates[np.argmin(np.abs(candidates - center))])
    return best


def compute_meem_acoustics(seg: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Compute duration, RMS dBFS, peak amplitude, and low-frequency nasal energy ratio."""
    if len(seg) < 16:
        return {
            "duration_ms": round(1000.0 * len(seg) / sr, 2),
            "rms_dbfs": -120.0,
            "peak_abs": 0.0,
            "low_freq_nasal_ratio_lt600hz": 0.0,
        }
    rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-10)))
    peak_abs = float(np.max(np.abs(seg)))
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    tot_pow = float(np.sum(spec)) + 1e-12
    nasal_pow = float(np.sum(spec[freqs <= 600.0]))
    return {
        "duration_ms": round(1000.0 * len(seg) / sr, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_abs": round(peak_abs, 4),
        "low_freq_nasal_ratio_lt600hz": round(nasal_pow / tot_pow, 4),
    }


class MuaalemForcedAligner:
    """CTC forced aligner backed by locally cached Muaalem v3.2 acoustic model."""

    def __init__(self, model_repo_id: str = MODEL_REPO_ID, local_files_only: bool = True) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        local_dir = snapshot_download(model_repo_id, local_files_only=local_files_only)
        self.model = Wav2Vec2BertForMultilevelCTC.from_pretrained(local_dir, local_files_only=True)
        self.tokenizer = MultiLevelTokenizer(local_dir)
        self.processor = AutoFeatureExtractor.from_pretrained(local_dir, local_files_only=True)
        self.model.to(self.device, dtype=self.dtype)
        self.model.eval()
        self.ph_vocab: dict[str, int] = self.tokenizer.vocab["phonemes"]
        self.id_to_ph: dict[int, str] = self.tokenizer.id_to_vocab["phonemes"]

    @torch.no_grad()
    def decode_greedy_phonemes(self, wave: np.ndarray, sr: int = TARGET_SR) -> dict:
        """Run unforced Muaalem v3.2 greedy phoneme decode + frame probabilities."""
        if sr != TARGET_SR:
            wave = librosa.resample(wave, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
        features = self.processor([wave], sampling_rate=TARGET_SR, return_tensors="pt")
        features = {k: v.to(self.device, dtype=self.dtype) for k, v in features.items()}
        outs = self.model(**features, return_dict=False)[0]
        ph_probs = torch.softmax(outs["phonemes"].float().cpu(), dim=-1)
        greedy_units = phonemes_level_greedy_decode(ph_probs, self.id_to_ph)
        num_frames = int(ph_probs.shape[1])
        audio_dur = len(wave) / float(TARGET_SR)
        return {
            "greedy_phonemes": greedy_units[0].text,
            "num_frames": num_frames,
            "frame_duration_sec": audio_dur / max(1, num_frames),
            "ph_probs": ph_probs[0].numpy(),
            "ghonna_probs": torch.softmax(outs["ghonna"].float().cpu(), dim=-1)[0].numpy(),
            "shidda_probs": torch.softmax(outs["shidda_or_rakhawa"].float().cpu(), dim=-1)[0].numpy(),
        }

    @torch.no_grad()
    def align_utterance(
        self,
        wave: np.ndarray,
        sr: int,
        phonemes_nospace: str,
        phoneme_idx: int,
        phoneme_span_len: int,
        return_spans: bool = False,
    ) -> dict:
        """Align reference phoneme sequence to waveform and extract target Meem boundaries."""
        if sr != TARGET_SR:
            wave = librosa.resample(wave, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)

        t0 = time.perf_counter()
        features = self.processor([wave], sampling_rate=TARGET_SR, return_tensors="pt")
        features = {k: v.to(self.device, dtype=self.dtype) for k, v in features.items()}
        outs = self.model(**features, return_dict=False)[0]
        if self.device == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        ph_probs = torch.softmax(outs["phonemes"].float().cpu(), dim=-1)
        log_probs = torch.log_softmax(outs["phonemes"].float().cpu(), dim=-1)
        num_frames = int(log_probs.shape[1])
        audio_dur = len(wave) / float(TARGET_SR)
        frame_dur = audio_dur / num_frames

        # Unforced greedy phoneme decode for alignment sanity comparison.
        greedy_units = phonemes_level_greedy_decode(ph_probs, self.id_to_ph)
        greedy_ph = greedy_units[0].text

        target_ids = [self.ph_vocab[ch] for ch in phonemes_nospace]
        if any(tid <= 0 for tid in target_ids):
            raise ValueError("Found blank/unknown phoneme token in reference sequence")
        if num_frames < len(target_ids):
            raise ValueError(f"Frame count T={num_frames} shorter than targets L={len(target_ids)}")

        targets_tensor = torch.tensor([target_ids], dtype=torch.int32)
        aligned_tokens, aligned_scores = F.forced_align(log_probs, targets_tensor, blank=0)
        spans = F.merge_tokens(aligned_tokens[0], aligned_scores[0].exp())
        if len(spans) != len(target_ids) or [s.token for s in spans] != target_ids:
            raise RuntimeError(
                f"Forced alignment span mismatch: got {len(spans)} vs expected {len(target_ids)}"
            )

        meem_spans = spans[phoneme_idx : phoneme_idx + phoneme_span_len]
        m_start_frame = int(meem_spans[0].start)
        m_end_frame = int(meem_spans[-1].end)

        prev_span = spans[phoneme_idx - 1] if phoneme_idx > 0 else None
        next_span = spans[phoneme_idx + phoneme_span_len] if (phoneme_idx + phoneme_span_len) < len(spans) else None

        raw_start_sec = m_start_frame * frame_dur
        raw_end_sec = m_end_frame * frame_dur
        raw_start_smp = int(round(raw_start_sec * TARGET_SR))
        raw_end_smp = int(round(raw_end_sec * TARGET_SR))
        zcr_start_smp = snap_to_zero_crossing(wave, raw_start_smp, max_shift_samples=160)
        zcr_end_smp = snap_to_zero_crossing(wave, raw_end_smp, max_shift_samples=160)
        if zcr_end_smp <= zcr_start_smp:
            zcr_start_smp, zcr_end_smp = raw_start_smp, raw_end_smp

        # Frame-level unforced posteriors across [m_start_frame, m_end_frame)
        f0 = max(0, m_start_frame)
        f1 = min(num_frames, max(f0 + 1, m_end_frame))
        id_meem = self.ph_vocab["م"]
        id_ikhfa = self.ph_vocab["۾"]
        p_meem_mean = float(ph_probs[0, f0:f1, id_meem].mean())
        p_ikhfa_mean = float(ph_probs[0, f0:f1, id_ikhfa].mean())
        p_meem_max = float(ph_probs[0, f0:f1, id_meem].max())
        p_ikhfa_max = float(ph_probs[0, f0:f1, id_ikhfa].max())

        ghonna_probs = torch.softmax(outs["ghonna"].float().cpu(), dim=-1)[0, f0:f1]
        shidda_probs = torch.softmax(outs["shidda_or_rakhawa"].float().cpu(), dim=-1)[0, f0:f1]
        g_maghnoon_id = self.tokenizer.vocab["ghonna"][SIFAT_ATTR_TO_ARABIC["maghnoon"]]
        s_between_id = self.tokenizer.vocab["shidda_or_rakhawa"][SIFAT_ATTR_TO_ARABIC["between"]]
        s_rikhw_id = self.tokenizer.vocab["shidda_or_rakhawa"][SIFAT_ATTR_TO_ARABIC["rikhw"]]

        meem_conf = float(np.mean([s.score for s in meem_spans]))
        utt_conf = float(np.mean([s.score for s in spans]))
        acoustics = compute_meem_acoustics(wave[zcr_start_smp:zcr_end_smp], TARGET_SR)

        out_dict = {
            "inference_ms": round(infer_ms, 2),
            "device": self.device,
            "audio_duration_sec": round(audio_dur, 4),
            "num_frames": num_frames,
            "frame_duration_sec": frame_dur,
            "frame_duration_ms": round(frame_dur * 1000.0, 2),
            "num_target_tokens": len(target_ids),
            "prev_phoneme": self.id_to_ph[prev_span.token] if prev_span else None,
            "prev_start_sec": round(prev_span.start * frame_dur, 4) if prev_span else None,
            "prev_end_sec": round(prev_span.end * frame_dur, 4) if prev_span else None,
            "meem_token": "".join(self.id_to_ph[s.token] for s in meem_spans),
            "meem_start_frame": m_start_frame,
            "meem_end_frame": m_end_frame,
            "meem_start_sec_raw": round(raw_start_sec, 4),
            "meem_end_sec_raw": round(raw_end_sec, 4),
            "meem_start_sec_zcr": round(zcr_start_smp / TARGET_SR, 4),
            "meem_end_sec_zcr": round(zcr_end_smp / TARGET_SR, 4),
            "meem_duration_ms_raw": round((raw_end_sec - raw_start_sec) * 1000.0, 2),
            "meem_duration_ms_zcr": acoustics["duration_ms"],
            "next_phoneme": self.id_to_ph[next_span.token] if next_span else None,
            "next_start_sec": round(next_span.start * frame_dur, 4) if next_span else None,
            "next_end_sec": round(next_span.end * frame_dur, 4) if next_span else None,
            "meem_alignment_confidence": round(meem_conf, 4),
            "utterance_alignment_confidence": round(utt_conf, 4),
            "acoustics": acoustics,
            "unforced_posteriors_on_window": {
                "p_meem_mean": round(p_meem_mean, 4),
                "p_ikhfa_mean": round(p_ikhfa_mean, 4),
                "p_meem_max": round(p_meem_max, 4),
                "p_ikhfa_max": round(p_ikhfa_max, 4),
                "p_ghonna_maghnoon_mean": round(float(ghonna_probs[:, g_maghnoon_id].mean()), 4),
                "p_shidda_between_mean": round(float(shidda_probs[:, s_between_id].mean()), 4),
                "p_shidda_rikhw_mean": round(float(shidda_probs[:, s_rikhw_id].mean()), 4),
            },
            "greedy_phonemes": greedy_ph,
            "greedy_phonemes_exact_match": greedy_ph == phonemes_nospace,
            "greedy_phonemes_len": len(greedy_ph),
            "ref_phonemes_len": len(phonemes_nospace),
        }
        if return_spans:
            out_dict["spans"] = [
                {
                    "start": int(s.start),
                    "end": int(s.end),
                    "token": int(s.token),
                    "score": float(s.score),
                }
                for s in spans
            ]
        return out_dict


def pick_poc_candidates(df: pd.DataFrame) -> list[dict]:
    """Select 4 clean verified occurrences (2 from moshaf 0.0, 2 from moshaf 8.0)."""
    clean = df[
        (df["is_clean_segment"] == True)
        & (df["phoneme_verified"] == True)
        & (df["is_single_ayah"] == True)
        & (df["prev_vowel"] == "damma")
        & (df["duration_seconds"] >= 2.0)
        & (df["duration_seconds"] <= 15.0)
    ].copy()

    chosen: list[dict] = []
    for mid in ["0.0", "8.0"]:
        sub = clean[clean["moshaf_id"].astype(str) == mid]
        iz = sub[(sub["rule"] == "izhar_shafawi") & (sub["is_labial_next"] == True)]
        if iz.empty:
            iz = sub[sub["rule"] == "izhar_shafawi"]
        ik = sub[sub["rule"] == "ikhfa_shafawi"]

        # Prefer an Izhar and Ikhfa sharing the same parquet_file & row_group_idx to minimize transfer.
        iz_groups = set(zip(iz["parquet_file"], iz["row_group_idx"]))
        ik_same_rg = ik[ik.apply(lambda r: (r["parquet_file"], r["row_group_idx"]) in iz_groups, axis=1)]
        if not ik_same_rg.empty:
            ik_row = ik_same_rg.iloc[0]
            iz_row = iz[
                (iz["parquet_file"] == ik_row["parquet_file"])
                & (iz["row_group_idx"] == ik_row["row_group_idx"])
            ].iloc[0]
        else:
            iz_row = iz.iloc[0]
            ik_row = ik.iloc[0]

        chosen.append(iz_row.to_dict())
        chosen.append(ik_row.to_dict())
    return chosen


def run_poc(logger: logging.Logger) -> None:
    """Fetch 4 audio rows only, save WAVs, run forced alignment, and log results."""
    POC_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    occ_path = META_DIR / "tajweed_occurrences.csv"
    df = pd.read_csv(occ_path, dtype={"moshaf_id": str, "segment_index": str})
    candidates = pick_poc_candidates(df)
    logger.info("Selected %d POC utterances across moshafs 0.0 and 8.0", len(candidates))

    # Group by (parquet_file, row_group_idx) so each row group is fetched at most once.
    grouped: dict[tuple[str, int], list[dict]] = {}
    for c in candidates:
        key = (str(c["parquet_file"]), int(c["row_group_idx"]))
        grouped.setdefault(key, []).append(c)

    audio_bytes_map: dict[str, tuple[bytes, str | None]] = {}
    total_poc_transfer = 0
    for (pfile, rg_idx), items in grouped.items():
        row_indices = sorted({int(it["row_in_rg"]) for it in items})
        rows_map, st = fetch_rows_audio_from_rg(pfile, rg_idx, row_indices)
        total_poc_transfer += st["bytes_transferred"]
        logger.info(
            "Fetched RG %d from %s (%d rows) | transfer=%.2f MB",
            rg_idx,
            pfile,
            len(row_indices),
            st["bytes_transferred"] / 1e6,
        )
        for it in items:
            audio_bytes_map[it["occurrence_id"]] = rows_map[int(it["row_in_rg"])]

    aligner = MuaalemForcedAligner(MODEL_REPO_ID, local_files_only=True)
    logger.info("Loaded MuaalemForcedAligner on %s (%s)", aligner.device, aligner.dtype)

    results = []
    for c in candidates:
        oid = c["occurrence_id"]
        raw_bytes, orig_path = audio_bytes_map[oid]
        wave, orig_sr, fmt = decode_audio_bytes(raw_bytes, TARGET_SR)
        wav_name = f"{c['moshaf_id']}_{c['rule']}_{c['sura_idx']}_{c['aya_idx']}_{c['segment_index']}.wav"
        wav_path = POC_AUDIO_DIR / wav_name
        sf.write(wav_path, wave, TARGET_SR, subtype="PCM_16")

        align_out = aligner.align_utterance(
            wave=wave,
            sr=TARGET_SR,
            phonemes_nospace=str(c["phonemes_nospace"]),
            phoneme_idx=int(c["phoneme_idx"]),
            phoneme_span_len=int(c["phoneme_span_len"]),
        )
        rec = {
            "occurrence_id": oid,
            "rule": c["rule"],
            "moshaf_id": c["moshaf_id"],
            "reciter_id": int(c["reciter_id"]),
            "reciter_english_name": c["reciter_english_name"],
            "sura_idx": int(c["sura_idx"]),
            "aya_idx": int(c["aya_idx"]),
            "segment_index": c["segment_index"],
            "word_uthmani": c["word_uthmani"],
            "next_word_uthmani": c["next_word_uthmani"],
            "prev_vowel": c["prev_vowel"],
            "next_letter": c["next_letter"],
            "embedded_container_format": fmt,
            "embedded_sample_rate": orig_sr,
            "embedded_orig_path": orig_path,
            "saved_wav_path": str(wav_path),
            "alignment": align_out,
        }
        results.append(rec)
        logger.info(
            "POC %s (%s %d:%d %s): dur=%.1fms (zcr=%.1fms) | conf=%.3f | nasal=%.3f | p_meem=%.3f p_ikhfa=%.3f | infer=%.1fms",
            c["moshaf_id"],
            c["rule"],
            c["sura_idx"],
            c["aya_idx"],
            c["word_uthmani"],
            align_out["meem_duration_ms_raw"],
            align_out["meem_duration_ms_zcr"],
            align_out["meem_alignment_confidence"],
            align_out["acoustics"]["low_freq_nasal_ratio_lt600hz"],
            align_out["unforced_posteriors_on_window"]["p_meem_mean"],
            align_out["unforced_posteriors_on_window"]["p_ikhfa_mean"],
            align_out["inference_ms"],
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo_id": MODEL_REPO_ID,
        "device": aligner.device,
        "poc_bytes_transferred": total_poc_transfer,
        "poc_mb_transferred": round(total_poc_transfer / 1e6, 2),
        "num_utterances": len(results),
        "results": results,
    }
    out_json = META_DIR / "alignment_poc_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved POC results to %s", out_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Muaalem CTC Forced Aligner")
    parser.add_argument("--poc", action="store_true", help="Run 4-utterance alignment POC only.")
    args = parser.parse_args()
    logger = setup_logging()
    if args.poc:
        run_poc(logger)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
