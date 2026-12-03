"""Localhost web app for live Base Model vs. 24-Layer LoRA ghunnah duration testing.

Runs on http://127.0.0.1:7865 with zero extra web-framework dependencies:
  - Live browser microphone recording (Web Audio API -> 16 kHz mono WAV)
  - Audio file upload (.wav, .flac, .mp3, .ogg, .m4a)
  - Built-in sample pair browser from outputs/ghunnah_duration_dataset/sample_listening_pairs
  - Optional Surah:Ayah reference lookup via quran_transcript
  - Side-by-side Base Model vs. 24-Layer LoRA CTC decoding & ghunnah count breakdown
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor
from quran_transcript import Aya, MoshafAttributes, quran_phonetizer

from quran_muaalem.ghunnah_lora.eval_metrics import (
    EmittedToken,
    compute_cer,
    decode_phonemes_with_spans,
)
from quran_muaalem.ghunnah_lora.lora_model import load_ghunnah_lora_model
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer

logger = logging.getLogger("ghunnah_demo")

TARGET_SR = 16000
GHUNNAH_SYMBOLS = {"ن", "م", "ں", "۾", "ي", "و"}
SYMBOL_TO_CONSONANT = {"ن": "ن", "ں": "ن", "ي": "ن", "و": "ن", "م": "م", "۾": "م"}
DEFAULT_NORMAL_COUNT = {"ن": 4, "م": 4, "ں": 3, "۾": 3, "ي": 3, "و": 3}


def extract_all_ghunnah_runs(
    emitted: list[EmittedToken],
) -> list[dict[str, Any]]:
    """Extract all ghunnah-like contiguous symbol runs from greedy CTC output."""
    runs: list[dict[str, Any]] = []
    i = 0
    n = len(emitted)
    while i < n:
        ch = emitted[i].char
        j = i + 1
        while j < n and emitted[j].char == ch:
            j += 1
        cnt = j - i
        # Include any run of >=3 for ي/و (idgham naqis) or >=2 for ن/م/ں/۾
        if (ch in {"ن", "م", "ں", "۾"} and cnt >= 2) or (ch in {"ي", "و"} and cnt >= 3):
            start_s = emitted[i].start_sec
            end_s = emitted[j - 1].end_sec
            expected_norm = DEFAULT_NORMAL_COUNT[ch]
            status = "overlong" if cnt >= expected_norm + 1 else (
                "normal" if cnt >= expected_norm - 1 else "short"
            )
            runs.append(
                {
                    "symbol": ch,
                    "consonant": SYMBOL_TO_CONSONANT[ch],
                    "count": cnt,
                    "expected_normal": expected_norm,
                    "status": status,
                    "start_sec": round(start_s, 3),
                    "end_sec": round(end_s, 3),
                    "duration_ms": round((end_s - start_s) * 1000.0, 1),
                    "text": ch * cnt,
                }
            )
        i = j
    return runs


def pair_base_and_lora_runs(
    base_runs: list[dict[str, Any]],
    lora_runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Align Base and LoRA detected ghunnah runs by symbol and temporal overlap."""
    used_base: set[int] = set()
    rows: list[dict[str, Any]] = []

    for lr in lora_runs:
        best_idx = -1
        best_score = -1e9
        for bi, br in enumerate(base_runs):
            if bi in used_base or br["symbol"] != lr["symbol"]:
                continue
            ov = max(0.0, min(br["end_sec"], lr["end_sec"]) - max(br["start_sec"], lr["start_sec"]))
            dist = abs(0.5 * (br["start_sec"] + br["end_sec"]) - 0.5 * (lr["start_sec"] + lr["end_sec"]))
            if ov > 0 or dist < 0.35:
                score = ov - dist
                if score > best_score:
                    best_score = score
                    best_idx = bi

        br_match = base_runs[best_idx] if best_idx >= 0 else None
        if best_idx >= 0:
            used_base.add(best_idx)

        base_cnt = br_match["count"] if br_match else 0
        lora_cnt = lr["count"]
        exp_norm = lr["expected_normal"]
        rows.append(
            {
                "symbol": lr["symbol"],
                "consonant": lr["consonant"],
                "start_sec": lr["start_sec"],
                "end_sec": lr["end_sec"],
                "duration_ms": lr["duration_ms"],
                "expected_normal": exp_norm,
                "base_count": base_cnt,
                "lora_count": lora_cnt,
                "delta": lora_cnt - base_cnt,
                "lora_verdict": (
                    "Overlong (+Extended)"
                    if lora_cnt >= exp_norm + 1
                    else ("Normal" if lora_cnt >= exp_norm - 1 else "Short")
                ),
            }
        )

    for bi, br in enumerate(base_runs):
        if bi in used_base:
            continue
        rows.append(
            {
                "symbol": br["symbol"],
                "consonant": br["consonant"],
                "start_sec": br["start_sec"],
                "end_sec": br["end_sec"],
                "duration_ms": br["duration_ms"],
                "expected_normal": br["expected_normal"],
                "base_count": br["count"],
                "lora_count": 0,
                "delta": -br["count"],
                "lora_verdict": "Missed / Short",
            }
        )

    rows.sort(key=lambda r: r["start_sec"])
    return rows


class GhunnahComparisonEngine:
    """Holds one shared base model + 24-layer LoRA adapter for instant Base vs LoRA inference."""

    def __init__(self, base_model: str, adapter_dir: Path, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.dtype = (
            torch.bfloat16
            if device.startswith("cuda") and torch.cuda.is_bf16_supported()
            else (torch.float16 if device.startswith("cuda") else torch.float32)
        )
        self.lock = threading.Lock()

        logger.info("Loading model %s + LoRA %s on %s (%s)...", base_model, adapter_dir, self.device, self.dtype)
        self.model = load_ghunnah_lora_model(
            adapter_dir, base_model_name_or_path=base_model, dtype=self.dtype
        )
        self.model.to(self.device)
        self.model.eval()

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(base_model)
        tok = MultiLevelTokenizer(base_model).level_to_tokenizer["phonemes"]
        self.id_to_token: dict[int, str] = {v: k for k, v in tok.vocab["phonemes"].items()}
        logger.info("Engine ready on %s!", self.device)

    @staticmethod
    def _load_audio_bytes(raw: bytes) -> tuple[np.ndarray, int]:
        try:
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
        except Exception:
            wav, sr = librosa.load(io.BytesIO(raw), sr=TARGET_SR, mono=True)
        wav = np.asarray(wav, dtype=np.float32)
        if sr != TARGET_SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
            sr = TARGET_SR
        return wav, sr

    @torch.inference_mode()
    def _decode_once(self, feats: dict[str, torch.Tensor], dur_sec: float) -> tuple[str, list[EmittedToken]]:
        with torch.amp.autocast(
            device_type="cuda" if self.device.startswith("cuda") else "cpu",
            dtype=self.dtype,
            enabled=self.device.startswith("cuda"),
        ):
            out = self.model(
                input_features=feats["input_features"],
                attention_mask=feats["attention_mask"],
                return_dict=True,
            )
            logits = out.logits["phonemes"]
        pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()
        return decode_phonemes_with_spans(pred_ids, self.id_to_token, duration_sec=dur_sec, blank_id=0)

    def analyze_bytes(self, raw_audio: bytes, ref_uthmani: str = "") -> dict[str, Any]:
        t0 = time.time()
        wav, sr = self._load_audio_bytes(raw_audio)
        dur_sec = len(wav) / float(sr)
        if dur_sec < 0.05:
            raise ValueError("Audio clip is too short (< 50 ms).")

        feats_raw = self.feature_extractor(wav, sampling_rate=TARGET_SR, return_tensors="pt")
        feats = {
            "input_features": feats_raw["input_features"].to(self.device, dtype=self.dtype),
            "attention_mask": feats_raw["attention_mask"].to(self.device, dtype=torch.long),
        }

        with self.lock:
            with self.model.disable_adapter():
                base_text, base_emitted = self._decode_once(feats, dur_sec)
            lora_text, lora_emitted = self._decode_once(feats, dur_sec)

        base_runs = extract_all_ghunnah_runs(base_emitted)
        lora_runs = extract_all_ghunnah_runs(lora_emitted)
        paired = pair_base_and_lora_runs(base_runs, lora_runs)

        ref_phonemes = ""
        base_cer = None
        lora_cer = None
        if ref_uthmani.strip():
            try:
                moshaf = MoshafAttributes(rewaya="hafs")
                ph_out = quran_phonetizer(ref_uthmani.strip(), moshaf, remove_spaces=True)
                ref_phonemes = ph_out.phonemes
                base_cer = round(100.0 * compute_cer(ref_phonemes, base_text), 2)
                lora_cer = round(100.0 * compute_cer(ref_phonemes, lora_text), 2)
            except Exception as exc:
                logger.warning("Reference phonetizer failed: %s", exc)

        overlong_count = sum(1 for r in paired if "Overlong" in r["lora_verdict"])
        return {
            "duration_sec": round(dur_sec, 3),
            "inference_ms": round((time.time() - t0) * 1000.0, 1),
            "base_phonemes": base_text,
            "lora_phonemes": lora_text,
            "ref_phonemes": ref_phonemes,
            "base_cer_pct": base_cer,
            "lora_cer_pct": lora_cer,
            "ghunnah_runs": paired,
            "overlong_detected_count": overlong_count,
        }


def list_sample_pairs(sample_dir: Path) -> list[dict[str, Any]]:
    if not sample_dir.exists():
        return []
    items = []
    for folder in sorted(sample_dir.iterdir()):
        if not folder.is_dir():
            continue
        norm_p = folder / "A_normal_spliced.wav"
        ext_p = folder / "B_extended_plus2.wav"
        info_p = folder / "pair_info.txt"
        if norm_p.exists() and ext_p.exists():
            info_txt = info_p.read_text(encoding="utf-8") if info_p.exists() else ""
            uth = ""
            m = re.search(r"Uthmani\s*:\s*(.+)", info_txt)
            if m:
                uth = m.group(1).strip()
            items.append(
                {
                    "id": folder.name,
                    "normal_file": f"{folder.name}/A_normal_spliced.wav",
                    "extended_file": f"{folder.name}/B_extended_plus2.wav",
                    "uthmani": uth,
                    "info": info_txt,
                }
            )
    return items


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Quran Muaalem — 24-Layer LoRA Ghunnah Duration Tester</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --accent: #38bdf8; --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 24px 18px 60px; }
  h1 { margin: 0 0 6px; font-size: 1.55rem; }
  .sub { color: var(--muted); margin: 0 0 22px; font-size: 0.95rem; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 16px; }
  .card h2 { margin: 0 0 12px; font-size: 1.05rem; color: var(--accent); }
  button {
    background: #2563eb; color: #fff; border: none; border-radius: 8px;
    padding: 9px 15px; font-weight: 600; cursor: pointer; font-size: 0.9rem;
  }
  button:hover { filter: brightness(1.1); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  button.rec { background: #dc2626; }
  button.sec { background: #334155; }
  button.green { background: #16a34a; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  input[type=text], input[type=number], select {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.9rem;
  }
  .arabic {
    font-family: "Amiri", "Traditional Arabic", "Segoe UI", serif;
    direction: rtl; text-align: right; font-size: 1.35rem; line-height: 1.85;
    background: #0b1220; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 14px; word-break: break-word;
  }
  .hl-over { background: rgba(239, 68, 68, 0.32); border-bottom: 2px solid var(--red); border-radius: 4px; padding: 0 2px; }
  .hl-norm { background: rgba(34, 197, 94, 0.25); border-bottom: 2px solid var(--green); border-radius: 4px; padding: 0 2px; }
  table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .badge { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.8rem; font-weight: 700; }
  .b-over { background: rgba(239,68,68,.22); color: #fca5a5; border: 1px solid var(--red); }
  .b-norm { background: rgba(34,197,94,.22); color: #86efac; border: 1px solid var(--green); }
  .b-short { background: rgba(245,158,11,.22); color: #fcd34d; border: 1px solid var(--amber); }
  .status { color: var(--muted); font-size: 0.88rem; margin-top: 8px; }
  audio { width: 100%; margin-top: 10px; height: 36px; }
  .pill { font-size: 0.82rem; color: var(--muted); background: #0f172a; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); }
</style>
</head>
<body>
<div class="wrap">
  <h1>Quran Muaalem — 24-Layer LoRA Ghunnah Duration Tester</h1>
  <p class="sub">Compare the untouched Base CTC model vs. the 24-layer LoRA model (<code>best_checkpoint</code>) live on your microphone, uploaded audio, or paired dataset samples.</p>

  <div class="grid">
    <div class="card">
      <h2>1. Record or Upload Audio</h2>
      <div class="row">
        <button id="btnRec" class="rec">● Start Recording</button>
        <button id="btnStop" class="sec" disabled>■ Stop & Analyze</button>
        <input id="fileInput" type="file" accept="audio/*" />
        <button id="btnUpload" class="green">Analyze Uploaded File</button>
      </div>
      <audio id="player" controls></audio>
      <div id="status" class="status">Ready. Record yourself reciting an ayah with normal vs. stretched ghunnah (e.g. إِنَّا أَعْطَيْنَاكَ or ثُمَّ), or pick a paired sample on the right.</div>
    </div>

    <div class="card">
      <h2>2. Test Built-In Paired Samples (Normal vs. Extended +2)</h2>
      <div class="row" style="margin-bottom:10px;">
        <select id="sampleSelect" style="flex:1; min-width:220px;"></select>
      </div>
      <div class="row">
        <button id="btnLoadNorm" class="sec">▶ Analyze A: Normal Spliced</button>
        <button id="btnLoadExt" class="green">▶ Analyze B: Extended (+2)</button>
      </div>
      <div style="margin-top:14px;">
        <div class="row">
          <span class="pill">Optional Surah:Ayah Reference</span>
          <input id="suraIn" type="number" min="1" max="114" placeholder="Sura (e.g. 108)" style="width:120px;" />
          <input id="ayaIn" type="number" min="1" max="286" placeholder="Aya (e.g. 1)" style="width:110px;" />
          <button id="btnFetchAya" class="sec">Load Ayah Text</button>
        </div>
        <input id="uthmaniInput" type="text" placeholder="Optional Uthmani text (for CER & reference phonemes)" style="width:100%; margin-top:8px; direction:rtl;" />
      </div>
    </div>
  </div>

  <div class="card" id="resultsCard" style="display:none;">
    <div class="row" style="justify-content:space-between; margin-bottom:10px;">
      <h2 style="margin:0;">3. Side-by-Side Comparison: Base Model vs. 24-Layer LoRA</h2>
      <div class="row">
        <span id="metaDur" class="pill"></span>
        <span id="metaTime" class="pill"></span>
        <span id="metaVerdict" class="pill"></span>
      </div>
    </div>

    <div class="grid">
      <div>
        <div class="status" style="margin-bottom:4px;">Base Model (<code>obadx/muaalem-model-v3_2</code>) <span id="baseCer"></span></div>
        <div id="baseOut" class="arabic"></div>
      </div>
      <div>
        <div class="status" style="margin-bottom:4px;">24-Layer LoRA Model (<code>best_checkpoint</code>) <span id="loraCer"></span></div>
        <div id="loraOut" class="arabic"></div>
      </div>
    </div>

    <div id="refWrap" style="margin-top:12px; display:none;">
      <div class="status" style="margin-bottom:4px;">Expected Normal Reference Phonemes</div>
      <div id="refOut" class="arabic"></div>
    </div>

    <h2 style="margin-top:18px;">Detected Ghunnah Spans (ن & م)</h2>
    <table>
      <thead>
        <tr>
          <th>Symbol</th>
          <th>Consonant</th>
          <th>Time Span</th>
          <th>Duration</th>
          <th>Expected Normal</th>
          <th>Base Count</th>
          <th>LoRA Count</th>
          <th>Delta</th>
          <th>LoRA Verdict</th>
        </tr>
      </thead>
      <tbody id="runsBody"></tbody>
    </table>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let samples = [];

function highlightGhunnah(text) {
  if (!text) return "<span style='color:#64748b'>(empty)</span>";
  const esc = text.replace(/&/g,"&amp;").replace(/</g,"&lt;");
  return esc.replace(/([نمں۾])\1{1,}|([يو])\2{2,}/g, (m) => {
    const ch = m[0];
    const exp = (ch === "ن" || ch === "م") ? 4 : 3;
    const cls = m.length >= exp + 1 ? "hl-over" : "hl-norm";
    return `<span class="${cls}" title="${ch} x ${m.length}">${m}</span>`;
  });
}

function renderResult(data) {
  $("resultsCard").style.display = "block";
  $("metaDur").textContent = `Audio: ${data.duration_sec}s`;
  $("metaTime").textContent = `Inference (both models): ${data.inference_ms} ms`;
  $("metaVerdict").textContent = data.overlong_detected_count > 0
    ? `⚠️ ${data.overlong_detected_count} Overlong Ghunnah Detected`
    : `✓ No Overlong Ghunnah Detected`;

  $("baseOut").innerHTML = highlightGhunnah(data.base_phonemes);
  $("loraOut").innerHTML = highlightGhunnah(data.lora_phonemes);
  $("baseCer").textContent = data.base_cer_pct !== null ? `(CER: ${data.base_cer_pct}%)` : "";
  $("loraCer").textContent = data.lora_cer_pct !== null ? `(CER: ${data.lora_cer_pct}%)` : "";

  if (data.ref_phonemes) {
    $("refWrap").style.display = "block";
    $("refOut").innerHTML = highlightGhunnah(data.ref_phonemes);
  } else {
    $("refWrap").style.display = "none";
  }

  const tb = $("runsBody");
  tb.innerHTML = "";
  if (!data.ghunnah_runs.length) {
    tb.innerHTML = `<tr><td colspan="9" style="color:#94a3b8;">No ghunnah runs detected in this audio.</td></tr>`;
    return;
  }
  for (const r of data.ghunnah_runs) {
    const cls = r.lora_verdict.includes("Overlong") ? "b-over" : (r.lora_verdict === "Normal" ? "b-norm" : "b-short");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td style="font-size:1.2rem;">${r.symbol}</td>
      <td style="font-size:1.1rem;">${r.consonant}</td>
      <td>${r.start_sec.toFixed(2)}s – ${r.end_sec.toFixed(2)}s</td>
      <td>${r.duration_ms} ms</td>
      <td>${r.expected_normal}</td>
      <td><b>${r.base_count}</b></td>
      <td><b>${r.lora_count}</b></td>
      <td>${r.delta >= 0 ? "+" + r.delta : r.delta}</td>
      <td><span class="badge ${cls}">${r.lora_verdict}</span></td>
    `;
    tb.appendChild(tr);
  }
}

async function sendAudioBlob(blob, label) {
  $("status").textContent = `Analyzing ${label}...`;
  $("player").src = URL.createObjectURL(blob);
  const uth = encodeURIComponent($("uthmaniInput").value || "");
  const resp = await fetch(`/api/analyze?uthmani=${uth}`, { method: "POST", body: blob });
  const data = await resp.json();
  if (!resp.ok) {
    $("status").textContent = `Error: ${data.error || resp.statusText}`;
    return;
  }
  $("status").textContent = `Done analyzing ${label} (${data.inference_ms} ms).`;
  renderResult(data);
}

// Load sample list
fetch("/api/samples").then(r => r.json()).then(list => {
  samples = list;
  const sel = $("sampleSelect");
  sel.innerHTML = "";
  for (const s of list) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.id;
    sel.appendChild(opt);
  }
  if (!list.length) {
    const opt = document.createElement("option");
    opt.textContent = "(No sample pairs found)";
    sel.appendChild(opt);
  }
});

async function runSample(kind) {
  const id = $("sampleSelect").value;
  const s = samples.find(x => x.id === id);
  if (!s) return;
  $("uthmaniInput").value = s.uthmani || "";
  const file = kind === "normal" ? s.normal_file : s.extended_file;
  const resp = await fetch(`/api/sample_audio?file=${encodeURIComponent(file)}`);
  const blob = await resp.blob();
  await sendAudioBlob(blob, `${id} (${kind})`);
}
$("btnLoadNorm").onclick = () => runSample("normal");
$("btnLoadExt").onclick = () => runSample("extended");

$("btnFetchAya").onclick = async () => {
  const s = $("suraIn").value, a = $("ayaIn").value;
  if (!s || !a) return;
  const resp = await fetch(`/api/aya?sura=${s}&aya=${a}`);
  const data = await resp.json();
  if (data.uthmani) {
    $("uthmaniInput").value = data.uthmani;
    $("status").textContent = `Loaded Surah ${s}, Ayah ${a}.`;
  } else {
    $("status").textContent = `Could not load Surah ${s}:${a} (${data.error || "invalid"}).`;
  }
};

$("btnUpload").onclick = async () => {
  const f = $("fileInput").files[0];
  if (!f) { $("status").textContent = "Please choose an audio file first."; return; }
  await sendAudioBlob(f, f.name);
};

// Pure Web Audio API 16 kHz PCM WAV Recorder (works in Chrome/Edge/Firefox, no ffmpeg needed)
let audioCtx = null, micStream = null, processor = null, chunks = [], recSr = 16000;

function encodeWav(samplesFloat32, sampleRate) {
  // Downsample to 16 kHz if browser captured at 44.1/48 kHz
  let data = samplesFloat32;
  if (sampleRate !== 16000) {
    const ratio = sampleRate / 16000;
    const newLen = Math.floor(data.length / ratio);
    const out = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      out[i] = data[Math.floor(i * ratio)];
    }
    data = out;
    sampleRate = 16000;
  }
  const buf = new ArrayBuffer(44 + data.length * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + data.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, data.length * 2, true);
  let offset = 44;
  for (let i = 0; i < data.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, data[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

$("btnRec").onclick = async () => {
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    recSr = audioCtx.sampleRate;
    const src = audioCtx.createMediaStreamSource(micStream);
    processor = audioCtx.createScriptProcessor(4096, 1, 1);
    chunks = [];
    processor.onaudioprocess = (e) => {
      chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    src.connect(processor);
    processor.connect(audioCtx.destination);
    $("btnRec").disabled = true;
    $("btnStop").disabled = false;
    $("status").textContent = "🎙️ Recording... Recite now, then click 'Stop & Analyze'.";
  } catch (err) {
    $("status").textContent = "Microphone access error: " + err.message;
  }
};

$("btnStop").onclick = async () => {
  if (processor) processor.disconnect();
  if (micStream) micStream.getTracks().forEach(t => t.stop());
  if (audioCtx) await audioCtx.close();
  $("btnRec").disabled = false;
  $("btnStop").disabled = true;

  const totalLen = chunks.reduce((a, b) => a + b.length, 0);
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.length; }
  const wavBlob = encodeWav(merged, recSr);
  await sendAudioBlob(wavBlob, "Microphone Recording");
};
</script>
</body>
</html>
"""


def make_handler(engine: GhunnahComparisonEngine, sample_dir: Path):
    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), format % args)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/health":
                self._send_json({"status": "ok", "device": engine.device})
                return

            if parsed.path == "/api/samples":
                self._send_json(list_sample_pairs(sample_dir))
                return

            if parsed.path == "/api/sample_audio":
                qs = parse_qs(parsed.query)
                rel = qs.get("file", [""])[0]
                target = (sample_dir / rel).resolve()
                if not str(target).startswith(str(sample_dir.resolve())) or not target.exists():
                    self._send_json({"error": "Sample file not found"}, status=404)
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/aya":
                qs = parse_qs(parsed.query)
                try:
                    sura = int(qs["sura"][0])
                    aya = int(qs["aya"][0])
                    uth = Aya(sura, aya).get().uthmani
                    self._send_json({"sura": sura, "aya": aya, "uthmani": uth})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/analyze":
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    self._send_json({"error": "Empty audio body"}, status=400)
                    return
                raw = self.rfile.read(length)
                qs = parse_qs(parsed.query)
                uth = qs.get("uthmani", [""])[0]
                try:
                    res = engine.analyze_bytes(raw, ref_uthmani=uth)
                    self._send_json(res, status=200)
                except Exception as exc:
                    logger.exception("Analysis failed")
                    self._send_json({"error": str(exc)}, status=500)
                return
            self._send_json({"error": "Not found"}, status=404)

    return DemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run localhost Base vs 24-Layer LoRA ghunnah tester.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--base-model", type=str, default="obadx/muaalem-model-v3_2")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers" / "best_checkpoint",
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "ghunnah_duration_dataset" / "sample_listening_pairs",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    engine = GhunnahComparisonEngine(base_model=args.base_model, adapter_dir=args.adapter_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.sample_dir))
    logger.info("Listening on http://%s:%d", args.host, args.port)
    print(f"READY: http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
