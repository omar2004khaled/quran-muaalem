"""UI job manager and artifact readers for 24-layer LoRA fine-tuning & sample testing."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any


from ..data_paths import get_default_generated_dataset_dir

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_ghunnah_lora.py"
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_merged_ghunnah_model.py"
DEFAULT_DATASET_DIR = get_default_generated_dataset_dir(
    "ghunnah_duration_dataset", REPO_ROOT / "outputs" / "ghunnah_duration_dataset"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "joint_ghunnah_madd_lora_24layers"
_MULTILEN_GHUNNAH_DIR = REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers_multilen"
_LEGACY_OUTPUT_DIR = REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers"
DEFAULT_SAMPLE_DIR = DEFAULT_DATASET_DIR / "sample_listening_pairs"


def discover_lora_checkpoints(outputs_root: Path | None = None) -> list[str]:
    """Return sorted paths to valid PEFT LoRA checkpoint directories under ``outputs/``."""
    root = outputs_root or (REPO_ROOT / "outputs")
    if not root.exists():
        return []
    found: list[str] = []
    for cfg in sorted(root.glob("*/*/adapter_config.json")):
        found.append(str(cfg.parent))
    # Priority order: Joint Ghunnah+Madd -> Multi-Len Ghunnah -> Legacy Binary Ghunnah
    for preferred in (
        str(_LEGACY_OUTPUT_DIR / "best_checkpoint"),
        str(_MULTILEN_GHUNNAH_DIR / "best_checkpoint"),
        str(DEFAULT_OUTPUT_DIR / "best_checkpoint"),
    ):
        if preferred in found:
            found.remove(preferred)
            found.insert(0, preferred)
    return found


def list_sample_listening_pairs(sample_dir: Path | None = None) -> list[dict[str, Any]]:
    """Parse built-in Normal vs. Extended (+2) sample pairs for instant UI testing."""
    root = sample_dir or DEFAULT_SAMPLE_DIR
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        norm_p = folder / "A_normal_spliced.wav"
        ext_p = folder / "B_extended_plus2.wav"
        info_p = folder / "pair_info.txt"
        if not (norm_p.exists() and ext_p.exists()):
            continue
        info_txt = info_p.read_text(encoding="utf-8") if info_p.exists() else ""

        uth = ""
        m_uth = re.search(r"Uthmani\s*:\s*(.+)", info_txt)
        if m_uth:
            uth = m_uth.group(1).strip()

        sura, aya_start, aya_end = None, None, None
        m_sa = re.search(r"sura=(\d+)\s+aya=(\d+)-(\d+)", info_txt)
        if m_sa:
            sura = int(m_sa.group(1))
            aya_start = int(m_sa.group(2))
            aya_end = int(m_sa.group(3))

        ctx = ""
        m_ctx = re.search(r"Context level\s*:\s*(.+)", info_txt)
        if m_ctx:
            ctx = m_ctx.group(1).strip()

        gtype = ""
        m_gt = re.search(r"Ghunnah type\s*:\s*([^\s(]+)", info_txt)
        if m_gt:
            gtype = m_gt.group(1).strip()

        items.append(
            {
                "id": folder.name,
                "label": f"{folder.name} ({ctx} | {gtype})" if ctx else folder.name,
                "context_level": ctx,
                "ghunnah_type": gtype,
                "sura": sura,
                "aya_start": aya_start,
                "aya_end": aya_end,
                "uthmani": uth,
                "normal_wav": str(norm_p),
                "extended_wav": str(ext_p),
                "info": info_txt,
            }
        )
    return items


def read_training_artifacts(output_dir: str | Path) -> dict[str, Any]:
    """Read logs, epoch history, LoRA config, and Base-vs-LoRA report for an output directory."""
    out = Path(output_dir)
    history_rows: list[list[Any]] = []
    hist_path = out / "training_history.jsonl"
    if hist_path.exists():
        for line in hist_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                sel_score = rec.get("val_selection_score", rec.get("joint_score", 0.0))
                bin_or_3way = rec.get(
                    "val_overall_binary_acc",
                    rec.get("val_clean_3way", rec.get("madd_clean_3way", 0.0)),
                )
                exact_or_w1 = rec.get(
                    "val_overall_exact_acc",
                    rec.get("val_clean_within1", rec.get("madd_clean_w1", 0.0)),
                )
                if "val_pred_gap" in rec:
                    gap_or_mae = f"{float(rec['val_pred_gap']):+.3f}"
                elif "val_clean_mae" in rec:
                    gap_or_mae = f"MAE {float(rec['val_clean_mae']):.3f}"
                else:
                    gap_or_mae = f"MAE {float(rec.get('madd_clean_mae', 0.0)):.3f}"
                cer_val = rec.get("val_full_multi_cer", rec.get("madd_normal_cer", 0.0))
                history_rows.append(
                    [
                        rec.get("epoch"),
                        rec.get("global_step", "—"),
                        round(float(rec.get("train_loss", 0.0)), 4),
                        f"{100.0 * float(sel_score):.2f}%",
                        f"{100.0 * float(bin_or_3way):.2f}%",
                        f"{100.0 * float(exact_or_w1):.2f}%",
                        gap_or_mae,
                        f"{100.0 * float(cer_val):.2f}%",
                        f"{float(rec.get('peak_vram_gb', 0.0)):.2f} GB",
                        "Best" if rec.get("is_best") else "",
                    ]
                )
            except Exception:
                continue

    report_path = out / "comparison_report.txt"
    report_text = (
        report_path.read_text(encoding="utf-8", errors="replace")
        if report_path.exists()
        else "No comparison report yet. Start fine-tuning or point to an existing trained output folder."
    )

    log_path = out / "train.log"
    log_tail = ""
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-80:])

    lora_cfg_path = out / "lora_config_summary.json"
    lora_cfg = (
        json.loads(lora_cfg_path.read_text(encoding="utf-8"))
        if lora_cfg_path.exists()
        else None
    )

    comp_path = out / "comparison_metrics.json"
    comp_metrics = (
        json.loads(comp_path.read_text(encoding="utf-8"))
        if comp_path.exists()
        else None
    )

    best_ckpt = out / "best_checkpoint"
    has_best = (best_ckpt / "adapter_config.json").exists()
    merged_dir = out / "merged_model"
    has_merged = (merged_dir / "config.json").exists()

    return {
        "output_dir": str(out),
        "history_rows": history_rows,
        "report_text": report_text,
        "log_tail": log_tail,
        "lora_cfg": lora_cfg,
        "comparison_metrics": comp_metrics,
        "best_checkpoint": str(best_ckpt) if has_best else "",
        "has_merged": has_merged,
        "merged_dir": str(merged_dir) if has_merged else "",
    }


def build_train_command(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    base_model: str = "obadx/muaalem-model-v3_2",
    epochs: int = 4,
    samples_per_epoch: int = 2000,
    batch_size: int = 1,
    grad_accum_steps: int = 16,
    lr: float = 2e-4,
    head_lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    attn_only: bool = False,
    max_cer_degradation: float = 0.025,
    seed: int = 42,
    python_exe: str | None = None,
) -> list[str]:
    """Build the CLI command to invoke ``scripts/train_ghunnah_lora.py``."""
    cmd = [
        python_exe or sys.executable,
        str(TRAIN_SCRIPT),
        "--dataset-dir",
        str(dataset_dir),
        "--output-dir",
        str(output_dir),
        "--base-model",
        str(base_model),
        "--epochs",
        str(int(epochs)),
        "--samples-per-epoch",
        str(int(samples_per_epoch)),
        "--batch-size",
        str(int(batch_size)),
        "--grad-accum-steps",
        str(int(grad_accum_steps)),
        "--lr",
        str(float(lr)),
        "--head-lr",
        str(float(head_lr)),
        "--lora-r",
        str(int(lora_r)),
        "--lora-alpha",
        str(int(lora_alpha)),
        "--lora-dropout",
        str(float(lora_dropout)),
        "--max-cer-degradation",
        str(float(max_cer_degradation)),
        "--seed",
        str(int(seed)),
    ]
    if attn_only:
        cmd.append("--attn-only")
    return cmd


class TrainingJobManager:
    """Thread-safe manager for running LoRA fine-tuning subprocesses from the UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._state: str = "idle"
        self._output_dir: str = str(DEFAULT_OUTPUT_DIR)
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._exit_code: int | None = None
        self._stdout_tail: deque[str] = deque(maxlen=150)
        self._last_cmd: list[str] = []

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _drain_stream(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                with self._lock:
                    self._stdout_tail.append(line.rstrip("\r\n"))
        finally:
            code = proc.wait()
            with self._lock:
                self._exit_code = code
                self._finished_at = time.time()
                if self._state != "stopped":
                    self._state = "completed" if code == 0 else "failed"

    def start(self, cmd: list[str], output_dir: str | Path) -> tuple[bool, str]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False, "⚠️ A fine-tuning job is already running. Stop it first or wait for completion."

            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            self._output_dir = str(out_path)
            self._stdout_tail.clear()
            self._started_at = time.time()
            self._finished_at = None
            self._exit_code = None
            self._state = "running"
            self._last_cmd = list(cmd)

            env = os.environ.copy()
            env.setdefault("PYTHONUNBUFFERED", "1")
            env.setdefault("HF_HUB_DISABLE_XET", "1")

            self._proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            reader = threading.Thread(
                target=self._drain_stream,
                args=(self._proc,),
                daemon=True,
            )
            reader.start()
            return True, f"🚀 Fine-tuning started (PID {self._proc.pid}) -> {out_path}"

    def stop(self) -> str:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return "ℹ️ No fine-tuning job is currently running."
            self._state = "stopped"
            pid = self._proc.pid
            try:
                self._proc.terminate()
            except Exception as exc:
                return f"❌ Failed to stop PID {pid}: {exc}"
            return f"🛑 Stop signal sent to training job (PID {pid})."

    def snapshot(self, output_dir: str | Path | None = None) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None:
                poll = self._proc.poll()
                if poll is not None and self._state == "running":
                    self._exit_code = poll
                    self._finished_at = self._finished_at or time.time()
                    self._state = "completed" if poll == 0 else "failed"

            target_dir = str(output_dir or self._output_dir)
            elapsed = None
            if self._started_at is not None:
                end_t = self._finished_at or time.time()
                elapsed = round(end_t - self._started_at, 1)

            state = self._state
            pid = self._proc.pid if self._proc is not None else None
            exit_code = self._exit_code
            mem_logs = "\n".join(self._stdout_tail)

        artifacts = read_training_artifacts(target_dir)
        # Prefer live stdout buffer while actively running, else fall back to train.log
        live_log = mem_logs if (state == "running" and mem_logs) else (artifacts["log_tail"] or mem_logs)

        if state == "running":
            status_md = (
                f"### 🟢 التدريب قيد التشغيل / Training Running (PID `{pid}`, elapsed `{elapsed}s`)\n"
                f"Output directory: `{target_dir}`"
            )
        elif state == "completed":
            status_md = (
                f"### ✅ اكتمل التدريب بنجاح / Training Completed (elapsed `{elapsed}s`)\n"
                f"Best checkpoint: `{artifacts['best_checkpoint'] or target_dir}`"
            )
        elif state == "failed":
            status_md = (
                f"### ❌ فشل التدريب / Training Failed (exit code `{exit_code}`, elapsed `{elapsed}s`)\n"
                f"Check logs below for details."
            )
        elif state == "stopped":
            status_md = f"### 🛑 تم إيقاف التدريب / Training Stopped (elapsed `{elapsed}s`)"
        else:
            ckpt_info = (
                f"Loaded trained checkpoint found: `{artifacts['best_checkpoint']}`"
                if artifacts["best_checkpoint"]
                else "No trained checkpoint yet in this directory."
            )
            status_md = f"### ⚪ جاهز للتدريب / Idle — Ready to Fine-Tune\n{ckpt_info}"

        return {
            "state": state,
            "pid": pid,
            "elapsed_sec": elapsed,
            "status_md": status_md,
            "live_log": live_log or "(No training logs yet.)",
            "history_rows": artifacts["history_rows"],
            "report_text": artifacts["report_text"],
            "best_checkpoint": artifacts["best_checkpoint"],
            "has_merged": artifacts["has_merged"],
            "merged_dir": artifacts["merged_dir"],
            "lora_cfg": artifacts["lora_cfg"],
        }


def run_export_merged_model(
    base_model: str,
    adapter_dir: str | Path,
    out_dir: str | Path,
) -> str:
    """Run ``scripts/export_merged_ghunnah_model.py`` synchronously and return status."""
    adapter_path = Path(adapter_dir)
    if not (adapter_path / "adapter_config.json").exists():
        return f"❌ Adapter checkpoint not found: `{adapter_path}` (missing adapter_config.json)"

    cmd = [
        sys.executable,
        str(EXPORT_SCRIPT),
        "--base-model",
        str(base_model),
        "--adapter-dir",
        str(adapter_path),
        "--out-dir",
        str(out_dir),
    ]
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if proc.returncode == 0:
        return f"✅ Exported standalone merged model to `{out_dir}`\n\n{proc.stdout.strip()}"
    return f"❌ Export failed (exit {proc.returncode}):\n\n{(proc.stderr or proc.stdout).strip()}"
