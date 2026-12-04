"""Standalone Stage 3 Gradio Demo & Comparison UI (Baseline v3_2 vs. Fine-Tuned best_lora)."""

from __future__ import annotations

import argparse
import html
import json
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Literal, Optional, get_args, get_origin

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from librosa.core import load as librosa_load
from peft import PeftModel
from pydantic.fields import FieldInfo, PydanticUndefined
from quran_transcript import Aya, MoshafAttributes, QuranPhoneticScriptOutput, SifaOutput, quran_phonetizer
from quran_transcript.phonetics.moshaf_attributes import get_arabic_attributes, get_arabic_name
from quran_transcript.utils import PartOfUthmaniWord
from transformers import AutoFeatureExtractor

sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import load_muaalem_base_model, load_stage3_records
from eval_utils import (
    align_chunks_map,
    compute_frame_aligned_shidda,
    strip_short_vowels,
)
from quran_muaalem.decode import multilevel_greedy_decode, phonemes_level_greedy_decode
from quran_muaalem.explain_gradio import explain_for_gradio
from quran_muaalem.inference import chunck_phonemes, format_sifat
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
from quran_muaalem.noise_reduction import noise_reduction_enabled_from_env, preprocess_waveform

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("stage3_gradio_app")

STAGE3_ROOT = Path(r"E:\Muaalem_Tajweed_Dataset\stage3_training")
DEFAULT_CFG = STAGE3_ROOT / "configs" / "stage3_training_config.json"
DEFAULT_ADAPTER = STAGE3_ROOT / "adapters" / "best_lora"
SAMPLING_RATE = 16000

REQUIRED_MOSHAF_FIELDS = [
    "rewaya",
    "takbeer",
    "madd_monfasel_len",
    "madd_mottasel_len",
    "madd_mottasel_waqf",
    "madd_aared_len",
    "madd_alleen_len",
    "ghonna_lam_and_raa",
    "meem_aal_imran",
    "madd_yaa_alayn_alharfy",
    "saken_before_hamz",
    "sakt_iwaja",
    "sakt_marqdena",
    "sakt_man_raq",
    "sakt_bal_ran",
    "sakt_maleeyah",
    "between_anfal_and_tawba",
    "noon_and_yaseen",
    "yaa_ataan",
    "start_with_ism",
    "yabsut",
    "bastah",
    "almusaytirun",
    "bimusaytir",
    "tasheel_or_madd",
    "yalhath_dhalik",
    "irkab_maana",
    "noon_tamnna",
    "harakat_daaf",
    "alif_salasila",
    "idgham_nakhluqkum",
    "raa_firq",
    "raa_alqitr",
    "raa_misr",
    "raa_nudhur",
    "raa_yasr",
    "meem_mokhfah",
]


def load_audio_mono_16k(audio_path: str, noise_reduction: bool = False) -> np.ndarray:
    """Load arbitrary audio file cleanly as float32 mono 16 kHz."""
    try:
        wave, sr = sf.read(audio_path, dtype="float32")
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        if sr != SAMPLING_RATE:
            wave, _ = librosa_load(audio_path, sr=SAMPLING_RATE, mono=True)
    except Exception:
        wave, _ = librosa_load(audio_path, sr=SAMPLING_RATE, mono=True)
    wave = np.asarray(wave, dtype=np.float32)
    if noise_reduction:
        wave = preprocess_waveform(wave, enabled=True, sample_rate=SAMPLING_RATE)
        wave = np.asarray(wave, dtype=np.float32)
    return wave


class Stage3DualModelRunner:
    """Single-VRAM thread-safe runner toggling between Pretrained Baseline (v3_2) and Fine-Tuned (best_lora)."""

    def __init__(self, cfg_path: Path = DEFAULT_CFG, adapter_dir: Path = DEFAULT_ADAPTER) -> None:
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.adapter_dir = adapter_dir
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        snap = self.cfg["base_model_snapshot"]
        self.fe = AutoFeatureExtractor.from_pretrained(snap)
        self.tokenizer = MultiLevelTokenizer(snap)
        self.id_to_phoneme = self.tokenizer.id_to_vocab["phonemes"]
        self.id_to_shidda = self.tokenizer.sifat_to_en_vocab["shidda_or_rakhawa"]

        LOGGER.info("Loading base Muaalem model on %s (%s)...", self.device, self.dtype)
        # Ensure load_muaalem_base_model dtype matches actual device
        cfg_load = json.loads(json.dumps(self.cfg))
        if self.device.type != "cuda":
            cfg_load["model_overrides"]["dtype"] = "float32"
        base = load_muaalem_base_model(cfg_load, device=self.device)
        # Snapshot unmodified pretrained 11 CTC head weights BEFORE attaching fine-tuned weights
        self.base_heads_state = {
            k: v.detach().clone() for k, v in base.level_to_lm_head.state_dict().items()
        }

        LOGGER.info("Loading LoRA adapter + CTC heads from %s...", adapter_dir)
        self.model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        self.model.eval()
        self.ft_heads_state = torch.load(
            adapter_dir / "ctc_heads.pt", map_location=self.device, weights_only=True
        )
        self._lock = threading.Lock()
        self._active_heads: str | None = None

    def _select_heads(self, mode: Literal["baseline", "finetuned"]) -> None:
        if self._active_heads == mode:
            return
        state = self.base_heads_state if mode == "baseline" else self.ft_heads_state
        self.model.base_model.model.level_to_lm_head.load_state_dict(state, strict=True)
        self._active_heads = mode

    @torch.no_grad()
    def infer_single(
        self,
        wave: np.ndarray,
        ref_out: QuranPhoneticScriptOutput,
        mode: Literal["baseline", "finetuned"],
    ) -> dict[str, Any]:
        """Run unpadded single-clip inference under baseline or finetuned mode."""
        with self._lock:
            self._select_heads(mode)
            feats = self.fe([wave], sampling_rate=SAMPLING_RATE, return_tensors="pt", padding=True)
            inp = feats["input_features"].to(device=self.device, dtype=self.dtype)
            mask = feats["attention_mask"].to(device=self.device, dtype=torch.long)
            vlen = int(
                self.model.base_model.model._get_feat_extract_output_lengths(mask.sum(-1))
                .to(torch.long)
                .item()
            )
            vlen = max(1, vlen)

            if mode == "baseline":
                with self.model.disable_adapter():
                    outs = self.model(input_features=inp, attention_mask=mask, return_dict=True)
            else:
                outs = self.model(input_features=inp, attention_mask=mask, return_dict=True)

            probs = {
                lvl: torch.softmax(outs.logits[lvl][:, :vlen, :].float(), dim=-1).cpu()
                for lvl in outs.logits
            }

        ph_units = phonemes_level_greedy_decode(probs["phonemes"], self.id_to_phoneme)
        pred_phonemes = ph_units[0].text
        pred_chunks = chunck_phonemes(pred_phonemes) if pred_phonemes else []

        if pred_chunks:
            level_to_ref_ids = self.tokenizer.tokenize(
                [ref_out.phonemes],
                [ref_out.sifat],
                to_dict=True,
                return_tensors="pt",
                padding=False,
            )["input_ids"]
            level_to_units = multilevel_greedy_decode(
                level_to_probs=probs,
                level_to_id_to_vocab=self.tokenizer.id_to_vocab,
                level_to_ref_ids=level_to_ref_ids,
                chunked_phonemes_batch=[pred_chunks],
                ref_chuncked_phonemes_batch=[[s.phonemes for s in ref_out.sifat]],
                phonemes_units=ph_units,
            )
            pred_sifat = format_sifat(level_to_units, [pred_chunks], self.tokenizer)[0]
            frame_shidda = compute_frame_aligned_shidda(
                probs["phonemes"][0],
                probs["shidda_or_rakhawa"][0],
                self.id_to_phoneme,
                self.id_to_shidda,
                pred_chunks,
            )
            try:
                raw_html = explain_for_gradio(
                    pred_phonemes,
                    ref_out.phonemes,
                    pred_sifat,
                    ref_out.sifat,
                    lang="arabic",
                )
                # Upstream explain_gradio opens two <div> tags but closes only one
                explain_html = (
                    '<div style="overflow-x:auto; border:1px solid #333; border-radius:8px; padding:10px; background:#111;">'
                    + raw_html
                    + "</div></div>"
                )
            except Exception as exc:
                explain_html = f"<pre>Decoded: {html.escape(pred_phonemes)}\n(HTML render note: {html.escape(str(exc))})</pre>"
        else:
            pred_sifat = []
            frame_shidda = []
            explain_html = "<div style='padding:12px; color:#f87171;'>لم يتم رصد أصوات قرآنية (الصوت فارغ أو قصير جدًا).</div>"

        return {
            "mode": mode,
            "pred_phonemes": pred_phonemes,
            "pred_chunks": pred_chunks,
            "pred_sifat": pred_sifat,
            "frame_shidda": frame_shidda,
            "explain_html": explain_html,
        }


def inspect_meem_sakinah_positions(
    ref_out: QuranPhoneticScriptOutput,
    pred_chunks: list[str],
    pred_sifat: list[Any],
    frame_shidda: list[str],
    target_chunk_idx: int | None = None,
) -> list[dict[str, str]]:
    """Compare every expected Izhar Meem Sakinah ('م', between) and Canonical Ikhfa ('۾') against predictions."""
    ref_chunks = [s.phonemes for s in ref_out.sifat]
    ops = align_chunks_map(ref_chunks, pred_chunks)
    ops_by_ri = {ri: pi for _, ri, pi in ops if ri is not None}

    rows: list[dict[str, str]] = []
    for ri, rs in enumerate(ref_out.sifat):
        rc = rs.phonemes
        is_izhar_meem = (rc == "م") and (rs.shidda_or_rakhawa == "between")
        is_canon_ikhfa = len(strip_short_vowels(rc)) >= 1 and set(strip_short_vowels(rc)) == {"۾"}
        if not (is_izhar_meem or is_canon_ikhfa):
            continue

        pi = ops_by_ri.get(ri)
        if pi is None or pi >= len(pred_chunks):
            pc, shidda_txt, ghonna_txt = "<deleted>", "none", "none"
        else:
            pc = pred_chunks[pi]
            so = pred_sifat[pi] if pi < len(pred_sifat) else None
            shidda_txt = so.shidda_or_rakhawa.text if (so and so.shidda_or_rakhawa) else "[PAD]"
            ghonna_txt = so.ghonna.text if (so and so.ghonna) else "[PAD]"
            if shidda_txt == "[PAD]" and pi < len(frame_shidda):
                shidda_txt = frame_shidda[pi]

        p_base = strip_short_vowels(pc) if pc != "<deleted>" else pc
        if is_izhar_meem:
            rule_lbl = "Izhar Shafawi (`م`)"
            if p_base == "م" and shidda_txt == "between":
                status = "✅ Correct Izhar (`م` / `between`)"
            elif len(p_base) >= 1 and set(p_base) == {"۾"} and shidda_txt == "rikhw":
                status = "⚠️ Concealment Detected (`۾...` / `rikhw`)"
            elif len(p_base) >= 1 and set(p_base) == {"۾"}:
                status = f"⚠️ Meem Concealment (`{pc}` / `{shidda_txt}`)"
            else:
                status = f"⚠️ Non-Izhar Deviation (`{pc}` / `{shidda_txt}`)"
        else:
            rule_lbl = "Canonical Ikhfa Shafawi (`م + ب`)"
            if len(p_base) >= 1 and set(p_base) == {"۾"} and shidda_txt == "rikhw":
                status = "✅ Preserved Canonical Ikhfa (`۾...` / `rikhw`)"
            else:
                status = f"⚠️ Altered Canonical Ikhfa (`{pc}` / `{shidda_txt}`)"

        mark_tgt = " **[TARGET]**" if (target_chunk_idx is not None and ri == target_chunk_idx) else ""
        rows.append(
            {
                "idx": f"#{ri}{mark_tgt}",
                "expected": f"{rule_lbl} ({rs.shidda_or_rakhawa})",
                "predicted": f"`{pc}` / `{shidda_txt}` (ghonna=`{ghonna_txt}`)",
                "status": status,
            }
        )
    return rows


def format_meem_markdown(
    runs: list[tuple[str, dict[str, Any]]],
    ref_out: QuranPhoneticScriptOutput,
    target_chunk_idx: int | None = None,
) -> str:
    """Format a readable comparison table of expected Meem Sakinah positions across models."""
    lines = [
        f"**Reference Phonemes (`quran_phonetizer`):** `{ref_out.phonemes}`\n",
        "| Model | Predicted Phonemes | Meem Sakinah / Ikhfa Targets Detected |",
        "|---|---|---|",
    ]
    for title, res in runs:
        pos_rows = inspect_meem_sakinah_positions(
            ref_out,
            res["pred_chunks"],
            res["pred_sifat"],
            res["frame_shidda"],
            target_chunk_idx=target_chunk_idx,
        )
        if not pos_rows:
            pos_txt = "_No Izhar `م` or Canonical Ikhfa `۾` targets in selected span._"
        else:
            pos_txt = "<br>".join(
                f"{r['idx']} [{r['expected']}]: {r['status']} — `{r['predicted'].replace('`', '')}`"
                for r in pos_rows
            )
        ph_disp = res["pred_phonemes"] or "<empty>"
        lines.append(f"| **{title}** | `{ph_disp}` | {pos_txt} |")
    return "\n".join(lines)


def render_panels_html(runs: list[tuple[str, dict[str, Any]]]) -> str:
    if len(runs) == 1:
        title, res = runs[0]
        return (
            f"<div><h3 style='margin:6px 0;'>{html.escape(title)}</h3>"
            f"{res['explain_html']}</div>"
        )
    cols = []
    for title, res in runs:
        cols.append(
            f"<div style='flex:1 1 460px; min-width:340px;'>"
            f"<h3 style='margin:6px 0;'>{html.escape(title)}</h3>"
            f"{res['explain_html']}</div>"
        )
    return "<div style='display:flex; flex-wrap:wrap; gap:14px; align-items:flex-start;'>" + "".join(cols) + "</div>"


def create_gradio_input_for_field(field_name: str, field_info: FieldInfo, default_value: Any = None) -> Any:
    arabic_name = get_arabic_name(field_info)
    label = f"{arabic_name} ({field_name})" if arabic_name else field_name
    if default_value is None and field_info.default != PydanticUndefined:
        default_value = field_info.default
    help_txt = field_info.description

    ann = field_info.annotation
    args = get_args(ann)
    is_opt_lit = len(args) == 2 and type(None) in args
    if is_opt_lit:
        ann = next(a for a in args if a is not type(None))

    if get_origin(ann) is Literal:
        choices = list(get_args(ann))
        ar_attrs = get_arabic_attributes(field_info)
        choice_list = [
            (ar_attrs[c], c) if (ar_attrs and c in ar_attrs) else (str(c), c)
            for c in choices
        ]
        if is_opt_lit:
            choice_list.insert(0, ("None", None))
        return gr.Dropdown(choices=choice_list, value=default_value, label=label, info=help_txt, interactive=True)

    if field_info.annotation in [str, Optional[str]]:
        return gr.Textbox(value=default_value or "", label=label, info=help_txt)
    if field_info.annotation in [int, Optional[int]]:
        return gr.Number(value=default_value or 0, label=label, info=help_txt, precision=0)
    if field_info.annotation in [float, Optional[float]]:
        return gr.Number(value=default_value or 0.0, label=label, info=help_txt, precision=1)
    if field_info.annotation in [bool, Optional[bool]]:
        return gr.Checkbox(value=default_value or False, label=label, info=help_txt)
    raise ValueError(f"Unsupported field type for {label}: {field_info.annotation}")


def build_app(cfg_path: Path = DEFAULT_CFG, adapter_dir: Path = DEFAULT_ADAPTER) -> gr.Blocks:
    runner = Stage3DualModelRunner(cfg_path=cfg_path, adapter_dir=adapter_dir)
    records = load_stage3_records(runner.cfg)

    # Sort synthetic datasets by (pair_id, label) so Correct and Incorrect appear side-by-side in dropdown
    syn_test_recs = sorted(records["syn_test"], key=lambda r: (r["pair_id"], 0 if r["label"] == "Correct" else 1))
    syn_val_recs = sorted(records["syn_val"], key=lambda r: (r["pair_id"], 0 if r["label"] == "Correct" else 1))
    nat_eval_recs = sorted(records["nat_eval"], key=lambda r: (r["bucket"], r["replay_id"]))

    dataset_map: dict[str, tuple[list[dict], dict[str, dict]]] = {}
    choice_map: dict[str, list[tuple[str, str]]] = {}

    for key, lst, is_syn in [
        ("syn_test (60 pairs, unseen reciters 7 & 8)", syn_test_recs, True),
        ("syn_val (60 pairs, unseen reciters 24 & 4)", syn_val_recs, True),
        ("nat_eval (500 unedited clips)", nat_eval_recs, False),
    ]:
        by_id = {r["sample_id"]: r for r in lst}
        dataset_map[key] = (lst, by_id)
        if is_syn:
            choice_map[key] = [
                (
                    f"{r['sample_id']} | {r['label']} | {r['sample_type']} | next={r['next_letter']} | {r['duration']:.1f}s",
                    r["sample_id"],
                )
                for r in lst
            ]
        else:
            choice_map[key] = [
                (
                    f"{r['sample_id']} | {r['bucket']} ({r['subtype']}) | rec={r['reader_id']} | {r['duration']:.1f}s",
                    r["sample_id"],
                )
                for r in lst
            ]

    sura_idx_to_name: dict[int, str] = {}
    sura_to_aya_count: dict[int, int] = {}
    helper_aya = Aya()
    for si in range(1, 115):
        helper_aya.set(si, 1)
        sura_idx_to_name[si] = helper_aya.get().sura_name
        sura_to_aya_count[si] = helper_aya.get().num_ayat_in_sura

    default_moshaf = MoshafAttributes(
        rewaya="hafs",
        madd_monfasel_len=4,
        madd_mottasel_len=4,
        madd_mottasel_waqf=4,
        madd_aared_len=4,
        meem_mokhfah="ikhfaa",
    )
    current_moshaf_box = [default_moshaf]
    noise_default = bool(noise_reduction_enabled_from_env())

    def update_aya_dropdown(sura_idx):
        si = int(sura_idx or 1)
        return gr.update(choices=list(range(1, sura_to_aya_count[si] + 1)), value=1)

    def update_uthmani_ref(sura_idx, aya_idx, start_idx, num_words):
        if not all([sura_idx, aya_idx, start_idx is not None, num_words is not None]):
            return ""
        try:
            return Aya(int(sura_idx), int(aya_idx)).get_by_imlaey_words(int(start_idx), int(num_words)).uthmani
        except PartOfUthmaniWord as exc:
            return f"⚠️ Warning: Partial Uthmani word selected; adjust start/num_words.\n{exc}"
        except Exception as exc:
            return f"Error: {exc}"

    def analyze_live(audio, sura_idx, aya_idx, start_idx, num_words, enable_nr, model_mode):
        if audio is None:
            return "يرجى تسجيل أو رفع ملف صوتي أولاً / Please upload or record audio first.", ""
        try:
            uthmani_ref = (
                Aya(int(sura_idx), int(aya_idx))
                .get_by_imlaey_words(int(start_idx), int(num_words))
                .uthmani
            )
            phon_out = quran_phonetizer(uthmani_ref, current_moshaf_box[0], remove_spaces=True)
            wave = load_audio_mono_16k(audio, noise_reduction=bool(enable_nr))

            runs: list[tuple[str, dict[str, Any]]] = []
            if model_mode == "Fine-Tuned Only (best_lora)":
                runs.append(("Fine-Tuned (Stage 3 best_lora)", runner.infer_single(wave, phon_out, "finetuned")))
            elif model_mode == "Baseline Only (v3_2)":
                runs.append(("Pretrained Baseline (obadx/muaalem-model-v3_2)", runner.infer_single(wave, phon_out, "baseline")))
            else:
                runs.append(("Pretrained Baseline (obadx/muaalem-model-v3_2)", runner.infer_single(wave, phon_out, "baseline")))
                runs.append(("Fine-Tuned (Stage 3 best_lora)", runner.infer_single(wave, phon_out, "finetuned")))

            summary_md = format_meem_sakinah_positions_md = format_meem_markdown(runs, phon_out, target_chunk_idx=None)
            _ = format_meem_sakinah_positions_md
            return summary_md, render_panels_html(runs)
        except PartOfUthmaniWord as exc:
            return f"⚠️ Error: Selected span cuts a Uthmani word: `{exc}`", ""
        except Exception as exc:
            LOGGER.exception("Live inference error")
            return f"❌ Error: `{exc}`", ""

    def format_sample_card(rec: dict) -> str:
        if rec.get("is_synthetic"):
            return (
                f"- **Sample ID:** `{rec['sample_id']}` (Pair `{rec['pair_id']}`)\n"
                f"- **Expected Label:** `{rec['label']}` | **Level:** `{rec['sample_type']}` | **Duration:** `{rec['duration']:.2f} s`\n"
                f"- **Reciter / Moshaf:** `{rec['reader_id']}` / `{rec['moshaf_id']}` | **Source Ayah:** `{rec['source_ayah']}` | **Donor Ayah:** `{rec['donor_ayah']}`\n"
                f"- **Context:** `prev_vowel={rec['prev_vowel']}` | `next_letter={rec['next_letter']}` | `target_chunk_idx={rec['target_chunk_idx']}`\n"
                f"- **Canonical Uthmani:** {rec.get('crop_uthmani', '')}\n"
                f"- **Expected Acoustic Realization Target:** `{rec['target_phonemes']}`"
            )
        return (
            f"- **Replay ID:** `{rec['replay_id']}`\n"
            f"- **Bucket:** `{rec['bucket']}` (`{rec['subtype']}`) | **Duration:** `{rec['duration']:.2f} s`\n"
            f"- **Reciter / Moshaf:** `{rec['reader_id']}` / `{rec['moshaf_id']}` | **Ayahs:** `{rec.get('ayahs_joined', '')}`\n"
            f"- **Uthmani Text:** {rec.get('uthmani_text', '')}\n"
            f"- **Reference Phonemes:** `{rec['target_phonemes']}`"
        )

    def on_dataset_change(ds_key):
        choices = choice_map[ds_key]
        first_id = choices[0][1]
        rec = dataset_map[ds_key][1][first_id]
        return (
            gr.update(choices=choices, value=first_id),
            rec["audio_path"],
            format_sample_card(rec),
            "_Click **Run Side-by-Side Comparison** to run live Baseline vs. Fine-Tuned inference._",
            "",
        )

    def on_sample_change(ds_key, sample_id):
        if not sample_id or sample_id not in dataset_map[ds_key][1]:
            return None, "Sample not found.", "", ""
        rec = dataset_map[ds_key][1][sample_id]
        return rec["audio_path"], format_sample_card(rec), "", ""

    def run_heldout_comparison(ds_key, sample_id):
        if not sample_id or sample_id not in dataset_map[ds_key][1]:
            return "Please select a valid sample.", ""
        rec = dataset_map[ds_key][1][sample_id]

        # Build oracle-free reference (always canonical Izhar 'م'/'between' for synthetic samples!)
        raw_sifat = [dict(s) for s in rec["target_sifat"]]
        t_idx = None
        if rec.get("is_synthetic") and rec.get("target_chunk_idx") is not None:
            t_idx = int(rec["target_chunk_idx"])
            raw_sifat[t_idx]["phonemes"] = "م"
            raw_sifat[t_idx]["shidda_or_rakhawa"] = "between"
        s_objs = [SifaOutput(**s) for s in raw_sifat]
        ref_out = QuranPhoneticScriptOutput(
            phonemes="".join(s.phonemes for s in s_objs),
            sifat=s_objs,
            mappings=[],
        )

        wave = load_audio_mono_16k(rec["audio_path"], noise_reduction=False)
        base_res = runner.infer_single(wave, ref_out, "baseline")
        ft_res = runner.infer_single(wave, ref_out, "finetuned")
        runs = [
            ("Pretrained Baseline (obadx/muaalem-model-v3_2)", base_res),
            ("Fine-Tuned (Stage 3 best_lora)", ft_res),
        ]
        md = format_meem_markdown(runs, ref_out, target_chunk_idx=t_idx)
        return md, render_panels_html(runs)

    def_ds_key = "syn_test (60 pairs, unseen reciters 7 & 8)"
    first_test_id = choice_map[def_ds_key][0][1]
    first_test_rec = dataset_map[def_ds_key][1][first_test_id]

    with gr.Blocks(title="Stage 3 Meem Sakinah — Baseline vs. Fine-Tuned") as app:
        gr.Markdown(
            "# Stage 3 Meem Sakinah Tajweed Error Detection (Local Verification)\n"
            "Compare **Pretrained Muaalem (`obadx/muaalem-model-v3_2`)** vs. **Fine-Tuned (`best_lora`, Epoch 2.0)** "
            "on live recordings/uploads and held-out unseen-reciter evaluation clips."
        )

        with gr.Tab("التحليل الرئيسي - Live Mic & Upload"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### المقطع القرآني المرجعي")
                    sura_dd = gr.Dropdown(
                        choices=[(f"{idx} - {sura_idx_to_name[idx]}", idx) for idx in range(1, 115)],
                        value=1,
                        label="السورة (Sura)",
                    )
                    aya_dd = gr.Dropdown(
                        choices=list(range(1, sura_to_aya_count[1] + 1)),
                        value=7,
                        label="رقم الآية (Aya)",
                    )
                    start_num = gr.Number(value=0, minimum=0, step=1, label="بداية الكلمات (0-indexed)")
                    len_num = gr.Number(value=5, minimum=1, step=1, label="عدد الكلمات (Num Words)")
                    uth_box = gr.Textbox(label="الرسم العثماني (Uthmani Reference)", interactive=False)
                with gr.Column(scale=2):
                    gr.Markdown("### تسجيل أو رفع التلاوة")
                    audio_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload or Record Audio")
                    mode_radio = gr.Radio(
                        choices=[
                            "Side-by-Side: Baseline vs. Fine-Tuned (best_lora)",
                            "Fine-Tuned Only (best_lora)",
                            "Baseline Only (v3_2)",
                        ],
                        value="Side-by-Side: Baseline vs. Fine-Tuned (best_lora)",
                        label="Comparison Mode",
                    )
                    nr_chk = gr.Checkbox(value=noise_default, label="Conservative noise reduction (experimental)")
                    run_live_btn = gr.Button("افحص التلاوة — Analyze Recitation", variant="primary")

            live_summary_md = gr.Markdown()
            live_panels_html = gr.HTML()

            app.load(update_uthmani_ref, inputs=[sura_dd, aya_dd, start_num, len_num], outputs=uth_box)
            sura_dd.change(update_aya_dropdown, inputs=sura_dd, outputs=aya_dd).then(
                update_uthmani_ref, inputs=[sura_dd, aya_dd, start_num, len_num], outputs=uth_box
            )
            for comp in (aya_dd, start_num, len_num):
                comp.change(update_uthmani_ref, inputs=[sura_dd, aya_dd, start_num, len_num], outputs=uth_box)

            run_live_btn.click(
                analyze_live,
                inputs=[audio_in, sura_dd, aya_dd, start_num, len_num, nr_chk, mode_radio],
                outputs=[live_summary_md, live_panels_html],
            )

        with gr.Tab("اختبار عينات التقييم - Held-Out Test Browser"):
            gr.Markdown(
                "Browse and play held-out unseen-reciter clips (`syn_test`, `syn_val`, `nat_eval`) "
                "and run live side-by-side Baseline vs. Fine-Tuned inference."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    ds_radio = gr.Radio(
                        choices=list(dataset_map.keys()),
                        value=def_ds_key,
                        label="Evaluation Split",
                    )
                    sample_dd = gr.Dropdown(
                        choices=choice_map[def_ds_key],
                        value=first_test_id,
                        label="Select Sample (Correct / Incorrect paired cleanly)",
                    )
                    test_compare_btn = gr.Button("Run Side-by-Side Comparison", variant="primary")
                with gr.Column(scale=2):
                    sample_audio = gr.Audio(
                        value=first_test_rec["audio_path"],
                        type="filepath",
                        interactive=False,
                        label="Listen to Held-Out Audio Clip",
                    )
                    sample_meta_md = gr.Markdown(value=format_sample_card(first_test_rec))

            test_summary_md = gr.Markdown()
            test_panels_html = gr.HTML()

            ds_radio.change(
                on_dataset_change,
                inputs=ds_radio,
                outputs=[sample_dd, sample_audio, sample_meta_md, test_summary_md, test_panels_html],
            )
            sample_dd.change(
                on_sample_change,
                inputs=[ds_radio, sample_dd],
                outputs=[sample_audio, sample_meta_md, test_summary_md, test_panels_html],
            )
            test_compare_btn.click(
                run_heldout_comparison,
                inputs=[ds_radio, sample_dd],
                outputs=[test_summary_md, test_panels_html],
            )

        with gr.Tab("إعدادات المصحف - Moshaf Settings"):
            gr.Markdown("# إعدادات خصائص المصحف (Moshaf Settings)\nDefault: `meem_mokhfah='ikhfaa'`, Hafs (`madd=4`).")
            settings_components = []
            field_names: list[str] = []
            fields = MoshafAttributes.model_fields
            for fname in REQUIRED_MOSHAF_FIELDS:
                comp = create_gradio_input_for_field(fname, fields[fname], getattr(default_moshaf, fname, None))
                settings_components.append(comp)
                field_names.append(fname)

            with gr.Row():
                save_btn = gr.Button("حفظ الإعدادات - Save Settings", variant="primary")
                reset_btn = gr.Button("إعادة التعيين - Reset Default")
            moshaf_status = gr.Markdown()

            def save_moshaf(*vals):
                try:
                    current_moshaf_box[0] = MoshafAttributes(**dict(zip(field_names, vals)))
                    return "✅ تم حفظ الإعدادات بنجاح / Settings saved."
                except Exception as exc:
                    return f"❌ Error saving settings: `{exc}`"

            def reset_moshaf():
                current_moshaf_box[0] = default_moshaf
                return [getattr(default_moshaf, fn) for fn in field_names] + ["✅ Reset to default settings (`meem_mokhfah='ikhfaa'`)."]

            save_btn.click(save_moshaf, inputs=settings_components, outputs=moshaf_status)
            reset_btn.click(reset_moshaf, inputs=[], outputs=settings_components + [moshaf_status])

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = build_app(cfg_path=args.config, adapter_dir=args.adapter_dir)
    app.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        allowed_paths=[r"E:\Muaalem_Tajweed_Dataset"],
    )


if __name__ == "__main__":
    main()
