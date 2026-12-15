import logging
import os
from pathlib import Path
import sys
import threading
from typing import Literal, Optional, Any, get_origin, get_args

# Avoid loading mismatched torchvision wheels unrelated to audio inference
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]
# Ensure Gradio localhost startup healthcheck bypasses any system HTTP proxy
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

from quran_transcript import Aya, quran_phonetizer, MoshafAttributes
from quran_transcript.utils import PartOfUthmaniWord
from quran_transcript.phonetics.moshaf_attributes import (
    get_arabic_attributes,
    get_arabic_name,
)
from librosa.core import load
from pydantic.fields import FieldInfo, PydanticUndefined
import torch
import gradio as gr

from quran_muaalem.data_paths import get_default_model_path
from quran_muaalem.inference import Muaalem
from quran_muaalem.muaalem_typing import MuaalemOutput
from quran_muaalem.noise_reduction import (
    noise_reduction_enabled_from_env,
    preprocess_waveform,
)
from quran_muaalem.explain_gradio import (
    analyze_ghunnah_durations,
    analyze_madd_durations,
    apply_acoustic_ghunnah_to_phonemes,
    apply_acoustic_madd_to_phonemes,
    explain_for_gradio,
    extract_acoustic_ghunnah_spans,
    extract_acoustic_madd_spans,
    render_side_by_side_ghunnah_html,
    render_simple_ghunnah_and_madd_message_html,
    render_simple_ghunnah_message_html,
)
from quran_muaalem.ghunnah_lora.ui_manager import (
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    TrainingJobManager,
    build_train_command,
    discover_lora_checkpoints,
    run_export_merged_model,
)

# Initialize components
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
model_id = get_default_model_path()
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LORA_DIR = DEFAULT_OUTPUT_DIR / "best_checkpoint"
if not (_DEFAULT_LORA_DIR / "adapter_config.json").exists():
    _DEFAULT_LORA_DIR = (
        _REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers_multilen" / "best_checkpoint"
    )
if not (_DEFAULT_LORA_DIR / "adapter_config.json").exists():
    _DEFAULT_LORA_DIR = _REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers" / "best_checkpoint"
lora_adapter_path = Path(os.environ.get("QURAN_MUAALEM_LORA_PATH", str(_DEFAULT_LORA_DIR)))

logging.basicConfig(level=logging.INFO)
device = "cuda" if torch.cuda.is_available() else "cpu"
noise_reduction_default = noise_reduction_enabled_from_env()
_model_lock = threading.Lock()
training_manager = TrainingJobManager()

muaalem = Muaalem(model_name_or_path=model_id, device=device)
has_lora_adapter = False
active_lora_path: str = ""


def _attach_lora_checkpoint(adapter_dir: str | Path, base_model_id: str | None = None) -> tuple[bool, str]:
    """Safely reload the base model and attach a 24-layer LoRA checkpoint."""
    global muaalem, has_lora_adapter, active_lora_path, model_id

    target_base = base_model_id or model_id
    adapter_p = Path(adapter_dir)
    if not (adapter_p / "adapter_config.json").exists():
        return False, f"❌ لم يتم العثور على ملفات LoRA في: `{adapter_p}` (missing adapter_config.json)"

    with _model_lock:
        try:
            from peft import PeftModel

            # Reload fresh base weights if we already wrapped a PeftModel or changed base model
            if has_lora_adapter or target_base != model_id:
                del muaalem
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                muaalem = Muaalem(model_name_or_path=target_base, device=device)
                model_id = target_base

            logging.info("Attaching 24-layer LoRA ghunnah adapter from %s", adapter_p)
            muaalem.model = PeftModel.from_pretrained(muaalem.model, str(adapter_p))
            muaalem.model.to(device, dtype=muaalem.dtype)
            muaalem.model.eval()
            has_lora_adapter = True
            active_lora_path = str(adapter_p)
            return True, f"✅ تم تحميل النموذج المدرب بنجاح / Loaded LoRA checkpoint: `{adapter_p}`"
        except Exception as exc:
            logging.warning("Could not load LoRA adapter from %s: %s", adapter_p, exc)
            return False, f"❌ تعذر تحميل النموذج المدرب / Failed to load LoRA adapter: {exc}"


if lora_adapter_path.exists() and (lora_adapter_path / "adapter_config.json").exists():
    _attach_lora_checkpoint(lora_adapter_path)

sampling_rate = 16000

# Load Sura information
sura_idx_to_name = {}
sura_to_aya_count = {}
start_aya = Aya()
for sura_idx in range(1, 115):
    start_aya.set(sura_idx, 1)
    sura_idx_to_name[sura_idx] = start_aya.get().sura_name
    sura_to_aya_count[sura_idx] = start_aya.get().num_ayat_in_sura

# Default moshaf settings
default_moshaf = MoshafAttributes(
    rewaya="hafs",
    madd_monfasel_len=4,
    madd_mottasel_len=4,
    madd_mottasel_waqf=4,
    madd_aared_len=4,
)

# Current moshaf settings (will be updated from settings page)
current_moshaf = default_moshaf


def get_field_name(field_name: str, field_info: FieldInfo) -> str:
    """Return the Arabic name of the field if applicable else the field_name"""
    label = field_name
    arabic_name = get_arabic_name(field_info)
    if arabic_name:
        label = f"{arabic_name} ({field_name})"
    return label


def create_gradio_input_for_field(
    field_name: str,
    field_info: FieldInfo,
    default_value: Any = None,
    key_prefix="model_",
    help: str | None = None,
) -> Any:
    """Create a gradio input field given a pydantic field info"""
    label = get_field_name(field_name, field_info)

    if default_value is None:
        if field_info.default != PydanticUndefined:
            default_value = field_info.default

    if help is None:
        help = field_info.description

    literal_annotation = field_info.annotation
    literal_args = get_args(literal_annotation)
    is_optional_literal = (
        len(literal_args) == 2 and type(None) in literal_args
    )
    if is_optional_literal:
        literal_annotation = next(
            arg for arg in literal_args if arg is not type(None)
        )

    if get_origin(literal_annotation) is Literal:
        choices = list(get_args(literal_annotation))
        arabic_attributes = get_arabic_attributes(field_info)

        choice_list = []
        for choice in choices:
            if arabic_attributes and choice in arabic_attributes:
                choice_list.append((arabic_attributes[choice], choice))
            else:
                choice_list.append((str(choice), choice))

        if is_optional_literal:
            choice_list.insert(0, ("None", None))

        return gr.Dropdown(
            choices=choice_list,
            value=default_value,
            label=label,
            info=help,
            interactive=True,
        )

    if field_info.annotation in [str, Optional[str]]:
        return gr.Textbox(value=default_value or "", label=label, info=help)
    elif field_info.annotation in [int, Optional[int]]:
        return gr.Number(value=default_value or 0, label=label, info=help, precision=0)
    elif field_info.annotation in [float, Optional[float]]:
        return gr.Number(
            value=default_value or 0.0, label=label, info=help, precision=1
        )
    elif field_info.annotation in [bool, Optional[bool]]:
        return gr.Checkbox(value=default_value or False, label=label, info=help)

    raise ValueError(f"Unsupported field type for {label}: {field_info.annotation}")


def update_aya_dropdown(sura_idx):
    if not sura_idx:
        sura_idx = 1
    return gr.update(
        choices=list(range(1, sura_to_aya_count[int(sura_idx)] + 1)), value=1
    )


def update_uthmani_ref(sura_idx, aya_idx, start_idx, num_words):
    if not all([sura_idx, aya_idx, start_idx is not None, num_words is not None]):
        return ""
    try:
        uthmani_ref = (
            Aya(int(sura_idx), int(aya_idx))
            .get_by_imlaey_words(int(start_idx), int(num_words))
            .uthmani
        )
        return uthmani_ref
    except PartOfUthmaniWord as e:
        return f"⚠️ Warning: You've selected part of a Uthmani word. Please adjust the number of words to include complete words only.\n\nError details: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


def _run_muaalem_variant(
    wave,
    phonetizer_out,
    enable_noise_reduction: bool,
    use_lora: bool,
) -> MuaalemOutput:
    with _model_lock:
        # Ensure model is back on target device if previously offloaded during training
        if str(next(muaalem.model.parameters()).device) != device:
            muaalem.model.to(device, dtype=muaalem.dtype)
            muaalem.device = device
        if has_lora_adapter and not use_lora:
            with muaalem.model.disable_adapter():
                return muaalem(
                    [wave],
                    [phonetizer_out],
                    sampling_rate=sampling_rate,
                    noise_reduction=enable_noise_reduction,
                )[0]
        return muaalem(
            [wave],
            [phonetizer_out],
            sampling_rate=sampling_rate,
            noise_reduction=enable_noise_reduction,
        )[0]


def _analyze_audio_for_uthmani(
    audio_path: str,
    uthmani_ref: str,
    enable_noise_reduction: bool,
    model_choice: str,
) -> str:
    """Run inference on ``audio_path`` against ``uthmani_ref`` and render verdict + corrections."""
    global current_moshaf

    if not audio_path:
        return (
            '<div style="background:rgba(245,158,11,0.16);border:1.5px solid #f59e0b;'
            'border-radius:10px;padding:14px;direction:rtl;color:#fef3c7;">'
            '⚠️ الرجاء رفع ملف صوتي أو تسجيل تلاوة أولاً — Please upload or record audio first.'
            '</div>'
        )
    if not uthmani_ref or uthmani_ref.startswith("⚠️") or uthmani_ref.startswith("Error:"):
        return (
            '<div style="background:rgba(239,68,68,0.16);border:1.5px solid #ef4444;'
            'border-radius:10px;padding:14px;direction:rtl;color:#fecaca;">'
            f'❌ النص المرجعي غير صالح / Invalid reference Uthmani text: {uthmani_ref}'
            '</div>'
        )

    phonetizer_out = quran_phonetizer(
        uthmani_ref.strip(), current_moshaf, remove_spaces=True
    )
    wave, _ = load(audio_path, sr=sampling_rate, mono=True)
    eval_wave = preprocess_waveform(
        wave, enabled=enable_noise_reduction, sample_rate=sampling_rate
    )
    ph_id_to_tok = muaalem.multi_level_tokenizer.id_to_vocab["phonemes"]

    if model_choice == "both" and has_lora_adapter:
        base_out = _run_muaalem_variant(
            wave, phonetizer_out, enable_noise_reduction, use_lora=False
        )
        lora_out = _run_muaalem_variant(
            wave, phonetizer_out, enable_noise_reduction, use_lora=True
        )
        lora_spans = extract_acoustic_ghunnah_spans(
            lora_out.phonemes_frame_ids,
            ph_id_to_tok,
            lora_out.audio_duration_sec,
            wave=eval_wave,
            sample_rate=sampling_rate,
        )
        lora_madd_spans = extract_acoustic_madd_spans(
            lora_out.phonemes_frame_ids,
            ph_id_to_tok,
            lora_out.audio_duration_sec,
            wave=eval_wave,
            sample_rate=sampling_rate,
        )
        base_findings = analyze_ghunnah_durations(
            base_out.phonemes.text, phonetizer_out.phonemes
        )
        lora_findings = analyze_ghunnah_durations(
            lora_out.phonemes.text,
            phonetizer_out.phonemes,
            acoustic_spans=lora_spans,
        )
        lora_madd_findings = analyze_madd_durations(
            lora_out.phonemes.text,
            phonetizer_out.phonemes,
            uthmani_text=uthmani_ref.strip(),
            mappings=phonetizer_out.mappings,
            acoustic_spans=lora_madd_spans,
        )
        lora_phonemes, lora_sifat = apply_acoustic_ghunnah_to_phonemes(
            lora_out.phonemes.text, lora_out.sifat, lora_findings
        )
        lora_phonemes, lora_sifat = apply_acoustic_madd_to_phonemes(
            lora_phonemes, lora_sifat, lora_madd_findings
        )
        ghunnah_msg_html = render_simple_ghunnah_and_madd_message_html(
            lora_findings,
            lora_madd_findings,
            uthmani_text=uthmani_ref.strip(),
            mappings=phonetizer_out.mappings,
        )
        compare_html = render_side_by_side_ghunnah_html(base_findings, lora_findings)
        lora_explain = explain_for_gradio(
            lora_phonemes,
            phonetizer_out.phonemes,
            lora_sifat,
            phonetizer_out.sifat,
            lang="arabic",
        )
        base_explain = explain_for_gradio(
            base_out.phonemes.text,
            phonetizer_out.phonemes,
            base_out.sifat,
            phonetizer_out.sifat,
            lang="arabic",
        )
        return (
            ghunnah_msg_html
            + compare_html
            + '<h2 style="direction:rtl;color:#38bdf8;margin-top:14px;">النموذج المدرب (Trained 24-Layer LoRA — Ghunnah + Madd)</h2>'
            + lora_explain
            + '<hr style="border-color:#374151;margin:22px 0;" />'
            + '<h2 style="direction:rtl;color:#94a3b8;">النموذج الأساسي (Base Model)</h2>'
            + base_explain
        )

    use_lora = (model_choice == "trained_lora") and has_lora_adapter
    out = _run_muaalem_variant(
        wave, phonetizer_out, enable_noise_reduction, use_lora=use_lora
    )
    acoustic_spans = (
        extract_acoustic_ghunnah_spans(
            out.phonemes_frame_ids,
            ph_id_to_tok,
            out.audio_duration_sec,
            wave=eval_wave,
            sample_rate=sampling_rate,
        )
        if use_lora
        else None
    )
    madd_acoustic_spans = (
        extract_acoustic_madd_spans(
            out.phonemes_frame_ids,
            ph_id_to_tok,
            out.audio_duration_sec,
            wave=eval_wave,
            sample_rate=sampling_rate,
        )
        if use_lora
        else None
    )
    findings = analyze_ghunnah_durations(
        out.phonemes.text,
        phonetizer_out.phonemes,
        acoustic_spans=acoustic_spans,
    )
    madd_findings = analyze_madd_durations(
        out.phonemes.text,
        phonetizer_out.phonemes,
        uthmani_text=uthmani_ref.strip(),
        mappings=phonetizer_out.mappings,
        acoustic_spans=madd_acoustic_spans,
    )
    if use_lora:
        display_phonemes, display_sifat = apply_acoustic_ghunnah_to_phonemes(
            out.phonemes.text, out.sifat, findings
        )
        display_phonemes, display_sifat = apply_acoustic_madd_to_phonemes(
            display_phonemes, display_sifat, madd_findings
        )
    else:
        display_phonemes, display_sifat = out.phonemes.text, out.sifat
    ghunnah_msg_html = render_simple_ghunnah_and_madd_message_html(
        findings,
        madd_findings,
        uthmani_text=uthmani_ref.strip(),
        mappings=phonetizer_out.mappings,
    )
    explanation_html = explain_for_gradio(
        display_phonemes,
        phonetizer_out.phonemes,
        display_sifat,
        phonetizer_out.sifat,
        lang="arabic",
    )
    return ghunnah_msg_html + explanation_html


def process_audio(
    audio,
    sura_idx,
    aya_idx,
    start_idx,
    num_words,
    enable_noise_reduction=False,
    model_choice="trained_lora",
):
    if audio is None:
        return (
            '<div style="background:rgba(245,158,11,0.16);border:1.5px solid #f59e0b;'
            'border-radius:10px;padding:14px;direction:rtl;color:#fef3c7;">'
            '⚠️ الرجاء رفع ملف صوتي أو تسجيل تلاوة أولاً — Please upload or record an audio file first.'
            '</div>'
        )

    try:
        uthmani_ref = (
            Aya(int(sura_idx), int(aya_idx))
            .get_by_imlaey_words(int(start_idx), int(num_words))
            .uthmani
        )
        return _analyze_audio_for_uthmani(
            audio_path=audio,
            uthmani_ref=uthmani_ref,
            enable_noise_reduction=bool(enable_noise_reduction),
            model_choice=model_choice,
        )
    except PartOfUthmaniWord as e:
        return (
            '<div style="background:rgba(245,158,11,0.16);border:1.5px solid #f59e0b;'
            'border-radius:10px;padding:14px;direction:rtl;color:#fef3c7;">'
            f'⚠️ تحذير: نطاق الكلمات يشمل جزءاً من كلمة عثمانية، عدّل عدد الكلمات.<br/>'
            f'Warning: Selected word range includes partial Uthmani word. Details: {e}'
            '</div>'
        )
    except Exception as e:
        logging.exception("Error processing audio")
        return (
            '<div style="background:rgba(239,68,68,0.16);border:1.5px solid #ef4444;'
            'border-radius:10px;padding:14px;color:#fecaca;">'
            f'❌ Error processing audio: {e}'
            '</div>'
        )


def _active_model_status_md() -> str:
    if has_lora_adapter:
        return (
            f"**النموذج المدرب النشط / Active Trained LoRA:** `{active_lora_path}` "
            f"(Base: `{model_id}` | Device: `{device}`)"
        )
    return f"**النموذج النشط / Active Model:** Base `{model_id}` only (no LoRA loaded | Device: `{device}`)"


def _model_dropdown_update():
    choices = (
        [
            ("النموذج المدرب — Trained 24-Layer LoRA (Ghunnah + Madd)", "trained_lora"),
            ("النموذج الأساسي — Base Model (obadx/muaalem-model-v3_2)", "base"),
            ("مقارنة الاثنين معاً — Compare Both (Base vs. Trained LoRA)", "both"),
        ]
        if has_lora_adapter
        else [
            ("النموذج الأساسي — Base Model (obadx/muaalem-model-v3_2)", "base"),
        ]
    )
    return gr.update(choices=choices, value="trained_lora" if has_lora_adapter else "base")


def start_finetuning_ui(
    base_model_name: str,
    dataset_dir: str,
    output_dir: str,
    epochs: int,
    samples_per_epoch: int,
    batch_size: int,
    grad_accum_steps: int,
    lr: float,
    head_lr: float,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    attn_only: bool,
    max_cer_degradation: float,
    seed: int,
    free_gpu_vram: bool,
):
    ds_path = Path(dataset_dir.strip())
    if not (ds_path / "metadata.csv").exists():
        snap = training_manager.snapshot(output_dir)
        msg = (
            f"### ❌ مجلد البيانات غير صالح / Dataset Not Found\n"
            f"Could not find `metadata.csv` inside `{ds_path}`."
        )
        return msg, snap["history_rows"], snap["report_text"], snap["live_log"]

    # Free GPU memory held by the inference model so 6 GB GPUs can train safely
    if free_gpu_vram and torch.cuda.is_available():
        with _model_lock:
            muaalem.model.to("cpu")
            torch.cuda.empty_cache()

    cmd = build_train_command(
        dataset_dir=ds_path,
        output_dir=output_dir.strip(),
        base_model=base_model_name.strip(),
        epochs=int(epochs),
        samples_per_epoch=int(samples_per_epoch),
        batch_size=int(batch_size),
        grad_accum_steps=int(grad_accum_steps),
        lr=float(lr),
        head_lr=float(head_lr),
        lora_r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        attn_only=bool(attn_only),
        max_cer_degradation=float(max_cer_degradation),
        seed=int(seed),
    )
    ok, launch_msg = training_manager.start(cmd, output_dir.strip())
    snap = training_manager.snapshot(output_dir.strip())
    status_md = f"{snap['status_md']}\n\n{launch_msg}" if ok else f"### {launch_msg}\n\n{snap['status_md']}"
    return status_md, snap["history_rows"], snap["report_text"], snap["live_log"]


def stop_finetuning_ui(output_dir: str):
    msg = training_manager.stop()
    snap = training_manager.snapshot(output_dir.strip())
    return f"{snap['status_md']}\n\n{msg}", snap["history_rows"], snap["report_text"], snap["live_log"]


def refresh_training_ui(output_dir: str, current_ckpt: str | None = None):
    snap = training_manager.snapshot(output_dir.strip())
    ckpts = discover_lora_checkpoints()
    if current_ckpt and current_ckpt in ckpts:
        selected = current_ckpt
    elif snap["best_checkpoint"] in ckpts:
        selected = snap["best_checkpoint"]
    else:
        selected = ckpts[0] if ckpts else current_ckpt
    return (
        snap["status_md"],
        snap["history_rows"],
        snap["report_text"],
        snap["live_log"],
        gr.update(choices=ckpts, value=selected),
    )


def reload_checkpoint_ui(ckpt_path: str, base_model_name: str):
    if not ckpt_path:
        return (
            "⚠️ اختر نقطة حفظ (Checkpoint) أولاً / Please select a checkpoint first.",
            _active_model_status_md(),
            _model_dropdown_update(),
        )
    if training_manager.is_running():
        return (
            "⚠️ انتظر حتى ينتهي التدريب أو أوقفه قبل تحميل النموذج على الـ GPU. / Wait for training to finish or stop it before loading onto GPU.",
            _active_model_status_md(),
            _model_dropdown_update(),
        )
    _, msg = _attach_lora_checkpoint(ckpt_path, base_model_id=base_model_name.strip() or model_id)
    return msg, _active_model_status_md(), _model_dropdown_update()


def export_merged_ui(base_model_name: str, ckpt_path: str, output_dir: str):
    if training_manager.is_running():
        return "⚠️ انتظر حتى ينتهي التدريب قبل دمج النموذج / Wait for training to finish before exporting."
    adapter_dir = ckpt_path or str(Path(output_dir.strip()) / "best_checkpoint")
    merged_out = Path(adapter_dir).parent / "merged_model"
    return run_export_merged_model(base_model_name.strip(), adapter_dir, merged_out)


def update_moshaf_settings(*args):
    """Update the global moshaf settings with values from the settings page"""
    global current_moshaf, field_names

    try:
        settings_dict = dict(zip(field_names, args))
        current_moshaf = MoshafAttributes(**settings_dict)
        return "✅ تم حفظ الإعدادات بنجاح - Settings saved successfully!"
    except Exception as e:
        return f"❌ خطأ في حفظ الإعدادات - Error saving settings: {str(e)}"


def reset_settings():
    """Reset all settings to default values"""
    global current_moshaf

    try:
        current_moshaf = default_moshaf
        default_values = [
            getattr(default_moshaf, field_name) for field_name in field_names
        ]
        return default_values + [
            "✅ تم إعادة التعيين إلى الإعدادات الافتراضية - Reset to default settings successfully!"
        ]
    except Exception as e:
        return [getattr(current_moshaf, field_name) for field_name in field_names] + [
            f"❌ Error resetting settings: {str(e)}"
        ]


AI_ADVISORY_NOTICE = """
> **إشعار الذكاء الاصطناعي / AI Advisory Notice**
>
> **العربية:** هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.
>
> **English:** This Quranic Teacher is an artificial-intelligence model that may make mistakes. It is intended for assistance only and must not be relied upon. It is not a replacement for a proficient, authorized teacher, because the Quran is only received through oral transmission (mushafahah).
"""

HISTORY_HEADERS = [
    "Epoch",
    "Step",
    "Train Loss",
    "Val Score",
    "Binary Acc",
    "Exact Acc",
    "Pred Gap",
    "Full+Multi CER",
    "Peak VRAM",
    "Best",
]


# Create the Gradio app
with gr.Blocks(title="المعلم القرآني — اختبار وتدريب النموذج") as app:
    gr.Markdown(AI_ADVISORY_NOTICE)
    active_model_banner = gr.Markdown(_active_model_status_md())

    current_moshaf_state = gr.State(default_moshaf)
    field_names = []

    # =========================================================================
    # TAB 1: Main Analysis & Recitation Correction Tester
    # =========================================================================
    with gr.Tab("التحليل والاختبار - Test & Correct Recitation"):
        gr.Markdown("# كشف أخطاء التلاوة وتصحيحها — Recitation Testing & Error Correction")
        gr.Markdown(
            "سجّل تلاوتك أو ارفع ملفاً صوتياً (أو جرّب عينة جاهزة) ليُظهر لك النموذج **هل التلاوة صحيحة أم بها أخطاء**، "
            "ويشرح لك **الخطأ بالضبط وكيف تصحّحه**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. اختر الآية المرجعية / Reference Ayah")

                sura_choices = [
                    (f"{idx} - {sura_idx_to_name[idx]}", idx) for idx in range(1, 115)
                ]
                sura_dropdown = gr.Dropdown(
                    choices=sura_choices,
                    label="السورة",
                    value=1,
                    elem_id="sura_dropdown",
                )

                aya_dropdown = gr.Dropdown(
                    choices=list(range(1, sura_to_aya_count[1] + 1)),
                    label="رقم الآية",
                    value=1,
                    elem_id="aya_dropdown",
                )
                start_idx = gr.Number(
                    value=0,
                    label="رقم الكلمة بداية من صفر (Word Index)",
                    minimum=0,
                    step=1,
                    elem_id="start_idx",
                )
                num_words = gr.Number(
                    value=4,
                    label="عدد الكلمات",
                    minimum=1,
                    step=1,
                    elem_id="num_words",
                )
                uthmani_text = gr.Textbox(
                    label="الرسم العثماني (المرجع)",
                    interactive=False,
                    elem_id="uthmani_text",
                )

            with gr.Column(scale=2):
                gr.Markdown("### 2. فحص التلاوة القرآنية / Check Recitation")
                model_choices = (
                    [
                        ("النموذج المدرب — Trained 24-Layer LoRA (Ghunnah + Madd)", "trained_lora"),
                        ("النموذج الأساسي — Base Model (obadx/muaalem-model-v3_2)", "base"),
                        ("مقارنة الاثنين معاً — Compare Both (Base vs. Trained LoRA)", "both"),
                    ]
                    if has_lora_adapter
                    else [
                        ("النموذج الأساسي — Base Model (obadx/muaalem-model-v3_2)", "base"),
                    ]
                )
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value="trained_lora" if has_lora_adapter else "base",
                    label="اختيار النموذج / Select Model",
                    info="بدّل بين النموذج الأساسي والنموذج المدرب لكشف أخطاء الغنة والمد بجميع أنواعه (أو قارن بينهما معاً).",
                    elem_id="model_dropdown",
                )
                audio_input = gr.Audio(
                    sources=["upload", "microphone"],
                    label="ارفع ملفاً صوتياً أو سجّل بالميكروفون / Upload or Record Audio",
                    type="filepath",
                    elem_id="audio_input",
                )
                noise_reduction_checkbox = gr.Checkbox(
                    label="Conservative noise reduction (experimental)",
                    value=noise_reduction_default,
                    info=(
                        "Optional; applies only when stationary background noise "
                        "is detected confidently. Uncertain audio is left unchanged."
                    ),
                )
                analyze_btn = gr.Button(
                    "🔍 افحص التلاوة وأظهر التصحيح / Analyze & Show Corrections",
                    variant="primary",
                    elem_id="analyze_btn",
                )
                output_html = gr.HTML(
                    label="نتيجة الفحص والتصحيح",
                    elem_id="output_html",
                )

        # Initial update of uthmani text
        app.load(
            update_uthmani_ref,
            inputs=[sura_dropdown, aya_dropdown, start_idx, num_words],
            outputs=uthmani_text,
        )

        # Update aya dropdown when sura changes and reset aya_idx to 1
        sura_dropdown.change(
            update_aya_dropdown, inputs=sura_dropdown, outputs=aya_dropdown
        ).then(
            update_uthmani_ref,
            inputs=[sura_dropdown, aya_dropdown, start_idx, num_words],
            outputs=uthmani_text,
        )

        for component in [aya_dropdown, start_idx, num_words]:
            component.change(
                update_uthmani_ref,
                inputs=[sura_dropdown, aya_dropdown, start_idx, num_words],
                outputs=uthmani_text,
            )

        analyze_btn.click(
            process_audio,
            inputs=[
                audio_input,
                sura_dropdown,
                aya_dropdown,
                start_idx,
                num_words,
                noise_reduction_checkbox,
                model_dropdown,
            ],
            outputs=output_html,
        )

    # =========================================================================
    # TAB 2: Fine-Tuning & Training (24-Layer LoRA)
    # =========================================================================
    with gr.Tab("التدريب والضبط الدقيق - Fine-Tuning & Training"):
        gr.Markdown("# الضبط الدقيق والتدريب (24-Layer LoRA Fine-Tuning)")
        gr.Markdown(
            "درّب نموذج `obadx/muaalem-model-v3_2` بـ 24-Layer LoRA + CTC Phoneme Head مباشرة من الواجهة، "
            "وتابع النتائج والـ Logs لحظياً، ثم حمّل النموذج المدرب في تبويب الاختبار فوراً."
        )

        _init_snap = training_manager.snapshot(DEFAULT_OUTPUT_DIR)
        _init_ckpts = discover_lora_checkpoints()

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ إعدادات التدريب والـ LoRA / Training & LoRA Config")
                ft_base_model = gr.Textbox(
                    label="Base Model (HuggingFace ID or path)",
                    value=model_id,
                )
                ft_dataset_dir = gr.Textbox(
                    label="Dataset Directory (must contain metadata.csv)",
                    value=str(DEFAULT_DATASET_DIR),
                )
                ft_output_dir = gr.Textbox(
                    label="Output Directory (checkpoints, logs, reports)",
                    value=str(DEFAULT_OUTPUT_DIR),
                )
                with gr.Row():
                    ft_epochs = gr.Number(label="Epochs", value=4, minimum=1, step=1, precision=0)
                    ft_samples_per_epoch = gr.Number(
                        label="Samples / Epoch", value=2000, minimum=16, step=100, precision=0
                    )
                with gr.Row():
                    ft_batch_size = gr.Number(label="Batch Size", value=1, minimum=1, step=1, precision=0)
                    ft_grad_accum = gr.Number(label="Grad Accum Steps", value=16, minimum=1, step=1, precision=0)
                with gr.Row():
                    ft_lr = gr.Number(label="LoRA Learning Rate", value=2e-4)
                    ft_head_lr = gr.Number(label="CTC Head LR", value=1e-4)
                with gr.Row():
                    ft_lora_r = gr.Number(label="LoRA Rank (r)", value=16, minimum=2, step=2, precision=0)
                    ft_lora_alpha = gr.Number(label="LoRA Alpha", value=32, minimum=4, step=4, precision=0)
                    ft_lora_dropout = gr.Number(label="LoRA Dropout", value=0.05)
                with gr.Row():
                    ft_max_cer_deg = gr.Number(label="Max CER Guard", value=0.025)
                    ft_seed = gr.Number(label="Seed", value=42, precision=0)
                with gr.Row():
                    ft_attn_only = gr.Checkbox(
                        label="Attention-only LoRA (unchecked = Attn + FFN on all 24 layers)",
                        value=False,
                    )
                    ft_free_vram = gr.Checkbox(
                        label="Free inference GPU VRAM before training (recommended for 6 GB GPU)",
                        value=True,
                    )

                with gr.Row():
                    ft_start_btn = gr.Button("🚀 بدء التدريب / Start Fine-Tuning", variant="primary")
                    ft_stop_btn = gr.Button("🛑 إيقاف / Stop", variant="stop")
                    ft_refresh_btn = gr.Button("🔄 تحديث / Refresh", variant="secondary")

                gr.Markdown("### ⚡ تحميل أو دمج النموذج المدرب / Load or Export Checkpoint")
                ft_ckpt_dropdown = gr.Dropdown(
                    choices=_init_ckpts,
                    value=_init_ckpts[0] if _init_ckpts else None,
                    label="نقطة الحفظ المتاحة / Trained LoRA Checkpoint",
                    allow_custom_value=True,
                )
                with gr.Row():
                    ft_load_btn = gr.Button("⚡ تحميل في واجهة الاختبار / Load into Tester", variant="primary")
                    ft_export_btn = gr.Button("📦 دمج وتصدير النموذج / Export Merged Model", variant="secondary")
                ft_action_msg = gr.Markdown("")

            with gr.Column(scale=2):
                ft_status_md = gr.Markdown(_init_snap["status_md"])

                gr.Markdown("### 📊 تقدم التدريب لكل Epoch / Epoch Metrics History")
                ft_history_df = gr.Dataframe(
                    headers=HISTORY_HEADERS,
                    value=_init_snap["history_rows"],
                    interactive=False,
                )

                gr.Markdown("### 📈 مقارنة النموذج الأساسي ضد المدرب / Base vs. LoRA Report")
                ft_report_box = gr.Textbox(
                    label="comparison_report.txt",
                    value=_init_snap["report_text"],
                    lines=16,
                    interactive=False,
                )

                gr.Markdown("### 📜 سجل التدريب المباشر / Live Training Logs")
                ft_logs_box = gr.Textbox(
                    label="train.log / stdout (last lines)",
                    value=_init_snap["live_log"],
                    lines=14,
                    interactive=False,
                )

        ft_start_btn.click(
            start_finetuning_ui,
            inputs=[
                ft_base_model,
                ft_dataset_dir,
                ft_output_dir,
                ft_epochs,
                ft_samples_per_epoch,
                ft_batch_size,
                ft_grad_accum,
                ft_lr,
                ft_head_lr,
                ft_lora_r,
                ft_lora_alpha,
                ft_lora_dropout,
                ft_attn_only,
                ft_max_cer_deg,
                ft_seed,
                ft_free_vram,
            ],
            outputs=[ft_status_md, ft_history_df, ft_report_box, ft_logs_box],
        )

        ft_stop_btn.click(
            stop_finetuning_ui,
            inputs=[ft_output_dir],
            outputs=[ft_status_md, ft_history_df, ft_report_box, ft_logs_box],
        )

        ft_refresh_btn.click(
            refresh_training_ui,
            inputs=[ft_output_dir, ft_ckpt_dropdown],
            outputs=[ft_status_md, ft_history_df, ft_report_box, ft_logs_box, ft_ckpt_dropdown],
        )

        ft_load_btn.click(
            reload_checkpoint_ui,
            inputs=[ft_ckpt_dropdown, ft_base_model],
            outputs=[ft_action_msg, active_model_banner, model_dropdown],
        )

        ft_export_btn.click(
            export_merged_ui,
            inputs=[ft_base_model, ft_ckpt_dropdown, ft_output_dir],
            outputs=[ft_action_msg],
        )

        # Auto-refresh training status, metrics & logs every 5 seconds
        ft_timer = gr.Timer(value=5.0)
        ft_timer.tick(
            refresh_training_ui,
            inputs=[ft_output_dir, ft_ckpt_dropdown],
            outputs=[ft_status_md, ft_history_df, ft_report_box, ft_logs_box, ft_ckpt_dropdown],
        )

    # =========================================================================
    # TAB 3: Moshaf Settings
    # =========================================================================
    with gr.Tab("إعدادات المصحف - Moshaf Settings"):
        gr.Markdown("# إعدادات خصائص المصحف")
        gr.Markdown("قم بتعديل خصائص المصحف حسب التلاوة المطلوبة")

        settings_components = []
        fields = MoshafAttributes.model_fields

        for field_name in REQUIRED_MOSHAF_FIELDS:
            field_info = fields[field_name]
            input_component = create_gradio_input_for_field(
                field_name, field_info, getattr(default_moshaf, field_name, None)
            )
            settings_components.append(input_component)
            field_names.append(field_name)

        with gr.Row():
            save_btn = gr.Button("حفظ الإعدادات - Save Settings", variant="primary")
            reset_btn = gr.Button("إعادة التعيين - Reset to Default")

        status_message = gr.Markdown()

        save_btn.click(
            update_moshaf_settings, inputs=settings_components, outputs=status_message
        )

        reset_btn.click(
            reset_settings, inputs=[], outputs=settings_components + [status_message]
        )

    # =========================================================================
    # TAB 4: About
    # =========================================================================
    with gr.Tab("حول - About"):
        gr.Markdown("# حول المعلم القرآني - About Quran Muaalem")
        gr.Markdown(AI_ADVISORY_NOTICE)
        gr.Markdown(
            "الترخيص: [Quran Muaalem License (QML) v1.0]"
            "(https://github.com/obadx/quran-muaalem/blob/main/LICENSE)\n\n"
            "License: [Quran Muaalem License (QML) v1.0]"
            "(https://github.com/obadx/quran-muaalem/blob/main/LICENSE)"
        )


def main(app=app):
    server_name = os.environ.get("QURAN_MUAALEM_HOST", "127.0.0.1")
    server_port = int(os.environ.get("QURAN_MUAALEM_PORT", "7860"))
    share = os.environ.get("QURAN_MUAALEM_SHARE", "false").lower() in ("1", "true", "yes")
    app.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        allowed_paths=[str(_REPO_ROOT / "outputs")],
    )


if __name__ == "__main__":
    main()
