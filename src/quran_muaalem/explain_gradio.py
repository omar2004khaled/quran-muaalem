from typing import Any, Literal
import re
import diff_match_patch as dmp
from quran_transcript import chunck_phonemes

from .explain import expalin_sifat, segment_groups
from .modeling.vocab import SIFAT_ATTR_TO_ARABIC_WITHOUT_BRACKETS

_GHUNNAH_CHARS = {"ن", "م", "ں", "۾", "ي", "و"}
_SYMBOL_TO_CONSONANT = {"ن": "ن", "ں": "ن", "ي": "ن", "و": "ن", "م": "م", "۾": "م"}
_SYMBOL_ARABIC_NAME = {
    "ن": "نون مشددة / إدغام نون (ن)",
    "م": "ميم مشددة / إدغام ميم (م)",
    "ں": "إخفاء حقيقي (نون مخفاة ں)",
    "۾": "إخفاء شفوي / إقلاب (ميم مخفاة ۾)",
    "ي": "إدغام ناقص بغنة في الياء (ي)",
    "و": "إدغام ناقص بغنة في الواو (و)",
}


def _leading_symbol_count(chunk: str, symbol: str) -> int:
    cnt = 0
    for ch in chunk:
        if ch == symbol:
            cnt += 1
        else:
            break
    return cnt


def analyze_ghunnah_durations(
    pred_phonemes: str,
    exp_phonemes: str,
) -> list[dict[str, Any]]:
    """Compare each expected ghunnah run in ``exp_phonemes`` against ``pred_phonemes``."""
    dmp_obj = dmp.diff_main if hasattr(dmp, "diff_main") else dmp.diff_match_patch().diff_main
    diffs = dmp_obj(exp_phonemes, pred_phonemes)
    exp_chunks = chunck_phonemes(exp_phonemes)
    pred_chunks = chunck_phonemes(pred_phonemes)
    if not exp_chunks:
        return []
    groups = segment_groups(ref_groups=exp_chunks, groups=pred_chunks, diffs=diffs)

    findings: list[dict[str, Any]] = []
    idx = 0
    for g in groups:
        if not g.ref:
            continue
        sym = g.ref[0]
        if sym not in _GHUNNAH_CHARS:
            continue
        exp_cnt = _leading_symbol_count(g.ref, sym)
        if exp_cnt < 3:
            continue

        # Count matching ghunnah symbol in the aligned predicted group
        pred_cnt = 0
        if g.out:
            if g.out[0] == sym:
                pred_cnt = _leading_symbol_count(g.out, sym)
            else:
                # Fallback: longest run of `sym` inside g.out
                runs = [len(m.group(0)) for m in re.finditer(re.escape(sym) + "+", g.out)]
                pred_cnt = max(runs) if runs else 0

        delta = pred_cnt - exp_cnt
        if pred_cnt >= exp_cnt + 1:
            status = "extended"
        elif pred_cnt == exp_cnt:
            status = "normal"
        else:
            status = "short"

        idx += 1
        findings.append(
            {
                "index": idx,
                "symbol": sym,
                "consonant": _SYMBOL_TO_CONSONANT[sym],
                "label": _SYMBOL_ARABIC_NAME[sym],
                "expected_count": exp_cnt,
                "predicted_count": pred_cnt,
                "delta": delta,
                "status": status,
                "ref_group": g.ref,
                "pred_group": g.out or "—",
            }
        )
    return findings


def render_ghunnah_detection_html(
    findings: list[dict[str, Any]],
    model_label: str,
    show_extended_banner: bool = True,
) -> str:
    """Render an Arabic+English HTML summary box for ghunnah duration detection."""
    if not findings:
        return (
            f'<div style="background:#111827;border:1px solid #374151;border-radius:8px;'
            f'padding:12px 14px;margin-bottom:16px;color:#d1d5db;direction:rtl;">'
            f'<b>كشف الغنن ({model_label}):</b> لا توجد غنة مطلوبة في المقطع المحدد.'
            f'</div>'
        )

    ext_items = [f for f in findings if f["status"] == "extended"]
    short_items = [f for f in findings if f["status"] == "short"]

    if show_extended_banner:
        if ext_items:
            banner_bg = "rgba(239, 68, 68, 0.18)"
            banner_border = "#ef4444"
            banner_title = (
                f"⚠️ تم رصد تطويل غنة ({len(ext_items)} من {len(findings)}) — "
                f"Overlong / Extended Ghunnah Detected!"
            )
        elif short_items:
            banner_bg = "rgba(245, 158, 11, 0.16)"
            banner_border = "#f59e0b"
            banner_title = (
                f"⚠️ تم رصد تقصير في الغنة ({len(short_items)} من {len(findings)}) — "
                f"Shortened Ghunnah Detected"
            )
        else:
            banner_bg = "rgba(34, 197, 94, 0.16)"
            banner_border = "#22c55e"
            banner_title = (
                f"✅ جميع الغنن طبيعية ({len(findings)}/{len(findings)}) — "
                f"All Ghunnah Durations Normal"
            )
    else:
        banner_bg = "rgba(59, 130, 246, 0.14)"
        banner_border = "#3b82f6"
        banner_title = (
            f"ℹ️ مخرجات النموذج الأساسي ({len(findings)} غنة — النموذج الأساسي غير مدرَّب على كشف التطويل)"
        )

    rows_html = []
    for f in findings:
        if f["status"] == "extended":
            badge = (
                f'<span style="background:rgba(239,68,68,.25);color:#fca5a5;'
                f'border:1px solid #ef4444;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'⚠️ غنة مطوّلة / Extended (+{f["delta"]})</span>'
            )
        elif f["status"] == "normal":
            badge = (
                f'<span style="background:rgba(34,197,94,.22);color:#86efac;'
                f'border:1px solid #22c55e;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'✅ طبيعية / Normal</span>'
            )
        else:
            badge = (
                f'<span style="background:rgba(245,158,11,.22);color:#fcd34d;'
                f'border:1px solid #f59e0b;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'⚠️ قصيرة / Short ({f["delta"]})</span>'
            )
        delta_str = f'+{f["delta"]}' if f["delta"] >= 0 else str(f["delta"])
        rows_html.append(
            f"<tr>"
            f'<td style="border:1px solid #374151;padding:7px 10px;">#{f["index"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{f["label"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;font-size:18px;">{f["ref_group"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;font-size:18px;">{f["pred_group"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{f["expected_count"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;"><b>{f["predicted_count"]}</b> ({delta_str})</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{badge}</td>'
            f"</tr>"
        )

    return f"""
    <div style="background:{banner_bg};border:1.5px solid {banner_border};border-radius:10px;padding:14px 16px;margin-bottom:18px;direction:rtl;color:#f8fafc;">
      <div style="font-size:17px;font-weight:700;margin-bottom:10px;">{banner_title} — <span style="opacity:.85;font-size:14px;">{model_label}</span></div>
      <table style="width:100%;border-collapse:collapse;background:#0b1220;color:#f8fafc;font-size:14px;">
        <thead>
          <tr style="background:#1e293b;">
            <th style="border:1px solid #374151;padding:7px 10px;">#</th>
            <th style="border:1px solid #374151;padding:7px 10px;">نوع الغنة</th>
            <th style="border:1px solid #374151;padding:7px 10px;">المتوقع (Ref)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">المنطوق (Pred)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">العدد الطبيعي</th>
            <th style="border:1px solid #374151;padding:7px 10px;">العدد المرصود</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الحالة / Status</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    """


def render_side_by_side_ghunnah_html(
    base_findings: list[dict[str, Any]],
    lora_findings: list[dict[str, Any]],
) -> str:
    """Render a side-by-side Base vs. Trained LoRA ghunnah duration comparison table."""
    if not lora_findings and not base_findings:
        return ""
    rows_html = []
    n = max(len(base_findings), len(lora_findings))
    ext_lora = sum(1 for f in lora_findings if f["status"] == "extended")
    ext_base = sum(1 for f in base_findings if f["status"] == "extended")

    for i in range(n):
        bf = base_findings[i] if i < len(base_findings) else None
        lf = lora_findings[i] if i < len(lora_findings) else None
        ref = lf or bf
        assert ref is not None
        b_cnt = bf["predicted_count"] if bf else 0
        l_cnt = lf["predicted_count"] if lf else 0
        exp_cnt = ref["expected_count"]
        l_status = lf["status"] if lf else "short"

        if l_status == "extended":
            badge = (
                f'<span style="background:rgba(239,68,68,.25);color:#fca5a5;'
                f'border:1px solid #ef4444;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'⚠️ غنة مطوّلة / Extended (+{l_cnt - exp_cnt})</span>'
            )
        elif l_status == "normal":
            badge = (
                f'<span style="background:rgba(34,197,94,.22);color:#86efac;'
                f'border:1px solid #22c55e;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'✅ طبيعية / Normal</span>'
            )
        else:
            badge = (
                f'<span style="background:rgba(245,158,11,.22);color:#fcd34d;'
                f'border:1px solid #f59e0b;padding:2px 8px;border-radius:999px;font-weight:700;">'
                f'⚠️ قصيرة / Short ({l_cnt - exp_cnt})</span>'
            )
        rows_html.append(
            f"<tr>"
            f'<td style="border:1px solid #374151;padding:7px 10px;">#{i + 1}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{ref["label"]}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{exp_cnt}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{b_cnt}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;"><b>{l_cnt}</b></td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;text-align:center;">{l_cnt - b_cnt:+d}</td>'
            f'<td style="border:1px solid #374151;padding:7px 10px;">{badge}</td>'
            f"</tr>"
        )

    border_col = "#ef4444" if ext_lora > 0 else "#22c55e"
    bg_col = "rgba(239,68,68,.16)" if ext_lora > 0 else "rgba(34,197,94,.14)"
    return f"""
    <div style="background:{bg_col};border:1.5px solid {border_col};border-radius:10px;padding:14px 16px;margin-bottom:18px;direction:rtl;color:#f8fafc;">
      <div style="font-size:17px;font-weight:700;margin-bottom:10px;">
        مقارنة كشف تطويل الغنة: النموذج الأساسي (رصد {ext_base}) مقابل النموذج المدرب 24-Layer LoRA (رصد {ext_lora})
      </div>
      <table style="width:100%;border-collapse:collapse;background:#0b1220;color:#f8fafc;font-size:14px;">
        <thead>
          <tr style="background:#1e293b;">
            <th style="border:1px solid #374151;padding:7px 10px;">#</th>
            <th style="border:1px solid #374151;padding:7px 10px;">نوع الغنة</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الطبيعي (Target)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الأساسي (Base)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">المدرب (Trained LoRA)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">الفرق (LoRA - Base)</th>
            <th style="border:1px solid #374151;padding:7px 10px;">حكم النموذج المدرب</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    """


def explain_for_gradio(
    phonemes: str,
    exp_phonemes: str,
    sifat: list,
    exp_sifat: list,
    lang: Literal["arabic", "english"] = "english",
) -> str:
    # Create diff-match-patch object
    dmp_obj = dmp.diff_match_patch()

    # Calculate differences using Google's diff-match-patch (same as terminal)
    diffs = dmp_obj.diff_main(exp_phonemes, phonemes)

    # Create HTML for phoneme differences
    phoneme_html = explain_phonemes_html(dmp_obj, diffs)

    # Create HTML for sifat table using your existing function
    sifat_table = expalin_sifat(sifat, exp_sifat, diffs)
    sifat_html = explain_sifat_html(sifat_table, lang)

    # Combine both sections
    html_output = f"""
    <div style="font-family: monospace; width: 100%;">
        <h3>مقارنة الحروف</h3>
        {phoneme_html}
        <h3>مقارنة صفات الحروف</h3>
        {sifat_html}
       <div class="color-legend">
    </div>
    """

    return html_output


def explain_phonemes_html(dmp_obj, diffs):
    html_output = '<div style="background-color: #000; padding: 10px; border-radius: 5px; margin-bottom: 20px; font-size: 30px;">'

    # Process each difference (same logic as terminal version)
    for op, data in diffs:
        if op == dmp_obj.DIFF_EQUAL:
            html_output += f'<span style="color: #ffffff;">{data}</span>'
        elif op == dmp_obj.DIFF_INSERT:
            html_output += f'<span style="color: #00ff00;">{data}</span>'
        elif op == dmp_obj.DIFF_DELETE:
            html_output += f'<span style="color: #ff0000; text-decoration: line-through;">{data}</span>'

    html_output += "</div>"
    return html_output


def explain_sifat_html(table, lang):
    if not table:
        return "<p>No sifat data available</p>"

    # Create HTML table with full width
    html_output = """
    <table style="width: 100%; border-collapse: collapse; background-color: #000; color: #fff; margin-bottom: 20px;">
        <thead>
            <tr>
    """

    # Get base columns (non-exp keys without 'tag')
    base_keys = [k for k in table[0].keys() if not k.startswith("exp_") and k != "tag"]

    # Add columns
    for key in base_keys:
        html_output += f'<th style="border: 1px solid #444; padding: 8px; text-align: left;">{key.replace("_", " ").title()}</th>'

    html_output += """
            </tr>
        </thead>
        <tbody>
    """

    # Add rows
    for row in table:
        tag = row["tag"]
        html_output += "<tr>"

        for key in base_keys:
            exp_key = f"exp_{key}"
            value = str(row[key])

            # Apply Arabic translation if needed
            if key != "phonemes" and lang == "arabic":
                value = SIFAT_ATTR_TO_ARABIC_WITHOUT_BRACKETS.get(value, value)

            # Apply styling based on tag and comparison
            if tag == "exact" and row.get(exp_key) != row[key]:
                html_output += f'<td style="border: 1px solid #444; padding: 8px; color: #ff0000;">{value}</td>'
            elif tag == "insert":
                html_output += f'<td style="border: 1px solid #444; padding: 8px; color: #ffff00;">{value}</td>'
            else:
                html_output += (
                    f'<td style="border: 1px solid #444; padding: 8px;">{value}</td>'
                )

        html_output += "</tr>"

    html_output += """
        </tbody>
    </table>
    """

    return html_output
