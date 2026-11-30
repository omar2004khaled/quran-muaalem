from typing import Literal
import diff_match_patch as dmp

from .explain import expalin_sifat
from .muaalem_typing import GhunnahDurationInfo
from .modeling.vocab import SIFAT_ATTR_TO_ARABIC_WITHOUT_BRACKETS


def _explain_ghunnah_html(
    ghunnah_durations: list[GhunnahDurationInfo] | None,
) -> str:
    if not ghunnah_durations:
        return ""
    exceeded = [g for g in ghunnah_durations if g.is_exceeded]
    if not exceeded:
        return ""

    items_html = []
    for g in exceeded:
        items_html.append(
            f"<li>الحرف <b>{g.phoneme}</b>: {g.duration_sec:.2f}s "
            f"({g.active_frames} إطار) — الحد الأقصى المعدّل: {g.max_allowed_sec:.2f}s "
            f"({g.max_allowed_frames} إطار) | الأسلوب: <code>{g.recitation_speed}</code> "
            f"(معامل السرعة: {g.tempo_scale:.2f}x)</li>"
        )
    return (
        '<div style="background-color: #2b1d0e; border: 1px solid #f59e0b; '
        'color: #fde68a; padding: 12px; border-radius: 6px; margin-bottom: 16px; '
        'direction: rtl; text-align: right;">'
        "<strong>⚠️ تنبيه إطالة الغنة عن مقدارها الطبيعي (حركتان) — Ghunnah Exceeded Allowed Duration</strong>"
        f'<ul style="margin: 8px 0 0 0; padding-right: 20px;">{"".join(items_html)}</ul>'
        "</div>"
    )


def explain_for_gradio(
    phonemes: str,
    exp_phonemes: str,
    sifat: list,
    exp_sifat: list,
    lang: Literal["arabic", "english"] = "english",
    ghunnah_durations: list[GhunnahDurationInfo] | None = None,
) -> str:
    # Create diff-match-patch object
    dmp_obj = dmp.diff_match_patch()

    # Calculate differences using Google's diff-match-patch (same as terminal)
    diffs = dmp_obj.diff_main(exp_phonemes, phonemes)

    # Create HTML for phoneme differences
    phoneme_html = explain_phonemes_html(dmp_obj, diffs)
    ghunnah_html = _explain_ghunnah_html(ghunnah_durations)

    # Create HTML for sifat table using your existing function
    sifat_table = expalin_sifat(sifat, exp_sifat, diffs)
    sifat_html = explain_sifat_html(sifat_table, lang)

    # Combine sections
    html_output = f"""
    <div style="font-family: monospace; width: 100%;">
        {ghunnah_html}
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
