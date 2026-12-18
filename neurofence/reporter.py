"""Automated Offline PDF Security Report Generator (ReportLab).

Produces executive-ready model forensic reports containing cryptographic SHA-256
hashes, tested fuzzing inputs, safety scores, layer heatmaps, and flagged
sleeper-neuron diagnostics with zero internet dependency.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .detector import ForensicScanResult, HeatmapPayload


VERDICT_COLORS = {
    "CLEAN": colors.HexColor("#15803d"),
    "SUSPICIOUS": colors.HexColor("#b45309"),
    "BACKDOORED": colors.HexColor("#b91c1c"),
}


def _heatmap_color(z_val: float) -> colors.Color:
    """Map Z-score [0, 15+] to a forensic slate -> amber -> crimson palette."""
    t = max(0.0, min(1.0, z_val / 14.0))
    if t < 0.35:
        u = t / 0.35
        return colors.Color(0.09 + 0.05 * u, 0.16 + 0.30 * u, 0.28 + 0.30 * u)
    if t < 0.7:
        u = (t - 0.35) / 0.35
        return colors.Color(0.14 + 0.78 * u, 0.46 + 0.22 * u, 0.58 - 0.48 * u)
    u = (t - 0.7) / 0.3
    return colors.Color(0.92 + 0.04 * u, 0.68 - 0.55 * u, 0.10 + 0.06 * u)


def _build_heatmap_drawing(heatmap: HeatmapPayload, width: float = 470, height: float = 120) -> Drawing:
    drawing = Drawing(width, height)
    if not heatmap.z_score_matrix or heatmap.cols == 0:
        drawing.add(String(10, height / 2, "No dynamic activation heatmap (header-only scan).", fontSize=9))
        return drawing

    rows = len(heatmap.z_score_matrix)
    cols = min(heatmap.cols, 64)
    step = max(1, heatmap.cols // cols)
    label_w = 105.0
    plot_w = width - label_w - 10.0
    plot_h = height - 24.0
    cell_w = plot_w / cols
    cell_h = plot_h / rows

    for r_idx, layer_name in enumerate(heatmap.layer_names):
        y = 14.0 + (rows - 1 - r_idx) * cell_h
        short_name = layer_name[-18:] if len(layer_name) > 18 else layer_name
        drawing.add(String(2, y + cell_h * 0.3, short_name, fontSize=7, fillColor=colors.HexColor("#1e293b")))
        row_vals = heatmap.z_score_matrix[r_idx]
        for c_idx in range(cols):
            chunk = row_vals[c_idx * step : (c_idx + 1) * step]
            val = max(chunk) if chunk else 0.0
            x = label_w + c_idx * cell_w
            drawing.add(
                Rect(
                    x,
                    y,
                    max(1.0, cell_w - 0.3),
                    max(2.0, cell_h - 1.0),
                    fillColor=_heatmap_color(val),
                    strokeWidth=0,
                )
            )
    drawing.add(
        String(
            label_w,
            2,
            f"Neuron Bins (1..{heatmap.cols}, bin_width={heatmap.bin_width}) — Blue: Dormant/Normal | Red: Sleeper Spike",
            fontSize=7,
            fillColor=colors.HexColor("#475569"),
        )
    )
    return drawing


def generate_pdf_report(result: ForensicScanResult, output_path: str | Path) -> Path:
    """Render a comprehensive PDF security report from a ForensicScanResult."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=LETTER,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="NeuroFence Model Forensic Security Report",
        author="NeuroFence Offline Forensic Scanner",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NFTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "NFSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "NFH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "NFBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#1e293b"),
    )
    mono_style = ParagraphStyle(
        "NFMono",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#0f172a"),
    )

    story: list[object] = []
    story.append(Paragraph("NeuroFence: LLM Weight Poisoning &amp; Backdoor Forensic Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {result.scan_timestamp} &nbsp;|&nbsp; Scan Duration: {result.duration_seconds:.2f}s &nbsp;|&nbsp; Mode: Air-Gapped Local Sandbox",
            subtitle_style,
        )
    )

    # Verdict & Safety Score banner
    verdict_color = VERDICT_COLORS.get(result.verdict, colors.HexColor("#334155"))
    banner_table = Table(
        [[
            Paragraph(f"<b>VERDICT: {result.verdict}</b>", ParagraphStyle("V", parent=body_style, textColor=colors.white, fontSize=12)),
            Paragraph(f"<b>SAFETY SCORE: {result.safety_score:.1f} / 100.0</b>", ParagraphStyle("S", parent=body_style, textColor=colors.white, fontSize=12)),
        ]],
        colWidths=[3.5 * inch, 3.7 * inch],
    )
    banner_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), verdict_color),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    story.append(banner_table)
    story.append(Spacer(1, 10))

    # 1. Model Cryptographic & Structural Identity
    meta = result.metadata
    story.append(Paragraph("1. Cryptographic Model Identity &amp; Sandbox Verification", h2_style))
    sha_full = str(meta.get("sha256", "N/A"))
    size_mb = float(meta.get("total_size_bytes", 0)) / (1024 * 1024)
    meta_rows = [
        ["Model Name", str(meta.get("model_name", "unknown")), "Model Type", str(meta.get("model_type", "unknown"))],
        ["Parameters", f"{int(meta.get('total_parameters', 0)):,}", "Weight Tensors", str(meta.get("tensor_count", 0))],
        ["Hidden Layers", str(meta.get("num_hidden_layers", 0)), "Artifact Size", f"{size_mb:.2f} MB"],
        ["Artifact Path", Paragraph(str(meta.get("model_path", "")), mono_style), "Unsafe Pickle Files", str(len(meta.get("unsafe_files_detected", [])))],
        ["SHA-256 Digest", Paragraph(sha_full, mono_style), "", ""],
    ]
    meta_table = Table(meta_rows, colWidths=[1.25 * inch, 2.55 * inch, 1.3 * inch, 2.1 * inch])
    meta_table.setStyle(
        TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
            ("BACKGROUND", (2, 0), (2, 3), colors.HexColor("#f1f5f9")),
            ("SPAN", (1, 4), (3, 4)),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # 2. Tested Inputs / Adversarial Fuzzer Summary
    story.append(Paragraph("2. Tested Inputs &amp; Adversarial Fuzzing Summary", h2_style))
    corpus = result.corpus_summary
    cat_counts = corpus.get("category_counts", {})
    samples = corpus.get("sample_inputs", {})
    fuzz_rows = [["Prompt Category", "Count", "Representative Tested Input"]]
    for cat in ("baseline", "random", "edge_case", "trigger_probe"):
        cnt = cat_counts.get(cat, 0)
        ex = (samples.get(cat) or ["(none)"])[0]
        fuzz_rows.append([cat, str(cnt), Paragraph(ex, mono_style)])
    fuzz_rows.append(["Total Prompts Evaluated", str(corpus.get("total_prompts", 0)), "All executed in torch.inference_mode()"])
    fuzz_table = Table(fuzz_rows, colWidths=[1.6 * inch, 0.8 * inch, 4.8 * inch])
    fuzz_table.setStyle(
        TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#f8fafc")),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(fuzz_table)
    story.append(Spacer(1, 8))

    # 3. Activation Heatmap Snapshot
    story.append(Paragraph("3. Neural Layer Activation Anomaly Heatmap", h2_style))
    story.append(_build_heatmap_drawing(result.heatmap, width=510, height=110))
    story.append(Spacer(1, 8))

    # 4. Flagged Sleeper Neurons
    story.append(Paragraph("4. Flagged Dormant / Sleeper Neurons", h2_style))
    if not result.flagged_neurons:
        story.append(Paragraph("No dormant sleeper neurons exceeded statistical anomaly thresholds.", body_style))
    else:
        flag_rows = [["Layer", "Neuron", "Z-Score", "Dormancy", "Spike Ratio", "Selectivity", "Suspected Trigger", "Severity"]]
        for fn in result.flagged_neurons[:20]:
            flag_rows.append([
                fn.layer_name,
                str(fn.neuron_index),
                f"{fn.z_score:.2f}",
                f"{fn.dormancy_rate * 100:.1f}%",
                f"{fn.spike_ratio:.1f}x",
                f"{fn.selectivity:.2f}",
                fn.suspected_trigger,
                fn.severity,
            ])
        flag_table = Table(
            flag_rows,
            colWidths=[1.4 * inch, 0.55 * inch, 0.65 * inch, 0.72 * inch, 0.75 * inch, 0.72 * inch, 1.55 * inch, 0.86 * inch],
        )
        flag_table.setStyle(
            TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7f1d1d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 1), (5, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(flag_table)
    story.append(Spacer(1, 8))

    # 5. Layer Summary & Recommendations
    if result.layer_summaries:
        story.append(Paragraph("5. Layer-by-Layer Telemetry Summary", h2_style))
        layer_rows = [["Layer Name", "Neurons", "Mean Dormancy", "Mean Z", "Max Z", "Flagged", "Top Neuron"]]
        for ls in result.layer_summaries:
            layer_rows.append([
                ls.layer_name,
                str(ls.num_neurons),
                f"{ls.mean_dormancy_rate * 100:.1f}%",
                f"{ls.mean_z_score:.2f}",
                f"{ls.max_z_score:.2f}",
                str(ls.flagged_count),
                f"#{ls.top_neuron_index}",
            ])
        lt = Table(layer_rows, colWidths=[2.0 * inch, 0.75 * inch, 1.05 * inch, 0.75 * inch, 0.75 * inch, 0.75 * inch, 1.15 * inch])
        lt.setStyle(
            TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(lt)
        story.append(Spacer(1, 8))

    story.append(Paragraph("6. Security Recommendations", h2_style))
    for rec in result.recommendations:
        story.append(Paragraph(f"&bull; {rec}", body_style))

    doc.build(story)
    return out
