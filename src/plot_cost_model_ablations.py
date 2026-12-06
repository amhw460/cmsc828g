#!/usr/bin/env python3
"""Generate clean, self-contained vector SVG charts + HTML dashboard for cost-model ablations."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from train_cost_model import evaluate_by_batch_scale

FIG_DIR = PROJECT_ROOT / "results/figures"
CM_DIR = PROJECT_ROOT / "results/cost-model"
DS_PATH = PROJECT_ROOT / "data/unified-pt29-bf16-graphs/dataset.json.gz"

COLORS = {
    "roofline": "#64748b",
    "deepsets": "#2563eb",
    "graphsage_mse": "#f59e0b",
    "graphsage_mle": "#10b981",
    "bg": "#ffffff",
    "grid": "#e2e8f0",
    "text": "#0f172a",
    "muted": "#475569",
    "danger": "#dc2626",
}


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_ablation_overview_svg(summaries: dict[str, dict]) -> str:
    """3-panel SVG: Test MAPE, Test Kendall Tau, and Test Regressions across Exp 1–4."""
    W, H = 1280, 470
    exps = [
        ("exp1", "Exp 1\nNo CUPTI\n(all 4 bs)"),
        ("exp2", "Exp 2\n+ CUPTI\n(all 4 bs)"),
        ("exp3", "Exp 3\n+ CUPTI\n(1/epoch)"),
        ("exp4", "Exp 4\n+ CUPTI\n(1 fixed)"),
    ]
    models = [
        ("deepsets_logmse", "DeepSets (MLP)", COLORS["deepsets"]),
        ("graphsage_logmse", "GraphSAGE (log-MSE)", COLORS["graphsage_mse"]),
        ("graphsage_listmle", "GraphSAGE (ListMLE)", COLORS["graphsage_mle"]),
    ]

    rf = summaries["exp4"]["roofline_3param"]["test"]
    panels = [
        ("Test Runtime Error (MAPE %, lower is better)", "mape_pct", 0.0, 34.0, rf["mape_pct"], f"Roofline: {rf['mape_pct']:.1f}%", "{:.1f}%"),
        ("Test Ranking (Kendall Tau, higher is better)", "kendall_tau", 0.0, 0.88, rf["kendall_tau"], f"Roofline: {rf['kendall_tau']:.3f}", "{:.2f}"),
        ("Test Regressions vs Stock (out of 46, lower is better)", "regressions_any", 0.0, 12.0, 0.0, "Stock / Roofline: 0/46", "{:.0f}"),
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="{COLORS["bg"]}" rx="12"/>',
        f'<text x="32" y="36" font-size="20" font-weight="700" fill="{COLORS["text"]}">Cost-Model Ablations: Supervision &amp; Batch-Size Sampling (Test Split, n=46)</text>',
        f'<text x="32" y="58" font-size="13" fill="{COLORS["muted"]}">Overlaps: EXCLUDED (--drop-overlaps)  |  KernelBench (L2+L3): INCLUDED  |  3-seed ensembles  |  PyTorch 2.9.1 bf16 A100</text>',
    ]

    # Legend
    lx = 32
    ly = 82
    for _, label, col in models:
        parts.append(f'<rect x="{lx}" y="{ly-11}" width="14" height="14" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{lx+20}" y="{ly}" font-size="13" font-weight="600" fill="{COLORS["text"]}">{esc(label)}</text>')
        lx += 205
    parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+24}" y2="{ly-4}" stroke="{COLORS["roofline"]}" stroke-width="2.5" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{lx+30}" y="{ly}" font-size="13" font-weight="600" fill="{COLORS["muted"]}">Roofline 3-param baseline</text>')

    panel_w = 385
    panel_gap = 30
    top_y = 128
    plot_h = 250
    bot_y = top_y + plot_h

    for p_idx, (ptitle, metric, ymin, ymax, ref_val, ref_lbl, fmt) in enumerate(panels):
        px = 32 + p_idx * (panel_w + panel_gap)
        left_pad = 44
        gx0 = px + left_pad
        gw = panel_w - left_pad - 12

        parts.append(f'<text x="{px}" y="{top_y-16}" font-size="14" font-weight="700" fill="{COLORS["text"]}">{esc(ptitle)}</text>')

        # Gridlines
        n_ticks = 4
        for t in range(n_ticks + 1):
            val = ymin + (ymax - ymin) * t / n_ticks
            yy = bot_y - (val - ymin) / (ymax - ymin) * plot_h
            parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{COLORS["grid"]}" stroke-width="1"/>')
            lbl = f"{val:.0f}" if ymax > 2 else f"{val:.2f}"
            parts.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{lbl}</text>')

        # Bars
        group_w = gw / len(exps)
        bar_w = 20
        bar_gap = 4
        total_bw = len(models) * bar_w + (len(models) - 1) * bar_gap

        for e_idx, (ekey, elbl) in enumerate(exps):
            cx = gx0 + (e_idx + 0.5) * group_w
            start_x = cx - total_bw / 2
            for m_idx, (mkey, _, col) in enumerate(models):
                val = float(summaries[ekey][mkey]["ensemble"]["test"][metric])
                bh = max(2.0, (val - ymin) / (ymax - ymin) * plot_h)
                bx = start_x + m_idx * (bar_w + bar_gap)
                by = bot_y - bh
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}"/>')
                parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{COLORS["text"]}">{fmt.format(val)}</text>')

            for li, line in enumerate(elbl.split("\n")):
                fw = "700" if li == 0 else "400"
                parts.append(f'<text x="{cx:.1f}" y="{bot_y + 18 + li*14}" text-anchor="middle" font-size="11" font-weight="{fw}" fill="{COLORS["text"] if li==0 else COLORS["muted"]}">{esc(line)}</text>')

        # Reference dashed line
        if ref_val > ymin:
            ry = bot_y - (ref_val - ymin) / (ymax - ymin) * plot_h
            parts.append(f'<line x1="{gx0}" y1="{ry:.1f}" x2="{gx0+gw}" y2="{ry:.1f}" stroke="{COLORS["roofline"]}" stroke-width="2" stroke-dasharray="6,4"/>')
            parts.append(f'<text x="{gx0+gw-2}" y="{ry-6:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="{COLORS["roofline"]}">{esc(ref_lbl)}</text>')
        else:
            parts.append(f'<text x="{gx0+gw-2}" y="{bot_y-8:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="{COLORS["roofline"]}">{esc(ref_lbl)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def make_batch_scale_svg(test_cfgs: list[dict], preds_exp2: dict, preds_exp4: dict) -> str:
    """2-panel SVG: Test MAPE & Kendall Tau broken down by batch scale (0.5x, 1x, 2x, 4x)."""
    W, H = 1280, 450
    scales = ["0.5x", "1x", "2x", "4x"]
    series = [
        ("Roofline 3-param", evaluate_by_batch_scale(test_cfgs, np.array(preds_exp4["roofline_3param"]["test"])), COLORS["roofline"]),
        ("DeepSets (Exp 2: all)", evaluate_by_batch_scale(test_cfgs, np.array(preds_exp2["deepsets_logmse"]["test_ens"])), "#93c5fd"),
        ("DeepSets (Exp 4: 1 fixed)", evaluate_by_batch_scale(test_cfgs, np.array(preds_exp4["deepsets_logmse"]["test_ens"])), COLORS["deepsets"]),
        ("GraphSAGE-ListMLE (Exp 4: 1 fixed)", evaluate_by_batch_scale(test_cfgs, np.array(preds_exp4["graphsage_listmle"]["test_ens"])), COLORS["graphsage_mle"]),
    ]

    panels = [
        ("Runtime Error by Batch Scale (MAPE %, lower is better)", "mape_pct", 0.0, 32.0, "{:.1f}%"),
        ("Ranking Accuracy by Batch Scale (Kendall Tau, higher is better)", "kendall_tau", 0.0, 0.90, "{:.2f}"),
    ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="{COLORS["bg"]}" rx="12"/>',
        f'<text x="32" y="36" font-size="20" font-weight="700" fill="{COLORS["text"]}">Per-Batch-Size Test Performance (0.5x, 1x, 2x, 4x Evaluated Individually)</text>',
        f'<text x="32" y="58" font-size="13" fill="{COLORS["muted"]}">Overlaps: EXCLUDED  |  KernelBench (L2+L3): INCLUDED  |  n=11 (0.5x), n=11 (1x), n=12 (2x), n=12 (4x) unseen workloads</text>',
    ]

    lx = 32
    ly = 82
    for label, _, col in series:
        parts.append(f'<rect x="{lx}" y="{ly-11}" width="14" height="14" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{lx+20}" y="{ly}" font-size="13" font-weight="600" fill="{COLORS["text"]}">{esc(label)}</text>')
        lx += 245 if len(label) > 22 else 210

    panel_w = 590
    panel_gap = 36
    top_y = 128
    plot_h = 250
    bot_y = top_y + plot_h

    for p_idx, (ptitle, metric, ymin, ymax, fmt) in enumerate(panels):
        px = 32 + p_idx * (panel_w + panel_gap)
        left_pad = 44
        gx0 = px + left_pad
        gw = panel_w - left_pad - 14

        parts.append(f'<text x="{px}" y="{top_y-16}" font-size="14" font-weight="700" fill="{COLORS["text"]}">{esc(ptitle)}</text>')

        for t in range(5):
            val = ymin + (ymax - ymin) * t / 4
            yy = bot_y - (val - ymin) / (ymax - ymin) * plot_h
            parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{COLORS["grid"]}" stroke-width="1"/>')
            lbl = f"{val:.0f}%" if ymax > 2 else f"{val:.2f}"
            parts.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{COLORS["muted"]}">{lbl}</text>')

        group_w = gw / len(scales)
        bar_w = 24
        bar_gap = 5
        total_bw = len(series) * bar_w + (len(series) - 1) * bar_gap

        for s_idx, sc in enumerate(scales):
            cx = gx0 + (s_idx + 0.5) * group_w
            start_x = cx - total_bw / 2
            for m_idx, (_, sc_map, col) in enumerate(series):
                val = float(sc_map[sc][metric])
                bh = max(2.0, (val - ymin) / (ymax - ymin) * plot_h)
                bx = start_x + m_idx * (bar_w + bar_gap)
                by = bot_y - bh
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}"/>')
                parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{COLORS["text"]}">{fmt.format(val)}</text>')

            n_sc = series[0][1][sc]["n_multi_prog"]
            parts.append(f'<text x="{cx:.1f}" y="{bot_y + 20}" text-anchor="middle" font-size="13" font-weight="700" fill="{COLORS["text"]}">{sc}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{bot_y + 36}" text-anchor="middle" font-size="11" fill="{COLORS["muted"]}">(n={n_sc})</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summaries = {
        "exp1": json.loads((CM_DIR / "pt29_bf16_core_no_overlap_summary.json").read_text()),
        "exp2": json.loads((CM_DIR / "pt29_bf16_core_cupti_no_overlap_summary.json").read_text()),
        "exp3": json.loads((CM_DIR / "pt29_bf16_core_cupti_1bs_no_overlap_summary.json").read_text()),
        "exp4": json.loads((CM_DIR / "pt29_bf16_core_cupti_1bs_fixed_no_overlap_summary.json").read_text()),
    }
    preds_exp2 = json.loads((CM_DIR / "pt29_bf16_core_cupti_no_overlap_predictions.json").read_text())
    preds_exp4 = json.loads((CM_DIR / "pt29_bf16_core_cupti_1bs_fixed_no_overlap_predictions.json").read_text())
    ds = json.load(gzip.open(DS_PATH, "rt"))
    test_cfgs = [c for c in ds["configs"] if c["split"] == "test" and not c.get("is_overlap_variant", False)]

    svg1 = make_ablation_overview_svg(summaries)
    svg2 = make_batch_scale_svg(test_cfgs, preds_exp2, preds_exp4)

    p1 = FIG_DIR / "06_ablation_overview.svg"
    p2 = FIG_DIR / "07_batch_scale_breakdown.svg"
    p1.write_text(svg1, encoding="utf-8")
    p2.write_text(svg2, encoding="utf-8")

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Cost-Model Ablations Dashboard (PT 2.9.1 bf16 A100)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
    .wrap {{ max-width: 1320px; margin: 0 auto; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
    .pill {{ display: inline-block; background: #eff6ff; color: #1d4ed8; font-weight: 600; font-size: 12px; padding: 4px 10px; border-radius: 999px; margin-right: 8px; }}
    .pill.warn {{ background: #fef3c7; color: #92400e; }}
    h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
    p.sub {{ margin: 0 0 18px 0; color: #475569; font-size: 14px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>PyTorch 2.9.1 Cost-Model Ablations</h1>
    <p class="sub">
      <span class="pill">Overlaps: EXCLUDED (--drop-overlaps)</span>
      <span class="pill warn">KernelBench (L2 + L3): INCLUDED</span>
      <span class="pill">Test: 46 unseen workloads (18 families)</span>
      <span class="pill">3-seed ensembles</span>
    </p>
    <div class="card">{svg1}</div>
    <div class="card">{svg2}</div>
  </div>
</body>
</html>
"""
    dash = FIG_DIR / "cost_model_ablations.html"
    dash.write_text(html, encoding="utf-8")
    print(f"Wrote {p1}, {p2}, and {dash}")


if __name__ == "__main__":
    main()
