#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures + an interactive HTML dashboard
for the PyTorch 2.9.1 bf16 unified fusion dataset (zero external plotting dependencies).
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import html
import json
import math
from pathlib import Path
import statistics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data/unified-pt29-bf16-graphs/dataset.json.gz"
OUT_DIR = PROJECT_ROOT / "results/figures"

SRC_COLORS = {
    "timm": "#2563eb",         # blue
    "transformers": "#dc2626", # red
    "kb_l3": "#059669",        # emerald
    "kb_l2": "#d97706",        # amber
    "torchaudio": "#7c3aed",   # violet
    "torchvision": "#64748b",  # slate
}
SRC_ORDER = ["timm", "transformers", "kb_l3", "kb_l2", "torchaudio", "torchvision"]


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def quantile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def svg_wrap(w: int, h: int, body: str, title: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,sans-serif;">\n'
        f'<title>{esc(title)}</title>\n'
        f'<style>\n'
        f'  .title {{ font-size: 16px; font-weight: 700; fill: #0f172a; }}\n'
        f'  .subtitle {{ font-size: 12px; fill: #475569; }}\n'
        f'  .panel-title {{ font-size: 13.5px; font-weight: 600; fill: #1e293b; }}\n'
        f'  .axis-label {{ font-size: 11.5px; font-weight: 500; fill: #334155; }}\n'
        f'  .tick {{ font-size: 10.5px; fill: #64748b; }}\n'
        f'  .annot {{ font-size: 10px; font-weight: 500; fill: #0f172a; }}\n'
        f'  .grid {{ stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3 3; }}\n'
        f'  .axis {{ stroke: #94a3b8; stroke-width: 1.25; }}\n'
        f'  .pt {{ cursor: pointer; }}\n'
        f'  .pt:hover {{ stroke: #0f172a; stroke-width: 1.8; }}\n'
        f'</style>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def build_fig1_headroom_and_spread(progs: list[dict]) -> str:
    """Two-panel figure: (A) Triton Share % vs Whole-Model Speedup, (B) Fusion Spread by Source."""
    W, H = 1120, 470
    parts = [
        '<text class="title" x="28" y="32">PyTorch 2.9.1 (bf16, A100-40GB): Fusion Headroom &amp; Sensitivity Across 590 Multi-Config Workloads</text>',
        '<text class="subtitle" x="28" y="50">100% CUDA Graph replay for whole-model latency; CUPTI for Triton-only latency</text>',
    ]

    # Legend at top right
    lx = 540
    for sg in SRC_ORDER:
        parts.append(f'<circle cx="{lx}" cy="44" r="5" fill="{SRC_COLORS[sg]}"/>')
        parts.append(f'<text class="tick" x="{lx+9}" y="48">{sg}</text>')
        lx += 94

    # --- Panel A: Scatter (Triton Share % vs Whole-Model Speedup) ---
    ax, ay, aw, ah = 72, 92, 470, 315
    parts.append(f'<text class="panel-title" x="{ax}" y="{ay-12}">A. Triton Share vs. Best Whole-Model Speedup (CUDA Graph)</text>')
    xmax = 100.0
    ymin, ymax = 0.98, 1.31

    def sx(v): return ax + (max(0.0, min(xmax, v)) / xmax) * aw
    def sy(v): return ay + ah - ((max(ymin, min(ymax, v)) - ymin) / (ymax - ymin)) * ah

    for xv in (0, 20, 40, 60, 80, 100):
        px = sx(xv)
        parts.append(f'<line class="grid" x1="{px:.1f}" y1="{ay}" x2="{px:.1f}" y2="{ay+ah}"/>')
        parts.append(f'<text class="tick" x="{px:.1f}" y="{ay+ah+16}" text-anchor="middle">{xv}%</text>')
    for yv in (1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30):
        py = sy(yv)
        parts.append(f'<line class="grid" x1="{ax}" y1="{py:.1f}" x2="{ax+aw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="tick" x="{ax-8}" y="{py+4:.1f}" text-anchor="end">{yv:.2f}x</text>')

    # 1.00x baseline reference
    y1 = sy(1.0)
    parts.append(f'<line x1="{ax}" y1="{y1:.1f}" x2="{ax+aw}" y2="{y1:.1f}" stroke="#0f172a" stroke-width="1.2" stroke-dasharray="5 3"/>')
    parts.append(f'<line class="axis" x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}"/>')
    parts.append(f'<line class="axis" x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}"/>')
    parts.append(f'<text class="axis-label" x="{ax+aw/2:.1f}" y="{ay+ah+40}" text-anchor="middle">Triton Fraction of Total GPU Time (%)</text>')
    parts.append(f'<text class="axis-label" x="22" y="{ay+ah/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {ay+ah/2:.1f})">Best Whole-Model Speedup vs. Stock 2.9.1</text>')

    for p in progs:
        cx, cy = sx(p["tr_frac"] * 100.0), sy(p["wh_sp"])
        col = SRC_COLORS.get(p["source_group"], "#64748b")
        tip = f"{p['pid']} [{p['source_group']}] | Triton share={p['tr_frac']*100:.1f}% | Whole={p['wh_sp']:.3f}x | Triton={p['tr_sp']:.3f}x | Spread={p['spread']:.2f}x | {p['n_cfgs']} cfgs"
        parts.append(f'<circle class="pt" cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{col}" fill-opacity="0.72"><title>{esc(tip)}</title></circle>')

    # Annotate 5 standout full models cleanly
    annots = [
        ("exp_timm_tiny_vit_11m_224__bs1", "tiny_vit_11m (1.25x)", 8, -8),
        ("exp_timm_repghostnet_100__bs0p5", "repghostnet (1.27x)", 8, -4),
        ("exp_timm_ese_vovnet19b_dw__bs1", "ese_vovnet (1.21x)", 8, 12),
        ("kb_l3_47_NetVladNoGhostClusters__bs4", "NetVlad (1.17x / 1.34x Tri)", -10, -10),
        ("exp_timm_efficientvit_m4__bs0p5", "efficientvit_m4 (1.26x)", 8, 10),
    ]
    by_pid = {p["pid"]: p for p in progs}
    for pid, label, dx, dy in annots:
        if pid in by_pid:
            p = by_pid[pid]
            cx, cy = sx(p["tr_frac"] * 100.0), sy(p["wh_sp"])
            anchor = "end" if dx < 0 else "start"
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="none" stroke="#0f172a" stroke-width="1.3"/>')
            parts.append(f'<text class="annot" x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anchor}">{esc(label)}</text>')

    # --- Panel B: Horizontal Boxplot of Fusion Spread (worst/best Triton) by Source ---
    bx, by, bw, bh = 640, 92, 445, 315
    parts.append(f'<text class="panel-title" x="{bx}" y="{by-12}">B. Triton Latency Spread (Worst / Best Config) by Source</text>')
    smin, smax = 1.0, 4.2

    def bx_map(v):
        v = max(smin, min(smax, v))
        return bx + (math.log(v) - math.log(smin)) / (math.log(smax) - math.log(smin)) * bw

    for xv in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
        px = bx_map(xv)
        parts.append(f'<line class="grid" x1="{px:.1f}" y1="{by}" x2="{px:.1f}" y2="{by+bh}"/>')
        parts.append(f'<text class="tick" x="{px:.1f}" y="{by+bh+16}" text-anchor="middle">{xv:g}x</text>')

    parts.append(f'<line class="axis" x1="{bx}" y1="{by}" x2="{bx}" y2="{by+bh}"/>')
    parts.append(f'<line class="axis" x1="{bx}" y1="{by+bh}" x2="{bx+bw}" y2="{by+bh}"/>')
    parts.append(f'<text class="axis-label" x="{bx+bw/2:.1f}" y="{by+bh+40}" text-anchor="middle">Worst / Best Triton Latency Ratio (log scale)</text>')

    by_src = defaultdict(list)
    for p in progs:
        by_src[p["source_group"]].append(p)

    row_h = bh / len(SRC_ORDER)
    for idx, sg in enumerate(SRC_ORDER):
        cy = by + (idx + 0.5) * row_h
        items = by_src[sg]
        vals = [p["spread"] for p in items]
        col = SRC_COLORS[sg]
        parts.append(f'<text class="axis-label" x="{bx-10}" y="{cy+4:.1f}" text-anchor="end">{sg} ({len(vals)})</text>')
        if not vals:
            continue
        q10, q25, q50, q75, q90 = [quantile(vals, q) for q in (0.10, 0.25, 0.50, 0.75, 0.90)]
        # Whiskers (p10 - p90)
        parts.append(f'<line x1="{bx_map(q10):.1f}" y1="{cy:.1f}" x2="{bx_map(q90):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="1.8"/>')
        # IQR box
        x25, x75 = bx_map(q25), bx_map(q75)
        parts.append(f'<rect x="{x25:.1f}" y="{cy-11:.1f}" width="{max(2.0, x75-x25):.1f}" height="22" rx="3" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="1.6"/>')
        # Median line
        xm = bx_map(q50)
        parts.append(f'<line x1="{xm:.1f}" y1="{cy-13:.1f}" x2="{xm:.1f}" y2="{cy+13:.1f}" stroke="#0f172a" stroke-width="2.2"/>')
        # Median label
        parts.append(f'<text class="annot" x="{bx_map(q90)+6:.1f}" y="{cy+4:.1f}">med {q50:.2f}x</text>')
        # Jittered points
        for j, p in enumerate(items):
            jx = bx_map(p["spread"])
            jy = cy + ((j % 7) - 3) * 2.6
            tip = f"{p['pid']} | spread={p['spread']:.2f}x | best Triton={p['tr_sp']:.3f}x vs stock"
            parts.append(f'<circle class="pt" cx="{jx:.1f}" cy="{jy:.1f}" r="2.3" fill="{col}" fill-opacity="0.45"><title>{esc(tip)}</title></circle>')

    return svg_wrap(W, H, "\n".join(parts), "Fusion Headroom and Spread")


def build_fig2_latency_and_kernels(configs: list[dict]) -> str:
    """Two-panel figure: (A) Log10 Triton vs Extern Latency Histogram, (B) Triton Kernels per Config by Source."""
    W, H = 1120, 440
    parts = [
        '<text class="title" x="28" y="32">Latency Scale &amp; Kernel Complexity Across All 5,833 Collected Configs</text>',
        '<text class="subtitle" x="28" y="50">Runtimes span 4+ orders of magnitude (motivating log-MSE); full models emit 50–300+ Triton kernels per config</text>',
    ]

    # --- Panel A: Overlapping log10 histogram of Triton vs Extern ms ---
    ax, ay, aw, ah = 72, 92, 470, 285
    parts.append(f'<text class="panel-title" x="{ax}" y="{ay-12}">A. Config GPU Time Distribution: Triton vs. Extern (cuBLAS/cuDNN)</text>')
    tr_logs = [math.log10(max(1e-3, c["triton_total_ms"])) for c in configs if c["triton_total_ms"] > 0]
    ex_logs = [math.log10(max(1e-3, c["extern_total_ms"])) for c in configs if c["extern_total_ms"] > 0]

    lo, hi, nbins = -2.5, 2.5, 25
    bw_bin = (hi - lo) / nbins
    tr_hist = [0] * nbins
    ex_hist = [0] * nbins
    for v in tr_logs:
        idx = min(nbins - 1, max(0, int((v - lo) / bw_bin)))
        tr_hist[idx] += 1
    for v in ex_logs:
        idx = min(nbins - 1, max(0, int((v - lo) / bw_bin)))
        ex_hist[idx] += 1
    ymax = max(max(tr_hist), max(ex_hist)) * 1.12

    def sx(v): return ax + (v - lo) / (hi - lo) * aw
    def sy(c): return ay + ah - (c / ymax) * ah

    for tick in (-2, -1, 0, 1, 2):
        px = sx(tick)
        lbl = f"{10**tick:g} ms"
        parts.append(f'<line class="grid" x1="{px:.1f}" y1="{ay}" x2="{px:.1f}" y2="{ay+ah}"/>')
        parts.append(f'<text class="tick" x="{px:.1f}" y="{ay+ah+16}" text-anchor="middle">{lbl}</text>')
    for ytick in range(0, int(ymax) + 1, 200):
        py = sy(ytick)
        parts.append(f'<line class="grid" x1="{ax}" y1="{py:.1f}" x2="{ax+aw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="tick" x="{ax-8}" y="{py+4:.1f}" text-anchor="end">{ytick}</text>')

    for i in range(nbins):
        x0 = sx(lo + i * bw_bin)
        w0 = aw / nbins - 1.2
        h_ex = ah - (sy(ex_hist[i]) - ay)
        h_tr = ah - (sy(tr_hist[i]) - ay)
        if ex_hist[i]:
            parts.append(f'<rect x="{x0:.1f}" y="{sy(ex_hist[i]):.1f}" width="{w0:.1f}" height="{h_ex:.1f}" fill="#94a3b8" fill-opacity="0.45"><title>Extern: {ex_hist[i]} configs</title></rect>')
        if tr_hist[i]:
            parts.append(f'<rect x="{x0:.1f}" y="{sy(tr_hist[i]):.1f}" width="{w0:.1f}" height="{h_tr:.1f}" fill="#2563eb" fill-opacity="0.58"><title>Triton: {tr_hist[i]} configs</title></rect>')

    parts.append(f'<line class="axis" x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}"/>')
    parts.append(f'<line class="axis" x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}"/>')
    parts.append(f'<text class="axis-label" x="{ax+aw/2:.1f}" y="{ay+ah+40}" text-anchor="middle">Total Per-Forward GPU Time (ms, log10 scale)</text>')
    parts.append(f'<text class="axis-label" x="22" y="{ay+ah/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {ay+ah/2:.1f})">Number of Configs</text>')
    # Legend inside panel A
    parts.append(f'<rect x="{ax+14}" y="{ay+10}" width="12" height="12" fill="#2563eb" fill-opacity="0.65"/>')
    parts.append(f'<text class="tick" x="{ax+32}" y="{ay+20}">Triton total (med {statistics.median([c["triton_total_ms"] for c in configs]):.2f} ms)</text>')
    parts.append(f'<rect x="{ax+14}" y="{ay+28}" width="12" height="12" fill="#94a3b8" fill-opacity="0.55"/>')
    parts.append(f'<text class="tick" x="{ax+32}" y="{ay+38}">Extern cuBLAS/cuDNN (med {statistics.median([c["extern_total_ms"] for c in configs]):.2f} ms)</text>')

    # --- Panel B: Triton Kernel Launches per Config by Source ---
    bx, by, bw, bh = 640, 92, 445, 285
    parts.append(f'<text class="panel-title" x="{bx}" y="{by-12}">B. Triton Kernels per Config by Source (log scale)</text>')
    kmin, kmax = 1.0, 500.0

    def kx(v):
        v = max(kmin, min(kmax, v))
        return bx + (math.log10(v) - math.log10(kmin)) / (math.log10(kmax) - math.log10(kmin)) * bw

    for xv in (1, 3, 10, 30, 100, 300):
        px = kx(xv)
        parts.append(f'<line class="grid" x1="{px:.1f}" y1="{by}" x2="{px:.1f}" y2="{by+bh}"/>')
        parts.append(f'<text class="tick" x="{px:.1f}" y="{by+bh+16}" text-anchor="middle">{xv}</text>')
    parts.append(f'<line class="axis" x1="{bx}" y1="{by}" x2="{bx}" y2="{by+bh}"/>')
    parts.append(f'<line class="axis" x1="{bx}" y1="{by+bh}" x2="{bx+bw}" y2="{by+bh}"/>')
    parts.append(f'<text class="axis-label" x="{bx+bw/2:.1f}" y="{by+bh+40}" text-anchor="middle">Triton Kernels per Fusion Config (log10 scale)</text>')

    k_by_src = defaultdict(list)
    for c in configs:
        k_by_src[c["source_group"]].append(max(1, len(c["kernel_ids"])))

    row_h = bh / len(SRC_ORDER)
    for idx, sg in enumerate(SRC_ORDER):
        cy = by + (idx + 0.5) * row_h
        vals = k_by_src[sg]
        col = SRC_COLORS[sg]
        parts.append(f'<text class="axis-label" x="{bx-10}" y="{cy+4:.1f}" text-anchor="end">{sg}</text>')
        if not vals:
            continue
        q10, q25, q50, q75, q90 = [quantile(vals, q) for q in (0.10, 0.25, 0.50, 0.75, 0.90)]
        parts.append(f'<line x1="{kx(q10):.1f}" y1="{cy:.1f}" x2="{kx(q90):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="1.8"/>')
        x25, x75 = kx(q25), kx(q75)
        parts.append(f'<rect x="{x25:.1f}" y="{cy-11:.1f}" width="{max(2.0, x75-x25):.1f}" height="22" rx="3" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="1.6"/>')
        xm = kx(q50)
        parts.append(f'<line x1="{xm:.1f}" y1="{cy-13:.1f}" x2="{xm:.1f}" y2="{cy+13:.1f}" stroke="#0f172a" stroke-width="2.2"/>')
        parts.append(f'<text class="annot" x="{kx(q90)+6:.1f}" y="{cy+4:.1f}">med {int(round(q50))} (max {max(vals)})</text>')

    return svg_wrap(W, H, "\n".join(parts), "Latency and Kernel Complexity")


def build_fig3_batch_scaling_and_unseen(progs: list[dict], ds_summary: dict) -> str:
    """Two-panel figure: (A) Batch Scale Effect, (B) Unique Pre-Fusion Kernel Graphs & Unseen %."""
    W, H = 1120, 430
    parts = [
        '<text class="title" x="28" y="32">Batch Scaling &amp; Out-of-Distribution Generalization Split</text>',
        '<text class="subtitle" x="28" y="50">Larger batch sizes amplify fusion wins; canonical family splits force ~88–90% unseen kernel graphs at val/test</text>',
    ]

    # --- Panel A: Batch scale dual bars (% beating stock Triton >2% and median Triton share %) ---
    ax, ay, aw, ah = 72, 92, 460, 275
    parts.append(f'<text class="panel-title" x="{ax}" y="{ay-12}">A. Effect of Batch Scale (0.5x to 4.0x) on Fusion Headroom</text>')
    scales = [0.5, 1.0, 2.0, 4.0]
    by_sc = defaultdict(list)
    for p in progs:
        by_sc[p["batch_scale"]].append(p)

    ymax = 40.0
    def sy(v): return ay + ah - (v / ymax) * ah

    for yv in (0, 10, 20, 30, 40):
        py = sy(yv)
        parts.append(f'<line class="grid" x1="{ax}" y1="{py:.1f}" x2="{ax+aw}" y2="{py:.1f}"/>')
        parts.append(f'<text class="tick" x="{ax-8}" y="{py+4:.1f}" text-anchor="end">{yv}%</text>')

    group_w = aw / len(scales)
    for i, sc in enumerate(scales):
        items = by_sc[sc]
        beat_pct = 100.0 * sum(1 for p in items if p["tr_sp"] > 1.02) / max(1, len(items))
        med_frac = 100.0 * statistics.median([p["tr_frac"] for p in items]) if items else 0.0
        gx = ax + i * group_w + group_w * 0.16
        bw_bar = group_w * 0.30

        # Bar 1: % beating stock >2%
        y1 = sy(beat_pct)
        parts.append(f'<rect x="{gx:.1f}" y="{y1:.1f}" width="{bw_bar:.1f}" height="{ay+ah-y1:.1f}" rx="3" fill="#2563eb"/>')
        parts.append(f'<text class="annot" x="{gx+bw_bar/2:.1f}" y="{y1-6:.1f}" text-anchor="middle">{beat_pct:.1f}%</text>')

        # Bar 2: median Triton share %
        gx2 = gx + bw_bar + 6
        y2 = sy(med_frac)
        parts.append(f'<rect x="{gx2:.1f}" y="{y2:.1f}" width="{bw_bar:.1f}" height="{ay+ah-y2:.1f}" rx="3" fill="#059669" fill-opacity="0.78"/>')
        parts.append(f'<text class="annot" x="{gx2+bw_bar/2:.1f}" y="{y2-6:.1f}" text-anchor="middle">{med_frac:.1f}%</text>')

        parts.append(f'<text class="axis-label" x="{ax+(i+0.5)*group_w:.1f}" y="{ay+ah+20}" text-anchor="middle">{sc:g}x (n={len(items)})</text>')

    parts.append(f'<line class="axis" x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}"/>')
    parts.append(f'<line class="axis" x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}"/>')
    parts.append(f'<rect x="{ax+12}" y="{ay+6}" width="12" height="12" rx="2" fill="#2563eb"/>')
    parts.append(f'<text class="tick" x="{ax+29}" y="{ay+16}">% Workloads Beating Stock Triton (&gt;2%)</text>')
    parts.append(f'<rect x="{ax+12}" y="{ay+24}" width="12" height="12" rx="2" fill="#059669" fill-opacity="0.78"/>')
    parts.append(f'<text class="tick" x="{ax+29}" y="{ay+34}">Median Triton Share of GPU Time (%)</text>')

    # --- Panel B: Unique Pre-Fusion Kernel Graphs (Seen vs Unseen in Train) ---
    bx, by, bw, bh = 630, 92, 455, 275
    parts.append(f'<text class="panel-title" x="{bx}" y="{by-12}">B. Unique Pre-Fusion Kernel Graphs per Split</text>')
    splits = [("train", "Train\n(58 full + 78 L2)"), ("validation", "Validation\n(7 full + 10 L2)"), ("test", "Test\n(8 full + 10 L2)")]
    kmax = max(ds_summary[s]["unique_kernel_sigs"] for s, _ in splits) * 1.18

    def bsy(v): return by + bh - (v / kmax) * bh

    for yv in (0, 5000, 10000, 15000, 20000):
        if yv <= kmax:
            py = bsy(yv)
            parts.append(f'<line class="grid" x1="{bx}" y1="{py:.1f}" x2="{bx+bw}" y2="{py:.1f}"/>')
            parts.append(f'<text class="tick" x="{bx-8}" y="{py+4:.1f}" text-anchor="end">{yv:,}</text>')

    gw = bw / len(splits)
    for i, (sp, lbl) in enumerate(splits):
        tot = ds_summary[sp]["unique_kernel_sigs"]
        unseen = ds_summary[sp]["unseen_in_train"] if sp != "train" else 0
        seen = tot - unseen
        x0 = bx + i * gw + gw * 0.25
        bar_w = gw * 0.50

        if sp == "train":
            y_top = bsy(tot)
            parts.append(f'<rect x="{x0:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{by+bh-y_top:.1f}" rx="4" fill="#334155"/>')
            parts.append(f'<text class="annot" x="{x0+bar_w/2:.1f}" y="{y_top-7:.1f}" text-anchor="middle">{tot:,}</text>')
        else:
            y_seen = bsy(seen)
            y_tot = bsy(tot)
            parts.append(f'<rect x="{x0:.1f}" y="{y_seen:.1f}" width="{bar_w:.1f}" height="{by+bh-y_seen:.1f}" fill="#94a3b8"/>')
            parts.append(f'<rect x="{x0:.1f}" y="{y_tot:.1f}" width="{bar_w:.1f}" height="{y_seen-y_tot:.1f}" rx="3" fill="#dc2626" fill-opacity="0.82"/>')
            pct = 100.0 * unseen / max(1, tot)
            parts.append(f'<text class="annot" x="{x0+bar_w/2:.1f}" y="{y_tot-7:.1f}" text-anchor="middle">{tot:,} ({pct:.1f}% unseen)</text>')

        lines = lbl.split("\n")
        parts.append(f'<text class="axis-label" x="{x0+bar_w/2:.1f}" y="{by+bh+18}" text-anchor="middle">{lines[0]}</text>')
        parts.append(f'<text class="tick" x="{x0+bar_w/2:.1f}" y="{by+bh+33}" text-anchor="middle">{lines[1]}</text>')

    parts.append(f'<line class="axis" x1="{bx}" y1="{by}" x2="{bx}" y2="{by+bh}"/>')
    parts.append(f'<line class="axis" x1="{bx}" y1="{by+bh}" x2="{bx+bw}" y2="{by+bh}"/>')
    parts.append(f'<rect x="{bx+230}" y="{by+10}" width="12" height="12" rx="2" fill="#dc2626" fill-opacity="0.82"/>')
    parts.append(f'<text class="tick" x="{bx+247}" y="{by+20}">Unseen in Train (OOD)</text>')
    parts.append(f'<rect x="{bx+230}" y="{by+28}" width="12" height="12" rx="2" fill="#94a3b8"/>')
    parts.append(f'<text class="tick" x="{bx+247}" y="{by+38}">Seen in Train</text>')

    return svg_wrap(W, H, "\n".join(parts), "Batch Scaling and Generalization Split")


def build_fig4_hbm_vs_latency(configs: list[dict]) -> str:
    """2x2 small multiples: External HBM Bytes vs Measured Triton ms inside 4 real models."""
    W, H = 1120, 660
    parts = [
        '<text class="title" x="28" y="32">Why Simple Byte-Minimization Heuristics Fail: External HBM Bytes vs. Measured Triton Latency</text>',
        '<text class="subtitle" x="28" y="50">Each point is one legal fusion partition (PyTorch 2.9.1 bf16, A100). Same HBM bytes can yield very different Triton runtimes.</text>',
    ]
    # Legend
    parts.append('<circle cx="710" cy="44" r="4.5" fill="#3b82f6" fill-opacity="0.65"/><text class="tick" x="720" y="48">Random legal fusion</text>')
    parts.append('<rect x="838" y="39" width="9" height="9" fill="#f59e0b" stroke="#0f172a" stroke-width="1"/><text class="tick" x="853" y="48">Stock torch.compile</text>')
    parts.append('<polygon points="972,38 978,49 966,49" fill="#64748b"/><text class="tick" x="983" y="48">Unfused</text>')
    parts.append('<polygon points="1044,38 1050,44 1044,50 1038,44" fill="#10b981" stroke="#0f172a" stroke-width="1"/><text class="tick" x="1055" y="48">Oracle Best</text>')

    by_pid = defaultdict(list)
    for c in configs:
        by_pid[c["program_id"]].append(c)

    targets = [
        ("kb_l3_46_NetVladWithGhostClusters__bs4", "NetVladWithGhostClusters (4x, kb_l3)"),
        ("exp_hf_perceiver__bs4", "HuggingFace Perceiver (4x, transformers)"),
        ("exp_timm_fastvit_t8__bs0p5", "timm fastvit_t8 (0.5x, timm)"),
        ("exp_timm_tiny_vit_11m_224__bs1", "timm tiny_vit_11m (1x, timm)"),
    ]

    pw, ph = 465, 225
    coords = [(72, 92), (618, 92), (72, 388), (618, 388)]

    for (pid, title), (ox, oy) in zip(targets, coords):
        cfgs = by_pid.get(pid, [])
        if not cfgs:
            continue
        xs = [c["tabular"]["total_bytes_raw"] / 1e6 for c in cfgs]  # MB
        ys = [c["triton_total_ms"] for c in cfgs]
        xmin, xmax = min(xs) * 0.92, max(xs) * 1.06
        ymin, ymax = min(ys) * 0.90, max(ys) * 1.08
        if xmax <= xmin:
            xmax = xmin + 1.0
        if ymax <= ymin:
            ymax = ymin + 0.1

        def sx(v): return ox + (v - xmin) / (xmax - xmin) * pw
        def sy(v): return oy + ph - (v - ymin) / (ymax - ymin) * ph

        base = next((c for c in cfgs if c.get("policy") == "baseline"), None)
        best = min(cfgs, key=lambda c: c["triton_total_ms"])
        gain = (base["triton_total_ms"] / best["triton_total_ms"]) if base else 1.0
        parts.append(f'<text class="panel-title" x="{ox}" y="{oy-10}">{esc(title)} — {len(cfgs)} cfgs, Oracle {gain:.2f}x vs Stock</text>')

        for k in range(5):
            xv = xmin + k * (xmax - xmin) / 4
            px = sx(xv)
            parts.append(f'<line class="grid" x1="{px:.1f}" y1="{oy}" x2="{px:.1f}" y2="{oy+ph}"/>')
            parts.append(f'<text class="tick" x="{px:.1f}" y="{oy+ph+15}" text-anchor="middle">{xv:.0f} MB</text>')
            yv = ymin + k * (ymax - ymin) / 4
            py = sy(yv)
            parts.append(f'<line class="grid" x1="{ox}" y1="{py:.1f}" x2="{ox+pw}" y2="{py:.1f}"/>')
            parts.append(f'<text class="tick" x="{ox-7}" y="{py+4:.1f}" text-anchor="end">{yv:.2f}</text>')

        parts.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy+ph}"/>')
        parts.append(f'<line class="axis" x1="{ox}" y1="{oy+ph}" x2="{ox+pw}" y2="{oy+ph}"/>')
        parts.append(f'<text class="axis-label" x="{ox+pw/2:.1f}" y="{oy+ph+34}" text-anchor="middle">External HBM Read+Write (MB)</text>')
        parts.append(f'<text class="axis-label" x="{ox-48}" y="{oy+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {ox-48} {oy+ph/2:.1f})">Triton Time (ms)</text>')

        for c in cfgs:
            cx, cy = sx(c["tabular"]["total_bytes_raw"] / 1e6), sy(c["triton_total_ms"])
            pol = c.get("policy")
            tip = f"{pol} | HBM={c['tabular']['total_bytes_raw']/1e6:.1f} MB | Triton={c['triton_total_ms']:.3f} ms | Whole={c['latency_ms']:.3f} ms | {len(c['kernel_ids'])} kernels"
            if c is best:
                parts.append(f'<polygon class="pt" points="{cx:.1f},{cy-7:.1f} {cx+7:.1f},{cy:.1f} {cx:.1f},{cy+7:.1f} {cx-7:.1f},{cy:.1f}" fill="#10b981" stroke="#0f172a" stroke-width="1.3"><title>ORACLE BEST: {esc(tip)}</title></polygon>')
            elif pol == "baseline":
                parts.append(f'<rect class="pt" x="{cx-5.5:.1f}" y="{cy-5.5:.1f}" width="11" height="11" fill="#f59e0b" stroke="#0f172a" stroke-width="1.3"><title>STOCK torch.compile: {esc(tip)}</title></rect>')
            elif pol == "scheduler_unfused":
                parts.append(f'<polygon class="pt" points="{cx:.1f},{cy-6.5:.1f} {cx+6.5:.1f},{cy+5.5:.1f} {cx-6.5:.1f},{cy+5.5:.1f}" fill="#64748b" stroke="#0f172a" stroke-width="1.0"><title>UNFUSED: {esc(tip)}</title></polygon>')
            else:
                parts.append(f'<circle class="pt" cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="#3b82f6" fill-opacity="0.68"><title>{esc(tip)}</title></circle>')

    return svg_wrap(W, H, "\n".join(parts), "External HBM Bytes vs Measured Triton Latency")


def main() -> None:
    ds = json.loads(gzip.open(DATASET_PATH, "rt", encoding="utf-8").read())
    ds_summary = json.loads((DATASET_PATH.parent / "summary.json").read_text(encoding="utf-8"))
    configs = ds["configs"]

    by_prog = defaultdict(list)
    for c in configs:
        by_prog[c["program_id"]].append(c)

    progs = []
    for pid, rows in sorted(by_prog.items()):
        if len(rows) < 2:
            continue
        base = next((r for r in rows if r.get("policy") == "baseline"), None)
        if not base or base["triton_total_ms"] <= 0:
            continue
        best_tr = min(rows, key=lambda r: r["triton_total_ms"])
        worst_tr = max(rows, key=lambda r: r["triton_total_ms"])
        best_wh = min(rows, key=lambda r: r["latency_ms"])
        tot_gpu = base["triton_total_ms"] + base["extern_total_ms"]
        progs.append({
            "pid": pid,
            "family": base["family"],
            "source_group": base["source_group"],
            "batch_scale": base["batch_scale"],
            "split": base["split"],
            "n_cfgs": len(rows),
            "tr_sp": base["triton_total_ms"] / best_tr["triton_total_ms"],
            "wh_sp": base["latency_ms"] / best_wh["latency_ms"],
            "spread": worst_tr["triton_total_ms"] / best_tr["triton_total_ms"],
            "tr_frac": (base["triton_total_ms"] / tot_gpu) if tot_gpu > 0 else 0.0,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = [
        ("01_headroom_and_spread.svg", build_fig1_headroom_and_spread(progs)),
        ("02_latency_and_kernels.svg", build_fig2_latency_and_kernels(configs)),
        ("03_batch_scaling_and_unseen.svg", build_fig3_batch_scaling_and_unseen(progs, ds_summary)),
        ("04_hbm_bytes_vs_triton_latency.svg", build_fig4_hbm_vs_latency(configs)),
    ]
    for fname, content in figs:
        (OUT_DIR / fname).write_text(content, encoding="utf-8")
        print(f"Wrote {OUT_DIR / fname}")

    # Combined interactive HTML gallery (hover any point for exact model/config tooltip!)
    cards = "\n".join(
        f'<section class="card"><h2>{esc(fname)}</h2><div class="svg-wrap">{content}</div></section>'
        for fname, content in figs
    )
    dashboard = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PyTorch 2.9.1 bf16 Fusion Dataset — EDA Dashboard</title>
<style>
  body {{ margin: 0; padding: 28px; background: #f8fafc; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .sub {{ color: #475569; margin: 0 0 24px; font-size: 14px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(15,23,42,0.05); }}
  .card h2 {{ margin: 0 0 12px; font-size: 14px; color: #64748b; font-family: ui-monospace, monospace; }}
  .svg-wrap {{ overflow-x: auto; }}
  svg {{ max-width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
  <h1>PyTorch 2.9.1 + Triton 3.5 (bf16, A100-40GB) — Dataset EDA</h1>
  <p class="sub">5,833 valid configs · 826 workloads (590 multi-config) · 27,585 unique pre-fusion kernel graphs · 100% CUDA Graph replay · Hover any point for details.</p>
  {cards}
</body>
</html>
"""
    dash_path = OUT_DIR / "eda_dashboard.html"
    dash_path.write_text(dashboard, encoding="utf-8")
    print(f"Wrote {dash_path}")


if __name__ == "__main__":
    main()
