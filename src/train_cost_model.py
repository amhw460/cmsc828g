#!/usr/bin/env python3
"""
Additive per-kernel GNN cost model trainer and evaluator for TorchInductor fusion.

Instead of predicting whole-program latency directly from a monolithic graph, we
model a fusion partition P as the sum of its individual Triton kernel runtimes:
    f(P) = sum_{k in P} g(k)

Each kernel k is encoded from its pre-fusion SchedulerNode graph — 55 node
features (node kind, dtype, iteration space, HBM read/write bytes, shape, and
25-op vocabulary) and 4 edge features (producer/consumer direction, log bytes
kept in registers/SRAM, and broadcast/strided flag) — using DeepSets, GraphSAGE,
GINEConv, or our best model: Roofline-GINE, which starts from a learned
3-parameter physical roofline prior (a * HBM_bytes + b * numel + c * launches)
and predicts a bounded multiplicative residual via GINEConv.

Training combines three signals:
  1. Partition-level log-MSE on total Triton runtime (inverse family-weighted).
  2. Per-kernel log-MSE directly against CUPTI kernel timings.
  3. Within-workload ListMLE ranking loss so the model gets the relative ordering
     of candidate partitions right (not just absolute ms).

Supports both fixed train/val/test evaluation and family-grouped K-fold CV
(--cv-folds 5) where every model architecture family is 100% unseen when tested.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.stats import kendalltau, spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_dataset(path: Path) -> dict:
    """Load the gzipped pre-fusion kernel graph dataset produced by build_kernel_graphs.py."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def compute_family_weights(configs: list[dict]) -> np.ndarray:
    """Inverse family-frequency weights (mean 1.0) so large families don't dominate the loss."""
    counts = defaultdict(int)
    for c in configs:
        counts[c["family"]] += 1
    w = np.array([1.0 / counts[c["family"]] for c in configs], dtype=np.float64)
    return w * (len(w) / w.sum())


def compute_norm_stats(train_configs, kernels):
    """Fit node/edge standardization stats strictly on training kernels (zero val/test leakage)."""
    train_kids = {kid for c in train_configs for kid in c["kernel_ids"]}
    xs, es = [], []
    for kid in sorted(train_kids):
        g = kernels[kid]["graph"]
        xs.append(np.asarray(g["x"], dtype=np.float32))
        if g.get("edge_attr"):
            es.append(np.asarray(g["edge_attr"], dtype=np.float32))

    all_x = np.concatenate(xs, axis=0)
    x_mean, x_std = all_x.mean(axis=0).astype(np.float32), np.where(all_x.std(axis=0) < 1e-6, 1.0, all_x.std(axis=0)).astype(np.float32)
    if es:
        all_e = np.concatenate(es, axis=0)
        e_mean, e_std = all_e.mean(axis=0).astype(np.float32), np.where(all_e.std(axis=0) < 1e-6, 1.0, all_e.std(axis=0)).astype(np.float32)
    else:
        e_mean, e_std = np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)
    return x_mean, x_std, e_mean, e_std


def prepare_split_tensors(configs, kernels, x_mean, x_std, e_mean, e_std):
    """
    Pack all unique kernels in a split into one flat graph batch plus config-to-kernel
    index arrays so an entire epoch runs as a single vectorized forward pass.
    Also aggregates per-kernel CUPTI median timings strictly within this split.
    """
    unique_kids, kid_to_idx, cfg_idx_list, kern_idx_list = [], {}, [], []
    fam_w = compute_family_weights(configs).astype(np.float32)
    k_obs_ms, k_obs_w = [], []

    for ci, cfg in enumerate(configs):
        k_ms, cw = cfg.get("kernel_cupti_ms"), float(fam_w[ci])
        for j, kid in enumerate(cfg["kernel_ids"]):
            if kid not in kid_to_idx:
                kid_to_idx[kid] = len(unique_kids); unique_kids.append(kid); k_obs_ms.append([]); k_obs_w.append([])
            ki = kid_to_idx[kid]
            cfg_idx_list.append(ci); kern_idx_list.append(ki)
            if k_ms and j < len(k_ms) and k_ms[j] is not None and k_ms[j] > 0.0:
                k_obs_ms[ki].append(float(k_ms[j])); k_obs_w[ki].append(cw)

    xs, srcs, dsts, eas, n2k, k_phys, off = [], [], [], [], [], [], 0
    for ki, kid in enumerate(unique_kids):
        g, ksum = kernels[kid]["graph"], kernels[kid]["summary"]
        x = (np.asarray(g["x"], dtype=np.float32) - x_mean) / x_std
        xs.append(x); n2k.append(np.full(len(x), ki, dtype=np.int64))
        # Physical roofline features per kernel: [HBM GB, 10M elements, launch_const=1.0]
        k_phys.append([float(ksum.get("read_bytes", 0) + ksum.get("write_bytes", 0)) / 1e9, float(ksum.get("numel", 0)) / 1e7, 1.0])
        ei = g.get("edge_index")
        if ei and len(ei[0]) > 0:
            srcs.append(np.asarray(ei[0], dtype=np.int64) + off); dsts.append(np.asarray(ei[1], dtype=np.int64) + off)
            eas.append((np.asarray(g["edge_attr"], dtype=np.float32) - e_mean) / e_std)
        off += len(x)

    y_k, y_k_mask, k_fam_w = np.zeros(len(unique_kids), dtype=np.float32), np.zeros(len(unique_kids), dtype=bool), np.ones(len(unique_kids), dtype=np.float32)
    for ki in range(len(unique_kids)):
        if k_obs_ms[ki]:
            y_k[ki], y_k_mask[ki], k_fam_w[ki] = float(np.median(k_obs_ms[ki])), True, float(np.mean(k_obs_w[ki]))

    src_t = torch.from_numpy(np.concatenate(srcs, 0)) if srcs else torch.zeros(0, dtype=torch.long)
    dst_t = torch.from_numpy(np.concatenate(dsts, 0)) if dsts else torch.zeros(0, dtype=torch.long)
    ea_t = torch.from_numpy(np.concatenate(eas, 0)) if eas else torch.zeros((0, len(e_mean)), dtype=torch.float32)

    by_prog, base_to_scale = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for i, c in enumerate(configs):
        by_prog[c["program_id"]].append(i)
        base_to_scale[c["program_id"].rsplit("__bs", 1)[0]][float(c["batch_scale"])].append(i)

    cfg_to_kerns = [[] for _ in range(len(configs))]
    for ci, ki in zip(cfg_idx_list, kern_idx_list):
        cfg_to_kerns[ci].append(ki)

    return {
        "x": torch.from_numpy(np.concatenate(xs, 0)), "src": src_t, "dst": dst_t, "edge_attr": ea_t,
        "node_to_kernel": torch.from_numpy(np.concatenate(n2k, 0)), "k_phys": torch.tensor(k_phys, dtype=torch.float32),
        "num_kernels": len(unique_kids), "y_kernel": torch.from_numpy(y_k), "y_kernel_mask": torch.from_numpy(y_k_mask),
        "kern_fam_weights": torch.from_numpy(k_fam_w), "cfg_idx": torch.tensor(cfg_idx_list, dtype=torch.long),
        "kern_idx": torch.tensor(kern_idx_list, dtype=torch.long), "cfg_to_kerns": cfg_to_kerns, "num_configs": len(configs),
        "y_triton": torch.tensor([c["triton_total_ms"] for c in configs], dtype=torch.float32),
        "y_whole": torch.tensor([c["latency_ms"] for c in configs], dtype=torch.float32),
        "fam_weights": torch.from_numpy(fam_w),
        "multi_prog_groups": [torch.tensor(v, dtype=torch.long) for _, v in sorted(by_prog.items()) if len(v) >= 2],
        "base_to_scale_progs": {b: dict(m) for b, m in sorted(base_to_scale.items())},
    }


def scatter_sum_and_max(h: torch.Tensor, index: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Pool node embeddings into kernel embeddings by concatenating sum-pool and max-pool."""
    dim = h.size(1)
    s = torch.zeros(num_groups, dim, dtype=h.dtype, device=h.device)
    s.index_add_(0, index, h)
    m = torch.full((num_groups, dim), -1e9, dtype=h.dtype, device=h.device)
    m.scatter_reduce_(0, index.unsqueeze(1).expand_as(h), h, reduce="amax", include_self=True)
    return torch.cat([s, torch.where(m < -1e8, torch.zeros_like(m), m)], dim=1)


class GraphSAGELayer(nn.Module):
    """Mean-aggregation GraphSAGE layer (baseline that ignores edge attributes)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.lin_self, self.lin_neigh = nn.Linear(hidden_dim, hidden_dim), nn.Linear(hidden_dim, hidden_dim)
        self.norm, self.dropout = nn.LayerNorm(hidden_dim), nn.Dropout(dropout)

    def forward(self, h, src, dst, edge_attr):
        n, d = h.shape
        neigh, deg = torch.zeros(n, d, dtype=h.dtype, device=h.device), torch.zeros(n, 1, dtype=h.dtype, device=h.device)
        if src.numel() > 0:
            neigh.index_add_(0, dst, h[src])
            deg.index_add_(0, dst, torch.ones(dst.numel(), 1, dtype=h.dtype, device=h.device))
        return self.norm(h + self.dropout(F.relu(self.lin_self(h) + self.lin_neigh(neigh / deg.clamp(min=1.0)))))


class GINEConvLayer(nn.Module):
    """Edge-aware GINEConv layer that injects fusion edge features (direction, bytes, stridedness) into messages."""

    def __init__(self, hidden_dim: int, edge_dim: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.edge_proj, self.eps = nn.Linear(edge_dim, hidden_dim), nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, src, dst, edge_attr):
        agg = torch.zeros_like(h)
        if src.numel() > 0:
            agg.index_add_(0, dst, F.relu(h[src] + self.edge_proj(edge_attr)))
        return self.norm(h + self.mlp((1.0 + self.eps) * h + agg))


class AdditiveKernelNet(nn.Module):
    """
    Per-kernel runtime predictor summed over all kernels in a fusion partition.

    Supports `deepsets`, `graphsage`, `gine`, and `roofline_gine`. In `roofline_gine`,
    each kernel's runtime is `roofline_prior(k) * exp(2 * tanh(gnn_residual(k)))`,
    initialized with a zero residual head so training starts on the physical roofline
    curve and smoothly learns fusion-specific corrections.
    """

    def __init__(self, in_dim, edge_dim=4, hidden_dim=64, num_layers=2, dropout=0.15, arch="gine", roofline_init=None):
        super().__init__()
        self.arch, self.use_roofline = arch, arch.startswith("roofline_")
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        if arch == "deepsets":
            self.layers = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(hidden_dim)) for _ in range(num_layers)])
        elif arch == "graphsage":
            self.layers = nn.ModuleList([GraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        elif arch in ("gine", "roofline_gine"):
            self.layers = nn.ModuleList([GINEConvLayer(hidden_dim, edge_dim=edge_dim, dropout=dropout) for _ in range(num_layers)])
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1))
        if self.use_roofline:
            init = np.array([0.8, 0.01, 0.008], dtype=np.float32) if roofline_init is None else roofline_init
            self.roofline_raw = nn.Parameter(torch.tensor(np.log(np.expm1(np.clip(init, 1e-5, None))), dtype=torch.float32))
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        else:
            nn.init.normal_(self.head[-1].weight, std=0.02); nn.init.constant_(self.head[-1].bias, 0.0)

    def forward(self, batch, return_kernel_times=False):
        """Predict per-config total Triton ms (and optionally per-kernel ms for CUPTI supervision)."""
        h = self.input_proj(batch["x"])
        for layer in self.layers:
            h = (h + layer(h)) if self.arch == "deepsets" else layer(h, batch["src"], batch["dst"], batch["edge_attr"])

        raw = self.head(scatter_sum_and_max(h, batch["node_to_kernel"], batch["num_kernels"])).squeeze(-1)
        if self.use_roofline:
            k_time = (batch["k_phys"] @ F.softplus(self.roofline_raw)).clamp(min=1e-5) * torch.exp(torch.tanh(raw) * 2.0)
        else:
            k_time = 0.01 * torch.exp(raw.clamp(-8.0, 9.0))

        cfg_time = torch.zeros(batch["num_configs"], dtype=k_time.dtype, device=k_time.device)
        cfg_time.index_add_(0, batch["cfg_idx"], k_time[batch["kern_idx"]])
        cfg_time = cfg_time.clamp(min=1e-6)
        return (cfg_time, k_time.clamp(min=1e-6)) if return_kernel_times else cfg_time


def compute_listmle_loss(pred_ms, true_ms, prog_groups):
    """
    Plackett-Luce ListMLE ranking loss computed independently within each workload's
    candidate pool. Uses `-log(pred_ms)` as score so faster partitions rank higher.
    """
    if not prog_groups:
        return torch.tensor(0.0, dtype=pred_ms.dtype, device=pred_ms.device)
    scores = -torch.log(pred_ms.clamp(min=1e-6))
    losses = []
    for idxs in prog_groups:
        s_sorted = scores[idxs][torch.argsort(true_ms[idxs], descending=False)]
        lse = torch.flip(torch.logcumsumexp(torch.flip(s_sorted, dims=[0]), dim=0), dims=[0])
        losses.append((lse - s_sorted).mean())
    return torch.stack(losses).mean()


def evaluate_predictions(configs, preds, rank_only=False):
    """
    Compute regression accuracy (log-RMSE, MAPE) and within-workload ranking /
    compiler-selection metrics (Kendall's Tau, Spearman's Rho, Top-1/Top-5 regret,
    geomean Triton & whole-model speedups vs. stock torch.compile, and regressions).
    """
    y_true, y_pred = np.array([c["triton_total_ms"] for c in configs], dtype=np.float64), np.asarray(preds, dtype=np.float64)
    if rank_only:
        log_rmse = mape = float("nan")
    else:
        log_rmse = float(np.sqrt(np.mean((np.log(np.clip(y_pred, 1e-6, None)) - np.log(np.clip(y_true, 1e-6, None))) ** 2)))
        mape = float(np.mean(np.abs(y_pred - y_true) / np.clip(y_true, 1e-6, None)) * 100.0)

    by_prog = defaultdict(list)
    for i, c in enumerate(configs):
        by_prog[c["program_id"]].append((i, c))

    taus, rhos, regrets, top5_regrets, tr_sp, whl_sp = [], [], [], [], [], []
    fam_taus, fam_regrets, fam_tr = defaultdict(list), defaultdict(list), defaultdict(list)
    regr_any = regr_gt2 = n_multi = 0

    for _, items in sorted(by_prog.items()):
        if len(items) < 2:
            continue
        n_multi += 1
        idxs, cfgs = [i for i, _ in items], [c for _, c in items]
        fam, t_true, t_pred = cfgs[0]["family"], y_true[idxs], y_pred[idxs]
        if np.std(t_pred) < 1e-12 or np.std(t_true) < 1e-12:
            tau = rho = 0.0
        else:
            tau, rho = float(kendalltau(t_true, t_pred).statistic), float(spearmanr(t_true, t_pred).statistic)
            tau, rho = (0.0 if math.isnan(tau) else tau), (0.0 if math.isnan(rho) else rho)
        taus.append(tau); rhos.append(rho); fam_taus[fam].append(tau)

        order = np.argsort(t_pred)
        pick, best_tr = cfgs[int(order[0])], float(np.min(t_true))
        reg = (pick["triton_total_ms"] / best_tr - 1.0) * 100.0
        regrets.append(reg); fam_regrets[fam].append(reg)
        top5_regrets.append((float(np.min(t_true[order[: min(5, len(order))]])) / best_tr - 1.0) * 100.0)

        base = next((c for c in cfgs if c.get("policy") == "baseline"), None)
        if base and pick["triton_total_ms"] > 0:
            sp = base["triton_total_ms"] / pick["triton_total_ms"]
            tr_sp.append(sp); whl_sp.append(base["latency_ms"] / pick["latency_ms"]); fam_tr[fam].append(sp)
            if pick["triton_total_ms"] > base["triton_total_ms"]:
                regr_any += 1
            if sp < 1.0 / 1.02:
                regr_gt2 += 1

    gm = lambda v: float(np.exp(np.mean(np.log(np.clip(v, 1e-6, None))))) if v else 1.0
    return {
        "n_configs": len(configs), "n_multi_prog": n_multi, "n_multi_fam": len(fam_taus), "log_rmse": log_rmse, "mape_pct": mape,
        "kendall_tau": float(np.mean(taus)) if taus else 0.0, "spearman_rho": float(np.mean(rhos)) if rhos else 0.0,
        "top1_regret_pct": float(np.mean(regrets)) if regrets else 0.0, "top5_regret_pct": float(np.mean(top5_regrets)) if top5_regrets else 0.0,
        "triton_speedup_geo": gm(tr_sp), "whole_speedup_geo": gm(whl_sp), "regressions_any": regr_any, "regressions_gt2": regr_gt2,
        "fam_macro_tau": float(np.mean([np.mean(v) for v in fam_taus.values()])) if fam_taus else 0.0,
        "fam_macro_regret_pct": float(np.mean([np.mean(v) for v in fam_regrets.values()])) if fam_regrets else 0.0,
        "fam_macro_triton_sp": gm([gm(v) for v in fam_tr.values()]) if fam_tr else 1.0,
    }


def evaluate_by_batch_scale(configs, preds, rank_only=False):
    """Break down test metrics separately across 0.5x, 1x, 2x, and 4x batch scales."""
    preds_arr = np.asarray(preds, dtype=np.float64)
    return {f"{sc:g}x": evaluate_predictions([configs[i] for i in idxs], preds_arr[idxs], rank_only=rank_only)
            for sc in sorted({float(c["batch_scale"]) for c in configs})
            for idxs in [[i for i, c in enumerate(configs) if float(c["batch_scale"]) == sc]]}


def evaluate_topk_with_stock(configs, preds, k=3):
    """
    Simulate Top-K + Stock autotuning on offline measured pools: take the GNN's
    top-K lowest-predicted partitions plus stock torch.compile and pick the fastest
    actual measured latency (guarantees zero regressions vs. stock).
    """
    preds_arr = np.asarray(preds, dtype=np.float64)
    by_prog = defaultdict(list)
    for i, c in enumerate(configs):
        by_prog[c["program_id"]].append((i, c))

    per_prog = []
    for pid, items in sorted(by_prog.items()):
        if len(items) < 2:
            continue
        cfgs = [c for _, c in items]
        base = next((c for c in cfgs if c.get("policy") == "baseline"), None)
        if base is None:
            continue
        order = np.argsort(preds_arr[[i for i, _ in items]])
        topk_cfgs = [cfgs[int(j)] for j in order[: min(k, len(order))]]
        pool = topk_cfgs + [base]

        stock_w, stock_t = float(base["latency_ms"]), float(base["triton_total_ms"])
        best_w, best_t = min(float(c["latency_ms"]) for c in pool), min(float(c["triton_total_ms"]) for c in pool)
        oracle_w, oracle_t = min(float(c["latency_ms"]) for c in cfgs), min(float(c["triton_total_ms"]) for c in cfgs)
        top1_w, top1_t = float(topk_cfgs[0]["latency_ms"]), float(topk_cfgs[0]["triton_total_ms"])
        per_prog.append({
            "program_id": pid, "family": cfgs[0]["family"], "source": cfgs[0]["source_group"],
            "batch_scale": cfgs[0]["batch_scale"], "num_configs": len(cfgs),
            "stock_total_ms": stock_w, "top3_total_ms": best_w, "oracle_total_ms": oracle_w,
            "top3_speedup": stock_w / best_w, "oracle_speedup": stock_w / oracle_w,
            "top3_triton_speedup": stock_t / best_t if best_t > 0 else 1.0,
            "oracle_triton_speedup": stock_t / oracle_t if oracle_t > 0 else 1.0,
            "top1_whole_speedup": stock_w / top1_w, "top1_triton_speedup": stock_t / top1_t if top1_t > 0 else 1.0,
        })

    gm = lambda vals: float(np.exp(np.mean(np.log(np.clip(vals, 1e-6, None))))) if vals else 1.0
    summary = {
        "n_workloads": len(per_prog), "n_families": len({r["family"] for r in per_prog}),
        "top1_whole_geomean": gm([r["top1_whole_speedup"] for r in per_prog]), "top1_triton_geomean": gm([r["top1_triton_speedup"] for r in per_prog]),
        "top1_whole_wins_gt2": sum(r["top1_whole_speedup"] > 1.02 for r in per_prog), "top1_whole_regr_gt2": sum(r["top1_whole_speedup"] < 1.0 / 1.02 for r in per_prog),
        "top3_whole_geomean": gm([r["top3_speedup"] for r in per_prog]), "top3_whole_mean": float(np.mean([r["top3_speedup"] for r in per_prog])) if per_prog else 1.0,
        "top3_triton_geomean": gm([r["top3_triton_speedup"] for r in per_prog]), "top3_triton_mean": float(np.mean([r["top3_triton_speedup"] for r in per_prog])) if per_prog else 1.0,
        "top3_whole_wins_gt2": sum(r["top3_speedup"] > 1.02 for r in per_prog),
        "oracle_whole_geomean": gm([r["oracle_speedup"] for r in per_prog]), "oracle_triton_geomean": gm([r["oracle_triton_speedup"] for r in per_prog]),
    }
    return summary, per_prog


def run_roofline_baseline(train_cfgs, eval_cfgs_map):
    """Fit a 3-parameter physical roofline baseline (`a*HBM_GB + b*10M_elems + c*launches`) in log space."""
    feats = lambda cfgs: torch.from_numpy(np.array([[c["tabular"]["total_bytes_raw"] / 1e9, c["tabular"]["total_numel_raw"] / 1e7, c["tabular"]["num_triton_launches"]] for c in cfgs], dtype=np.float32))
    X_tr, y_tr = feats(train_cfgs), torch.tensor([c["triton_total_ms"] for c in train_cfgs], dtype=torch.float32)
    w_tr = torch.from_numpy(compute_family_weights(train_cfgs).astype(np.float32))

    raw_p = nn.Parameter(torch.tensor([-0.5, -4.0, -4.5], dtype=torch.float32))
    opt = torch.optim.Adam([raw_p], lr=0.05)
    for _ in range(1000):
        opt.zero_grad()
        pred = (X_tr @ F.softplus(raw_p)).clamp(min=1e-6)
        (w_tr * (torch.log(pred) - torch.log(y_tr.clamp(min=1e-6))) ** 2).mean().backward()
        opt.step()

    with torch.no_grad():
        p = F.softplus(raw_p)
        return {k: (feats(v) @ p).clamp(min=1e-6).numpy() for k, v in eval_cfgs_map.items()}, p.numpy().copy()


def train_additive_nn(train_cfgs, train_packed, val_packed, test_packed, val_cfgs, in_dim, arch, listmle_weight=0.0, rank_target="triton_total_ms", kernel_mse_weight=1.0, batch_sampling="one_fixed", roofline_init=None, hidden_dim=64, num_layers=2, dropout=0.15, epochs=120, lr=3e-3, weight_decay=1e-3, seed=42):
    """
    Train one seed of AdditiveKernelNet with AdamW + cosine LR schedule.

    Selects the best checkpoint by validation `kendall_tau - 0.15 * log_rmse`.
    When `batch_sampling='one_fixed'`, each base program contributes only one
    randomly chosen batch scale per seed so batch-size copies don't cause overfitting.
    """
    set_seed(seed)
    rng = random.Random(seed)
    model = AdditiveKernelNet(in_dim, val_packed["edge_attr"].size(1), hidden_dim, num_layers, dropout, arch, roofline_init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    fixed_scale = None
    if batch_sampling == "one_fixed":
        by_base = defaultdict(set)
        for c in train_cfgs:
            by_base[c["program_id"].rsplit("__bs", 1)[0]].add(float(c["batch_scale"]))
        fixed_scale = {b: rng.choice(sorted(scs)) for b, scs in sorted(by_base.items())}

    best_score, best_state, best_epoch = -1e9, None, 0
    b = train_packed
    y_b, w_b = b["y_triton"].clamp(min=1e-6), b["fam_weights"]
    log_y_b = torch.log(y_b)

    for epoch in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        pred, pred_k = model(b, return_kernel_times=True)

        if batch_sampling == "one_fixed":
            active_cfgs, active_groups, active_kerns = [], [], set()
            for base, sc_map in b["base_to_scale_progs"].items():
                c_idxs = sc_map[fixed_scale[base]]
                active_cfgs.extend(c_idxs)
                if len(c_idxs) >= 2:
                    active_groups.append(torch.tensor(c_idxs, dtype=torch.long))
                for ci in c_idxs:
                    active_kerns.update(b["cfg_to_kerns"][ci])
            c_t = torch.tensor(active_cfgs, dtype=torch.long)
            w_sub = w_b[c_t]
            loss = (w_sub * (torch.log(pred[c_t]) - log_y_b[c_t]) ** 2).sum() / w_sub.sum().clamp(min=1e-6)
            k_act = torch.zeros(b["num_kernels"], dtype=torch.bool)
            if active_kerns:
                k_act[torch.tensor(sorted(active_kerns), dtype=torch.long)] = True
            km, prog_groups = b["y_kernel_mask"] & k_act, active_groups
        else:
            loss = (w_b * (torch.log(pred) - log_y_b) ** 2).sum() / w_b.sum().clamp(min=1e-6)
            km, prog_groups = b["y_kernel_mask"], b["multi_prog_groups"]

        # Add direct per-kernel CUPTI supervision + within-workload ListMLE ranking loss
        if kernel_mse_weight > 0.0 and km.any():
            kw = b["kern_fam_weights"][km]
            loss = loss + kernel_mse_weight * ((kw * (torch.log(pred_k[km]) - torch.log(b["y_kernel"][km].clamp(min=1e-6))) ** 2).sum() / kw.sum().clamp(min=1e-6))
        if listmle_weight > 0.0:
            y_rank = b["y_whole"].clamp(min=1e-6) if rank_target == "latency_ms" else y_b
            loss = loss + listmle_weight * compute_listmle_loss(pred, y_rank, prog_groups)

        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()

        if (epoch >= 10 and epoch % 2 == 0) or epoch == epochs:
            model.eval()
            with torch.no_grad():
                vm = evaluate_predictions(val_cfgs, model(val_packed).numpy())
            score = vm["kendall_tau"] - 0.15 * vm["log_rmse"]
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return {"validation": model(val_packed).numpy(), "test": model(test_packed).numpy()}, {"best_epoch": best_epoch, "best_val_score": best_score}, best_state


def run_kfold_cv(configs, kernels, in_dim, nn_specs, args):
    """
    Run family-grouped K-fold cross-validation across all families in the dataset.
    For each fold f, fold f is held out for test, fold (f+1)%K is validation, and
    the remaining K-2 folds are train. Saves fold checkpoints, fold_map.json,
    per-program Top-3 + Stock CSV, and out-of-fold summary JSON.
    """
    t0, k = time.time(), args.cv_folds
    if args.fold_map and args.fold_map.exists():
        fam_to_fold = json.loads(args.fold_map.read_text(encoding="utf-8"))["family_to_fold"]
    else:
        fams = sorted({c["family"] for c in configs}); random.Random(42).shuffle(fams)
        fam_to_fold = {fam: i % k for i, fam in enumerate(fams)}

    ckpt_dir = args.out / f"checkpoints_{k}fold"
    if args.save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "fold_map.json").write_text(json.dumps({"n_folds": k, "seed": 42, "family_to_fold": fam_to_fold}, indent=2) + "\n", encoding="utf-8")

    oof_preds = {m: np.zeros(len(configs), dtype=np.float64) for m, _, _ in nn_specs}
    for f in range(k):
        val_f = (f + 1) % k
        tr_idx = [i for i, c in enumerate(configs) if fam_to_fold[c["family"]] not in (f, val_f)]
        va_idx = [i for i, c in enumerate(configs) if fam_to_fold[c["family"]] == val_f]
        te_idx = [i for i, c in enumerate(configs) if fam_to_fold[c["family"]] == f]
        tr_cfgs, va_cfgs, te_cfgs = [configs[i] for i in tr_idx], [configs[i] for i in va_idx], [configs[i] for i in te_idx]

        x_mean, x_std, e_mean, e_std = compute_norm_stats(tr_cfgs, kernels)
        tr_p = prepare_split_tensors(tr_cfgs, kernels, x_mean, x_std, e_mean, e_std)
        va_p = prepare_split_tensors(va_cfgs, kernels, x_mean, x_std, e_mean, e_std)
        te_p = prepare_split_tensors(te_cfgs, kernels, x_mean, x_std, e_mean, e_std)
        _, rf_params = run_roofline_baseline(tr_cfgs, {"test": te_cfgs})

        for model_name, arch, rank_w in nn_specs:
            seed_te = []
            for s in args.seeds:
                preds, info, best_state = train_additive_nn(
                    tr_cfgs, tr_p, va_p, te_p, va_cfgs, in_dim, arch, listmle_weight=rank_w, rank_target=args.rank_target,
                    kernel_mse_weight=args.kernel_mse_weight, batch_sampling=args.batch_sampling,
                    roofline_init=rf_params if arch.startswith("roofline_") else None,
                    hidden_dim=args.hidden_dim, num_layers=args.layers, epochs=args.epochs, seed=s,
                )
                if args.save_checkpoints:
                    torch.save({"arch": arch, "in_dim": in_dim, "edge_dim": int(va_p["edge_attr"].size(1)), "hidden_dim": args.hidden_dim, "num_layers": args.layers, "x_mean": x_mean, "x_std": x_std, "e_mean": e_mean, "e_std": e_std, "state_dict": best_state, "best_epoch": info["best_epoch"]}, ckpt_dir / f"fold{f}_{model_name}_seed{s}.pt")
                seed_te.append(preds["test"])
            oof_preds[model_name][te_idx] = np.exp(np.mean(np.log(np.clip(seed_te, 1e-6, None)), axis=0))
        print(f"Completed fold {f + 1}/{k} ({len(te_cfgs)} test configs) in {time.time() - t0:.1f}s", flush=True)

    cv_summary = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for model_name, _, _ in nn_specs:
        m = evaluate_predictions(configs, oof_preds[model_name])
        top3_sum, per_prog = evaluate_topk_with_stock(configs, oof_preds[model_name], k=3)
        cv_summary[model_name] = {"overall": m, "top3_with_stock": top3_sum}
        print(f"\n=== {k}-FOLD CV: {model_name} (n={top3_sum['n_workloads']} workloads, {top3_sum['n_families']} families) ===")
        print(f"  MAPE={m['mape_pct']:.2f}% | Tau={m['kendall_tau']:.3f} | Top1 Whole={top3_sum['top1_whole_geomean']:.4f}x | Top1 Triton={top3_sum['top1_triton_geomean']:.4f}x")
        print(f"  Top3+Stock Whole={top3_sum['top3_whole_geomean']:.4f}x (mean {top3_sum['top3_whole_mean']:.4f}x, wins>2%: {top3_sum['top3_whole_wins_gt2']}) | Top3+Stock Triton={top3_sum['top3_triton_geomean']:.4f}x")
        print(f"  Oracle Whole={top3_sum['oracle_whole_geomean']:.4f}x | Oracle Triton={top3_sum['oracle_triton_geomean']:.4f}x")

        with (args.out / f"{args.tag}_{model_name}_top3_per_program.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_prog[0].keys())); w.writeheader(); w.writerows(per_prog)

    out_path = args.out / f"{args.tag}_{k}fold_summary.json"
    out_path.write_text(json.dumps(cv_summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


def print_table(title, rows):
    """Print a compact comparison table of regression and ranking metrics across models."""
    print(f"\n=== {title} ===")
    hdr = f"{'Model':<26} | {'logRMSE':>7} | {'MAPE%':>6} | {'Tau':>6} | {'FamTau':>6} | {'Top1%':>6} | {'Top5%':>6} | {'TriSpd':>6} | {'WhlSpd':>6} | {'Regr':>7}"
    print(hdr); print("-" * len(hdr))
    for name, m in rows:
        lrmse = "    n/a" if math.isnan(m["log_rmse"]) else f"{m['log_rmse']:7.3f}"
        mape = "   n/a" if math.isnan(m["mape_pct"]) else f"{m['mape_pct']:6.1f}"
        print(f"{name:<26} | {lrmse} | {mape} | {m['kendall_tau']:6.3f} | {m['fam_macro_tau']:6.3f} | {m['top1_regret_pct']:6.2f} | {m['top5_regret_pct']:6.2f} | {m['triton_speedup_geo']:5.3f}x | {m['whole_speedup_geo']:5.3f}x | {m['regressions_any']:>3d}/{m['n_multi_prog']:<3d}")


def main() -> None:
    """CLI entry point for fixed-split training or K-fold CV across model suites."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data/unified-pt29-bf16-graphs/dataset.json.gz")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results/cost-model")
    p.add_argument("--tag", type=str, default="unified_core")
    p.add_argument("--suite", choices=("core", "gine", "core_gine", "roofline_gine"), default="gine")
    p.add_argument("--only-model", type=str, default="")
    p.add_argument("--drop-overlaps", action="store_true")
    p.add_argument("--exclude-sources", type=str, nargs="+", default=[])
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--kernel-mse-weight", type=float, default=1.0)
    p.add_argument("--batch-sampling", choices=("one_fixed", "all"), default="one_fixed")
    p.add_argument("--rank-target", choices=("triton_total_ms", "latency_ms"), default="triton_total_ms")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--cv-folds", type=int, default=0)
    p.add_argument("--fold-map", type=Path, default=None)
    args = p.parse_args()

    t0 = time.time()
    ds = load_dataset(args.dataset)
    kernels, configs = ds["kernels"], ds["configs"]
    if args.drop_overlaps:
        configs = [c for c in configs if not c.get("is_overlap_variant", False)]
    if args.exclude_sources:
        excl = set(args.exclude_sources)
        configs = [c for c in configs if c.get("source_group") not in excl]
    in_dim = int(ds["node_feat_dim"])

    suite_specs = {
        "core": [("deepsets_logmse", "deepsets", 0.0), ("graphsage_logmse", "graphsage", 0.0), ("graphsage_listmle", "graphsage", 0.5)],
        "gine": [("gineconv_logmse", "gine", 0.0), ("gineconv_listmle", "gine", 0.5)],
        "core_gine": [("deepsets_logmse", "deepsets", 0.0), ("gineconv_logmse", "gine", 0.0), ("gineconv_listmle", "gine", 0.5)],
        "roofline_gine": [("roofline_gine_logmse", "roofline_gine", 0.0), ("roofline_gine_listmle", "roofline_gine", 0.5)],
    }
    nn_specs = suite_specs[args.suite]
    if args.only_model:
        nn_specs = [spec for spec in nn_specs if spec[0] == args.only_model]
        if not nn_specs:
            raise ValueError(f"--only-model {args.only_model!r} not in suite {args.suite!r}")

    if args.cv_folds > 1:
        run_kfold_cv(configs, kernels, in_dim, nn_specs, args)
        return

    by_split = {sp: [c for c in configs if c["split"] == sp] for sp in ("train", "validation", "test")}
    eval_map = {"validation": by_split["validation"], "test": by_split["test"]}
    x_mean, x_std, e_mean, e_std = compute_norm_stats(by_split["train"], kernels)
    train_packed = prepare_split_tensors(by_split["train"], kernels, x_mean, x_std, e_mean, e_std)
    val_packed = prepare_split_tensors(by_split["validation"], kernels, x_mean, x_std, e_mean, e_std)
    test_packed = prepare_split_tensors(by_split["test"], kernels, x_mean, x_std, e_mean, e_std)

    all_preds, val_rows, test_rows, summary_out = {}, [], [], {}
    ckpt_dir = args.out / "checkpoints"
    if args.save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for ref_name, fn in [("oracle_best", lambda cfgs: np.array([c["triton_total_ms"] for c in cfgs])), ("stock_torch_compile", lambda cfgs: np.array([0.0 if c.get("policy") == "baseline" else 1.0 for c in cfgs]))]:
        vm, tm = evaluate_predictions(eval_map["validation"], fn(eval_map["validation"]), rank_only=True), evaluate_predictions(eval_map["test"], fn(eval_map["test"]), rank_only=True)
        val_rows.append((ref_name, vm)); test_rows.append((ref_name, tm)); summary_out[ref_name] = {"validation": vm, "test": tm}

    rf_preds, rf_params = run_roofline_baseline(by_split["train"], eval_map)
    val_rows.append(("roofline_3param", evaluate_predictions(eval_map["validation"], rf_preds["validation"])))
    test_rows.append(("roofline_3param", evaluate_predictions(eval_map["test"], rf_preds["test"])))
    summary_out["roofline_3param"] = {"validation": val_rows[-1][1], "test": test_rows[-1][1]}
    all_preds["roofline_3param"] = {k: v.tolist() for k, v in rf_preds.items()}

    for model_name, arch, rank_w in nn_specs:
        seed_val, seed_test, seed_metrics = [], [], {"validation": [], "test": []}
        for s in args.seeds:
            preds, info, best_state = train_additive_nn(
                by_split["train"], train_packed, val_packed, test_packed, by_split["validation"], in_dim, arch,
                listmle_weight=rank_w, rank_target=args.rank_target, kernel_mse_weight=args.kernel_mse_weight,
                batch_sampling=args.batch_sampling, roofline_init=rf_params if arch.startswith("roofline_") else None,
                hidden_dim=args.hidden_dim, num_layers=args.layers, epochs=args.epochs, seed=s,
            )
            if args.save_checkpoints:
                torch.save({"arch": arch, "in_dim": in_dim, "edge_dim": int(val_packed["edge_attr"].size(1)), "hidden_dim": args.hidden_dim, "num_layers": args.layers, "x_mean": x_mean, "x_std": x_std, "e_mean": e_mean, "e_std": e_std, "state_dict": best_state, "best_epoch": info["best_epoch"]}, ckpt_dir / f"{model_name}_seed{s}.pt")
            seed_val.append(preds["validation"]); seed_test.append(preds["test"])
            seed_metrics["validation"].append(evaluate_predictions(eval_map["validation"], preds["validation"]))
            seed_metrics["test"].append(evaluate_predictions(eval_map["test"], preds["test"]))

        ens_val, ens_test = np.exp(np.mean(np.log(np.clip(seed_val, 1e-6, None)), axis=0)), np.exp(np.mean(np.log(np.clip(seed_test, 1e-6, None)), axis=0))
        vm_ens, tm_ens = evaluate_predictions(eval_map["validation"], ens_val), evaluate_predictions(eval_map["test"], ens_test)
        val_rows.append((f"{model_name}(ens)", vm_ens)); test_rows.append((f"{model_name}(ens)", tm_ens))
        summary_out[model_name] = {"ensemble": {"validation": vm_ens, "test": tm_ens}, "per_seed": seed_metrics}
        all_preds[model_name] = {"validation_ens": ens_val.tolist(), "test_ens": ens_test.tolist(), "validation_seeds": [p.tolist() for p in seed_val], "test_seeds": [p.tolist() for p in seed_test]}

    print_table("VALIDATION", val_rows); print_table("TEST", test_rows)
    summary_out["test_by_batch_scale"] = {
        "roofline_3param": evaluate_by_batch_scale(eval_map["test"], rf_preds["test"]),
        **{f"{m}(ens)": evaluate_by_batch_scale(eval_map["test"], np.asarray(all_preds[m]["test_ens"])) for m, _, _ in nn_specs},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    (args.out / f"{args.tag}_predictions.json").write_text(json.dumps(all_preds), encoding="utf-8")
    print(f"\nSaved {args.out / f'{args.tag}_summary.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
