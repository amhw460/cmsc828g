#!/usr/bin/env python3
"""Cost-model training, evaluation, and selective fallback routing on pre-fusion kernel graphs.

Compares:
  Baselines:
    1. inductor_bytes        - Zero-shot heuristic ranking by lowest external read+write bytes.
    2. roofline_3param       - 3-parameter physical model (bytes, numel, launches) fit with log-MSE.
    3. gbdt_tabular          - HistGradientBoostingRegressor on pre-fusion config summary features.
    4. deepsets_logmse       - Additive per-kernel MLP + [sum, max] readout (no edges; ablation).
  GNN Progression:
    5. graphsage_logmse      - 2-layer residual GraphSAGE + log-MSE.
    6. graphsage_listmle     - GraphSAGE + log-MSE + ListMLE within-program ranking loss.
    7. gineconv_listmle      - Edge-aware GINEConv (4D edge features + sum agg) + log-MSE + ListMLE.
    8. roofline_gine_listmle - Physics-guided Roofline prior * exp(GINEConv residual) + log-MSE + ListMLE.
    9. roofline_graphsage_listmle - Physics-guided Roofline prior * exp(GraphSAGE residual) + log-MSE + ListMLE.

All models train strictly on `train`, select checkpoints and router thresholds strictly on `validation`,
and report final metrics on both `validation` and `test` (per-workload and per-family macro).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Strictly pre-fusion tabular features (zero post-codegen Triton source hashes).
TABULAR_KEYS = [
    "num_triton_launches",
    "num_unique_kernel_sigs",
    "log_read_bytes",
    "log_write_bytes",
    "log_total_bytes",
    "log_internal_bytes",
    "log_numel",
    "num_reductions",
    "num_internal_edges",
    "max_group_size",
    "mean_group_size",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def compute_family_weights(configs: list[dict]) -> np.ndarray:
    """Inverse-family-size weights so large multi-batch families don't dominate training."""
    fam_counts = defaultdict(int)
    for c in configs:
        fam_counts[c["family"]] += 1
    w = np.array([1.0 / fam_counts[c["family"]] for c in configs], dtype=np.float64)
    return w * (len(w) / w.sum())


def compute_norm_stats(
    configs: list[dict], kernels: dict[str, dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit node and edge feature mean/std strictly on unique kernel graphs in `train`."""
    train_kids = set()
    for c in configs:
        if c["split"] == "train":
            train_kids.update(c["kernel_ids"])
    xs = []
    es = []
    for kid in sorted(train_kids):
        g = kernels[kid]["graph"]
        xs.append(np.asarray(g["x"], dtype=np.float32))
        ea = g.get("edge_attr") or []
        if ea:
            es.append(np.asarray(ea, dtype=np.float32))
    all_x = np.concatenate(xs, axis=0)
    x_mean = all_x.mean(axis=0).astype(np.float32)
    x_std = np.where(all_x.std(axis=0) < 1e-6, 1.0, all_x.std(axis=0)).astype(np.float32)

    if es:
        all_e = np.concatenate(es, axis=0)
        e_mean = all_e.mean(axis=0).astype(np.float32)
        e_std = np.where(all_e.std(axis=0) < 1e-6, 1.0, all_e.std(axis=0)).astype(np.float32)
    else:
        e_mean = np.zeros(4, dtype=np.float32)
        e_std = np.ones(4, dtype=np.float32)
    return x_mean, x_std, e_mean, e_std


def prepare_split_tensors(
    configs: list[dict],
    kernels: dict[str, dict],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    e_mean: np.ndarray,
    e_std: np.ndarray,
) -> dict:
    """Deduplicate all kernels in `configs` and pack into contiguous sparse tensors."""
    unique_kids: list[str] = []
    kid_to_idx: dict[str, int] = {}
    cfg_idx_list: list[int] = []
    kern_idx_list: list[int] = []
    fam_w_arr = compute_family_weights(configs).astype(np.float32)
    k_obs_ms: list[list[float]] = []
    k_obs_w: list[list[float]] = []

    for c_idx, cfg in enumerate(configs):
        k_ms_list = cfg.get("kernel_cupti_ms")
        cw = float(fam_w_arr[c_idx])
        for j, kid in enumerate(cfg["kernel_ids"]):
            if kid not in kid_to_idx:
                kid_to_idx[kid] = len(unique_kids)
                unique_kids.append(kid)
                k_obs_ms.append([])
                k_obs_w.append([])
            k_i = kid_to_idx[kid]
            cfg_idx_list.append(c_idx)
            kern_idx_list.append(k_i)
            if k_ms_list and j < len(k_ms_list) and k_ms_list[j] is not None and k_ms_list[j] > 0.0:
                k_obs_ms[k_i].append(float(k_ms_list[j]))
                k_obs_w[k_i].append(cw)

    x_chunks, src_chunks, dst_chunks, ea_chunks, n2k_chunks, k_phys = [], [], [], [], [], []
    node_offset = 0
    for k_idx, kid in enumerate(unique_kids):
        kobj = kernels[kid]
        g = kobj["graph"]
        ksum = kobj["summary"]
        x = (np.asarray(g["x"], dtype=np.float32) - x_mean) / x_std
        n_nodes = x.shape[0]
        x_chunks.append(x)
        n2k_chunks.append(np.full(n_nodes, k_idx, dtype=np.int64))
        # Per-kernel physical features for optional Roofline prior: [ext_bytes_GB, numel_10M, 1.0_launch]
        ext_bytes = float(ksum.get("read_bytes", 0) + ksum.get("write_bytes", 0))
        numel = float(ksum.get("numel", 0))
        k_phys.append([ext_bytes / 1e9, numel / 1e7, 1.0])

        ei = g.get("edge_index")
        if ei and len(ei[0]) > 0:
            src_chunks.append(np.asarray(ei[0], dtype=np.int64) + node_offset)
            dst_chunks.append(np.asarray(ei[1], dtype=np.int64) + node_offset)
            ea = (np.asarray(g["edge_attr"], dtype=np.float32) - e_mean) / e_std
            ea_chunks.append(ea)
        node_offset += n_nodes

    y_kernel = np.zeros(len(unique_kids), dtype=np.float32)
    y_kernel_mask = np.zeros(len(unique_kids), dtype=bool)
    kern_fam_weights = np.ones(len(unique_kids), dtype=np.float32)
    for k_idx in range(len(unique_kids)):
        if k_obs_ms[k_idx]:
            y_kernel[k_idx] = float(np.median(k_obs_ms[k_idx]))
            y_kernel_mask[k_idx] = True
            kern_fam_weights[k_idx] = float(np.mean(k_obs_w[k_idx]))

    if src_chunks:
        src_t = torch.from_numpy(np.concatenate(src_chunks, axis=0))
        dst_t = torch.from_numpy(np.concatenate(dst_chunks, axis=0))
        ea_t = torch.from_numpy(np.concatenate(ea_chunks, axis=0))
    else:
        src_t = torch.zeros(0, dtype=torch.long)
        dst_t = torch.zeros(0, dtype=torch.long)
        ea_t = torch.zeros((0, len(e_mean)), dtype=torch.float32)

    prog_to_cfg_idxs: dict[str, list[int]] = defaultdict(list)
    base_to_scale_progs: dict[str, dict[float, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, c in enumerate(configs):
        pid = c["program_id"]
        prog_to_cfg_idxs[pid].append(idx)
        base = pid.rsplit("__bs", 1)[0]
        base_to_scale_progs[base][float(c["batch_scale"])].append(idx)
    multi_prog_groups = [
        torch.tensor(idxs, dtype=torch.long)
        for _, idxs in sorted(prog_to_cfg_idxs.items())
        if len(idxs) >= 2
    ]
    cfg_to_kerns: list[list[int]] = [[] for _ in range(len(configs))]
    for ci, ki in zip(cfg_idx_list, kern_idx_list):
        cfg_to_kerns[ci].append(ki)

    return {
        "x": torch.from_numpy(np.concatenate(x_chunks, axis=0)),
        "src": src_t,
        "dst": dst_t,
        "edge_attr": ea_t,
        "node_to_kernel": torch.from_numpy(np.concatenate(n2k_chunks, axis=0)),
        "k_phys": torch.tensor(k_phys, dtype=torch.float32),
        "num_kernels": len(unique_kids),
        "y_kernel": torch.from_numpy(y_kernel),
        "y_kernel_mask": torch.from_numpy(y_kernel_mask),
        "kern_fam_weights": torch.from_numpy(kern_fam_weights),
        "cfg_idx": torch.tensor(cfg_idx_list, dtype=torch.long),
        "kern_idx": torch.tensor(kern_idx_list, dtype=torch.long),
        "cfg_to_kerns": cfg_to_kerns,
        "num_configs": len(configs),
        "y_triton": torch.tensor([c["triton_total_ms"] for c in configs], dtype=torch.float32),
        "y_whole": torch.tensor([c["latency_ms"] for c in configs], dtype=torch.float32),
        "fam_weights": torch.from_numpy(fam_w_arr),
        "multi_prog_groups": multi_prog_groups,
        "base_to_scale_progs": {b: dict(sc_map) for b, sc_map in sorted(base_to_scale_progs.items())},
    }


def make_program_batches(
    configs: list[dict],
    kernels: dict[str, dict],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    e_mean: np.ndarray,
    e_std: np.ndarray,
    batch_programs: int,
    rng: random.Random,
) -> list[dict]:
    """Partition configs into program-grouped mini-batches so ListMLE stays exact per program."""
    by_prog: dict[str, list[dict]] = defaultdict(list)
    for c in configs:
        by_prog[c["program_id"]].append(c)
    pids = list(by_prog.keys())
    rng.shuffle(pids)
    batches = []
    for i in range(0, len(pids), batch_programs):
        chunk_cfgs = [c for pid in pids[i : i + batch_programs] for c in by_prog[pid]]
        batches.append(prepare_split_tensors(chunk_cfgs, kernels, x_mean, x_std, e_mean, e_std))
    return batches


# ---------------------------------------------------------------------------
# Pure-PyTorch Additive Per-Kernel Models (DeepSets, GraphSAGE, GINEConv, Roofline-*)
# ---------------------------------------------------------------------------

def scatter_sum_and_max(h: torch.Tensor, index: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Pool variable-size node embeddings per kernel into fixed [sum, max] vectors."""
    dim = h.size(1)
    sum_pool = torch.zeros(num_groups, dim, dtype=h.dtype, device=h.device)
    sum_pool.index_add_(0, index, h)

    max_pool = torch.full((num_groups, dim), -1e9, dtype=h.dtype, device=h.device)
    max_pool.scatter_reduce_(0, index.unsqueeze(1).expand_as(h), h, reduce="amax", include_self=True)
    max_pool = torch.where(max_pool < -1e8, torch.zeros_like(max_pool), max_pool)
    return torch.cat([sum_pool, max_pool], dim=1)


class GraphSAGELayer(nn.Module):
    """Residual GraphSAGE layer: mean neighbor aggregation + self projection + LayerNorm."""

    def __init__(self, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        num_nodes, dim = h.shape
        neigh_sum = torch.zeros(num_nodes, dim, dtype=h.dtype, device=h.device)
        deg = torch.zeros(num_nodes, 1, dtype=h.dtype, device=h.device)
        if src.numel() > 0:
            neigh_sum.index_add_(0, dst, h[src])
            deg.index_add_(0, dst, torch.ones(dst.numel(), 1, dtype=h.dtype, device=h.device))
        neigh_mean = neigh_sum / deg.clamp(min=1.0)
        out = self.dropout(F.relu(self.lin_self(h) + self.lin_neigh(neigh_mean)))
        return self.norm(h + out)


class GINEConvLayer(nn.Module):
    """Edge-aware Graph Isomorphism Network layer (injects 4D edge features + sum aggregation)."""

    def __init__(self, hidden_dim: int, edge_dim: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        num_nodes, dim = h.shape
        agg = torch.zeros(num_nodes, dim, dtype=h.dtype, device=h.device)
        if src.numel() > 0:
            msg = F.relu(h[src] + self.edge_proj(edge_attr))
            agg.index_add_(0, dst, msg)
        out = self.mlp((1.0 + self.eps) * h + agg)
        return self.norm(h + out)


class AdditiveKernelNet(nn.Module):
    """Encodes each fused Triton kernel graph -> positive latency t_hat(k), then sums per config."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        arch: str = "graphsage",
        roofline_init: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.use_roofline = arch.startswith("roofline_")
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        if arch == "deepsets":
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.LayerNorm(hidden_dim),
                    )
                    for _ in range(num_layers)
                ]
            )
        elif arch in ("graphsage", "roofline_graphsage"):
            self.layers = nn.ModuleList(
                [GraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(num_layers)]
            )
        elif arch in ("gine", "roofline_gine"):
            self.layers = nn.ModuleList(
                [GINEConvLayer(hidden_dim, edge_dim=edge_dim, dropout=dropout) for _ in range(num_layers)]
            )
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        if self.use_roofline:
            init_vals = np.array([0.8, 0.01, 0.008], dtype=np.float32) if roofline_init is None else roofline_init
            inv_sp = np.log(np.expm1(np.clip(init_vals, 1e-5, None)))
            self.roofline_raw = nn.Parameter(torch.tensor(inv_sp, dtype=torch.float32))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        else:
            nn.init.normal_(self.head[-1].weight, std=0.02)
            nn.init.constant_(self.head[-1].bias, 0.0)

    def forward(
        self, batch: dict[str, torch.Tensor], return_kernel_times: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(batch["x"])
        if self.arch == "deepsets":
            for layer in self.layers:
                h = h + layer(h)
        else:
            for layer in self.layers:
                h = layer(h, batch["src"], batch["dst"], batch["edge_attr"])

        k_emb = scatter_sum_and_max(h, batch["node_to_kernel"], batch["num_kernels"])
        raw = self.head(k_emb).squeeze(-1)

        if self.use_roofline:
            rf_params = F.softplus(self.roofline_raw)
            k_prior = (batch["k_phys"] @ rf_params).clamp(min=1e-5)
            k_time = k_prior * torch.exp(torch.tanh(raw) * 2.0)
        else:
            k_time = 0.01 * torch.exp(raw.clamp(-8.0, 9.0))

        cfg_time = torch.zeros(batch["num_configs"], dtype=k_time.dtype, device=k_time.device)
        cfg_time.index_add_(0, batch["cfg_idx"], k_time[batch["kern_idx"]])
        cfg_time = cfg_time.clamp(min=1e-6)
        if return_kernel_times:
            return cfg_time, k_time.clamp(min=1e-6)
        return cfg_time


# ---------------------------------------------------------------------------
# Losses: Family-Weighted log-MSE + ListMLE Within-Program Ranking Loss
# ---------------------------------------------------------------------------

def compute_listmle_loss(
    pred_ms: torch.Tensor,
    true_ms: torch.Tensor,
    prog_groups: list[torch.Tensor],
    temperature: float = 1.0,
) -> torch.Tensor:
    """ListMLE ranking loss over each multi-config program (TpuGraphs style)."""
    if not prog_groups:
        return torch.tensor(0.0, dtype=pred_ms.dtype, device=pred_ms.device)

    scores = -torch.log(pred_ms.clamp(min=1e-6)) / temperature
    losses = []
    for idxs in prog_groups:
        t_sub = true_ms[idxs]
        s_sub = scores[idxs]
        order = torch.argsort(t_sub, descending=False)
        s_sorted = s_sub[order]
        s_rev = torch.flip(s_sorted, dims=[0])
        lse_rev = torch.logcumsumexp(s_rev, dim=0)
        lse = torch.flip(lse_rev, dims=[0])
        losses.append((lse - s_sorted).mean())
    return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# Evaluation Metrics & Selective Fallback Router
# ---------------------------------------------------------------------------

def evaluate_predictions(configs: list[dict], preds: np.ndarray, rank_only: bool = False) -> dict:
    """Compute accuracy, within-program ranking, Top-1 regret, and speedup vs stock torch.compile."""
    y_true = np.array([c["triton_total_ms"] for c in configs], dtype=np.float64)
    y_pred = np.asarray(preds, dtype=np.float64)

    if rank_only:
        log_rmse, mape = float("nan"), float("nan")
    else:
        log_err = np.log(np.clip(y_pred, 1e-6, None)) - np.log(np.clip(y_true, 1e-6, None))
        log_rmse = float(np.sqrt(np.mean(log_err ** 2)))
        mape = float(np.mean(np.abs(y_pred - y_true) / np.clip(y_true, 1e-6, None)) * 100.0)

    by_prog = defaultdict(list)
    for idx, c in enumerate(configs):
        by_prog[c["program_id"]].append((idx, c))

    taus, rhos, regrets, top5_regrets, tr_speedups, whole_speedups = [], [], [], [], [], []
    fam_taus = defaultdict(list)
    fam_regrets = defaultdict(list)
    fam_tr_sp = defaultdict(list)
    regressions_any = 0
    regressions_gt2 = 0
    n_multi = 0

    for pid, items in sorted(by_prog.items()):
        if len(items) < 2:
            continue
        n_multi += 1
        idxs = [i for i, _ in items]
        cfgs = [c for _, c in items]
        fam = cfgs[0]["family"]
        t_true = y_true[idxs]
        t_pred = y_pred[idxs]

        if np.std(t_pred) < 1e-12 or np.std(t_true) < 1e-12:
            tau, rho = 0.0, 0.0
        else:
            tau = float(kendalltau(t_true, t_pred).statistic)
            rho = float(spearmanr(t_true, t_pred).statistic)
            if math.isnan(tau):
                tau = 0.0
            if math.isnan(rho):
                rho = 0.0
        taus.append(tau)
        rhos.append(rho)
        fam_taus[fam].append(tau)

        order_pred = np.argsort(t_pred)
        pick_local = int(order_pred[0])
        pick_cfg = cfgs[pick_local]
        best_tr_ms = float(np.min(t_true))
        regret = (pick_cfg["triton_total_ms"] / best_tr_ms - 1.0) * 100.0
        top5_best = float(np.min(t_true[order_pred[: min(5, len(order_pred))]]))
        top5_regret = (top5_best / best_tr_ms - 1.0) * 100.0
        regrets.append(regret)
        top5_regrets.append(top5_regret)
        fam_regrets[fam].append(regret)

        base_cfg = next((c for c in cfgs if c.get("policy") == "baseline"), None)
        if base_cfg and pick_cfg["triton_total_ms"] > 0:
            tr_sp = base_cfg["triton_total_ms"] / pick_cfg["triton_total_ms"]
            whole_sp = base_cfg["latency_ms"] / pick_cfg["latency_ms"]
            tr_speedups.append(tr_sp)
            whole_speedups.append(whole_sp)
            fam_tr_sp[fam].append(tr_sp)
            if pick_cfg["triton_total_ms"] > base_cfg["triton_total_ms"]:
                regressions_any += 1
            if tr_sp < 1.0 / 1.02:
                regressions_gt2 += 1

    geomean = lambda vals: float(np.exp(np.mean(np.log(np.clip(vals, 1e-6, None))))) if vals else 1.0
    fam_macro_tau = float(np.mean([np.mean(v) for v in fam_taus.values()])) if fam_taus else 0.0
    fam_macro_regret = float(np.mean([np.mean(v) for v in fam_regrets.values()])) if fam_regrets else 0.0
    fam_macro_tr_sp = geomean([geomean(v) for v in fam_tr_sp.values()]) if fam_tr_sp else 1.0

    return {
        "n_configs": len(configs),
        "n_multi_prog": n_multi,
        "n_multi_fam": len(fam_taus),
        "log_rmse": log_rmse,
        "mape_pct": mape,
        "kendall_tau": float(np.mean(taus)) if taus else 0.0,
        "spearman_rho": float(np.mean(rhos)) if rhos else 0.0,
        "top1_regret_pct": float(np.mean(regrets)) if regrets else 0.0,
        "top5_regret_pct": float(np.mean(top5_regrets)) if top5_regrets else 0.0,
        "triton_speedup_geo": geomean(tr_speedups),
        "whole_speedup_geo": geomean(whole_speedups),
        "regressions_any": regressions_any,
        "regressions_gt2": regressions_gt2,
        "fam_macro_tau": fam_macro_tau,
        "fam_macro_regret_pct": fam_macro_regret,
        "fam_macro_triton_sp": fam_macro_tr_sp,
    }


def evaluate_by_batch_scale(
    configs: list[dict], preds: np.ndarray, rank_only: bool = False
) -> dict[str, dict]:
    """Evaluate predictions separately on ALL 0.5x, ALL 1.0x, ALL 2.0x, ALL 4.0x workloads."""
    scales = sorted({float(c["batch_scale"]) for c in configs})
    out: dict[str, dict] = {}
    for sc in scales:
        idxs = [i for i, c in enumerate(configs) if float(c["batch_scale"]) == sc]
        sub_cfgs = [configs[i] for i in idxs]
        sub_preds = np.asarray(preds, dtype=np.float64)[idxs]
        out[f"{sc:g}x"] = evaluate_predictions(sub_cfgs, sub_preds, rank_only=rank_only)
    return out


def evaluate_selective_router(
    configs: list[dict],
    seed_preds: list[np.ndarray],
    margin: float = 0.02,
    min_agree: float = 1.0,
) -> dict:
    """Selective fallback router to stock torch.compile.

    For each multi-config program, adopt the ensemble's argmin candidate `c*` only if:
      1. Predicted ensemble speedup over `baseline` >= `1 + margin`, AND
      2. At least `min_agree` fraction of ensemble seeds agree `c*` is faster than `baseline`.
    Otherwise fall back to stock `torch.compile` (`baseline`).
    """
    seed_mat = np.asarray(seed_preds, dtype=np.float64)  # [S, N]
    ens_pred = np.exp(np.mean(np.log(np.clip(seed_mat, 1e-6, None)), axis=0))

    by_prog = defaultdict(list)
    for idx, c in enumerate(configs):
        by_prog[c["program_id"]].append((idx, c))

    tr_speedups, whole_speedups, regrets = [], [], []
    routed_to_model = 0
    routed_to_stock = 0
    regressions_any = 0
    regressions_gt2 = 0
    n_multi = 0

    for pid, items in sorted(by_prog.items()):
        if len(items) < 2:
            continue
        n_multi += 1
        idxs = [i for i, _ in items]
        cfgs = [c for _, c in items]
        base_local = next((j for j, c in enumerate(cfgs) if c.get("policy") == "baseline"), None)
        if base_local is None:
            continue
        base_global = idxs[base_local]
        base_cfg = cfgs[base_local]

        local_ens = ens_pred[idxs]
        pick_local = int(np.argmin(local_ens))
        pick_global = idxs[pick_local]

        pred_ratio = ens_pred[base_global] / max(ens_pred[pick_global], 1e-9)
        seed_agree = float(np.mean(seed_mat[:, pick_global] < seed_mat[:, base_global]))

        if pick_local != base_local and pred_ratio >= (1.0 + margin) and seed_agree >= min_agree:
            chosen = cfgs[pick_local]
            routed_to_model += 1
        else:
            chosen = base_cfg
            routed_to_stock += 1

        best_tr = min(c["triton_total_ms"] for c in cfgs)
        regrets.append((chosen["triton_total_ms"] / best_tr - 1.0) * 100.0)
        tr_sp = base_cfg["triton_total_ms"] / chosen["triton_total_ms"]
        whole_sp = base_cfg["latency_ms"] / chosen["latency_ms"]
        tr_speedups.append(tr_sp)
        whole_speedups.append(whole_sp)
        if chosen["triton_total_ms"] > base_cfg["triton_total_ms"]:
            regressions_any += 1
        if tr_sp < 1.0 / 1.02:
            regressions_gt2 += 1

    geomean = lambda vals: float(np.exp(np.mean(np.log(np.clip(vals, 1e-6, None))))) if vals else 1.0
    return {
        "margin": margin,
        "min_agree": min_agree,
        "n_multi_prog": n_multi,
        "routed_to_model": routed_to_model,
        "routed_to_stock": routed_to_stock,
        "top1_regret_pct": float(np.mean(regrets)) if regrets else 0.0,
        "triton_speedup_geo": geomean(tr_speedups),
        "whole_speedup_geo": geomean(whole_speedups),
        "regressions_any": regressions_any,
        "regressions_gt2": regressions_gt2,
    }


def tune_and_eval_router(
    val_cfgs: list[dict],
    test_cfgs: list[dict],
    val_seeds: list[np.ndarray],
    test_seeds: list[np.ndarray],
) -> dict:
    """Tune (margin, min_agree) strictly on validation; evaluate sweep and selected point on test."""
    margins = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
    agrees = [0.5, 0.67, 1.0]
    val_grid = []
    test_grid = []
    for m in margins:
        for a in agrees:
            val_grid.append(evaluate_selective_router(val_cfgs, val_seeds, margin=m, min_agree=a))
            test_grid.append(evaluate_selective_router(test_cfgs, test_seeds, margin=m, min_agree=a))

    # Select safest high-speedup operating point strictly on validation:
    # minimize regressions_any, then maximize triton_speedup_geo.
    best_idx = min(
        range(len(val_grid)),
        key=lambda i: (val_grid[i]["regressions_any"], -val_grid[i]["triton_speedup_geo"]),
    )
    return {
        "selected_on_val": val_grid[best_idx],
        "test_at_selected": test_grid[best_idx],
        "val_sweep": val_grid,
        "test_sweep": test_grid,
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def run_inductor_bytes_baseline(configs: list[dict]) -> np.ndarray:
    return np.array([float(c["tabular"]["total_bytes_raw"]) for c in configs], dtype=np.float64)


def run_roofline_baseline(
    train_cfgs: list[dict], eval_cfgs_map: dict[str, list[dict]]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fit 3-parameter physical model: a*bytes_GB + b*numel_10M + c*launches."""
    def feats(cfgs: list[dict]) -> torch.Tensor:
        arr = np.array(
            [
                [
                    c["tabular"]["total_bytes_raw"] / 1e9,
                    c["tabular"]["total_numel_raw"] / 1e7,
                    c["tabular"]["num_triton_launches"],
                ]
                for c in cfgs
            ],
            dtype=np.float32,
        )
        return torch.from_numpy(arr)

    X_tr = feats(train_cfgs)
    y_tr = torch.tensor([c["triton_total_ms"] for c in train_cfgs], dtype=torch.float32)
    w_tr = torch.from_numpy(compute_family_weights(train_cfgs).astype(np.float32))

    raw_params = nn.Parameter(torch.tensor([-0.5, -4.0, -4.5], dtype=torch.float32))
    opt = torch.optim.Adam([raw_params], lr=0.05)
    for _ in range(1000):
        opt.zero_grad()
        p = F.softplus(raw_params)
        pred = (X_tr @ p).clamp(min=1e-6)
        loss = (w_tr * (torch.log(pred) - torch.log(y_tr.clamp(min=1e-6))) ** 2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        p = F.softplus(raw_params)
        out = {name: (feats(cfgs) @ p).clamp(min=1e-6).numpy() for name, cfgs in eval_cfgs_map.items()}
        learned_p = p.numpy().copy()
    return out, learned_p


def run_gbdt_baseline(
    train_cfgs: list[dict], eval_cfgs_map: dict[str, list[dict]], seed: int = 42
) -> dict[str, np.ndarray]:
    def to_mat(cfgs: list[dict]) -> np.ndarray:
        return np.array([[float(c["tabular"][k]) for k in TABULAR_KEYS] for c in cfgs], dtype=np.float64)

    X_tr = to_mat(train_cfgs)
    y_tr = np.log(np.clip([c["triton_total_ms"] for c in train_cfgs], 1e-6, None))
    w_tr = compute_family_weights(train_cfgs)

    model = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=10,
        l2_regularization=1.0,
        random_state=seed,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr)
    return {name: np.exp(model.predict(to_mat(cfgs))) for name, cfgs in eval_cfgs_map.items()}


# ---------------------------------------------------------------------------
# Neural Training Loop (Supports Full-Split Packing & Program Mini-Batching)
# ---------------------------------------------------------------------------

def train_additive_nn(
    train_cfgs: list[dict],
    kernels: dict[str, dict],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    e_mean: np.ndarray,
    e_std: np.ndarray,
    train_packed: dict | None,
    val_packed: dict,
    test_packed: dict,
    val_cfgs: list[dict],
    test_cfgs: list[dict],
    in_dim: int,
    arch: str,
    listmle_weight: float = 0.0,
    rank_target: str = "triton_total_ms",
    kernel_mse_weight: float = 1.0,
    batch_sampling: str = "one_per_epoch",
    roofline_init: np.ndarray | None = None,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.15,
    epochs: int = 120,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    batch_programs: int = 0,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Train one seed. When batch_sampling=='one_per_epoch', randomly samples 1 of 4 batch sizes per base model each epoch."""
    set_seed(seed)
    rng = random.Random(seed)
    model = AdditiveKernelNet(
        in_dim=in_dim,
        edge_dim=val_packed["edge_attr"].size(1),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        arch=arch,
        roofline_init=roofline_init,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1e9
    best_state = None
    best_epoch = 0

    # Pre-select a fixed 1-of-4 batch size per base model when batch_sampling == 'one_fixed'
    fixed_scale_by_base: dict[str, float] | None = None
    if batch_sampling == "one_fixed":
        by_base_scales: dict[str, list[float]] = defaultdict(list)
        for c in train_cfgs:
            base = c["program_id"].rsplit("__bs", 1)[0]
            sc = float(c["batch_scale"])
            if sc not in by_base_scales[base]:
                by_base_scales[base].append(sc)
        fixed_scale_by_base = {
            b: rng.choice(sorted(scs)) for b, scs in sorted(by_base_scales.items())
        }

    for epoch in range(1, epochs + 1):
        model.train()
        if batch_programs > 0:
            if batch_sampling == "one_per_epoch":
                by_base_sc: dict[str, dict[float, list[dict]]] = defaultdict(lambda: defaultdict(list))
                for c in train_cfgs:
                    by_base_sc[c["program_id"].rsplit("__bs", 1)[0]][float(c["batch_scale"])].append(c)
                epoch_cfgs = [
                    c for sc_map in by_base_sc.values() for c in sc_map[rng.choice(list(sc_map.keys()))]
                ]
            elif batch_sampling == "one_fixed":
                assert fixed_scale_by_base is not None
                epoch_cfgs = [
                    c for c in train_cfgs
                    if float(c["batch_scale"]) == fixed_scale_by_base[c["program_id"].rsplit("__bs", 1)[0]]
                ]
            else:
                epoch_cfgs = train_cfgs
            batches = make_program_batches(
                epoch_cfgs, kernels, x_mean, x_std, e_mean, e_std, batch_programs, rng
            )
        else:
            assert train_packed is not None
            batches = [train_packed]

        for batch in batches:
            opt.zero_grad()
            y_b = batch["y_triton"].clamp(min=1e-6)
            log_y_b = torch.log(y_b)
            w_b = batch["fam_weights"]
            pred, pred_k = model(batch, return_kernel_times=True)

            if batch_programs == 0 and batch_sampling in ("one_per_epoch", "one_fixed"):
                active_cfgs: list[int] = []
                active_groups: list[torch.Tensor] = []
                active_kerns: set[int] = set()
                for base, sc_map in batch["base_to_scale_progs"].items():
                    if batch_sampling == "one_fixed":
                        assert fixed_scale_by_base is not None
                        chosen_sc = fixed_scale_by_base[base]
                    else:
                        chosen_sc = rng.choice(list(sc_map.keys()))
                    c_idxs = sc_map[chosen_sc]
                    active_cfgs.extend(c_idxs)
                    if len(c_idxs) >= 2:
                        active_groups.append(torch.tensor(c_idxs, dtype=torch.long))
                    for ci in c_idxs:
                        active_kerns.update(batch["cfg_to_kerns"][ci])
                c_idx_t = torch.tensor(active_cfgs, dtype=torch.long)
                w_sub = w_b[c_idx_t]
                loss_mse = (w_sub * (torch.log(pred[c_idx_t]) - log_y_b[c_idx_t]) ** 2).sum() / w_sub.sum().clamp(min=1e-6)
                km = batch["y_kernel_mask"].clone()
                k_active = torch.zeros(batch["num_kernels"], dtype=torch.bool)
                if active_kerns:
                    k_active[torch.tensor(sorted(active_kerns), dtype=torch.long)] = True
                km = km & k_active
                prog_groups = active_groups
            else:
                loss_mse = (w_b * (torch.log(pred) - log_y_b) ** 2).sum() / w_b.sum().clamp(min=1e-6)
                km = batch["y_kernel_mask"]
                prog_groups = batch["multi_prog_groups"]

            loss = loss_mse
            if kernel_mse_weight > 0.0 and km.any():
                kw = batch["kern_fam_weights"][km]
                yk = batch["y_kernel"][km].clamp(min=1e-6)
                pk = pred_k[km]
                loss_kmse = (kw * (torch.log(pk) - torch.log(yk)) ** 2).sum() / kw.sum().clamp(min=1e-6)
                loss = loss + kernel_mse_weight * loss_kmse
            if listmle_weight > 0.0:
                y_rank = batch["y_whole"].clamp(min=1e-6) if rank_target == "latency_ms" else y_b
                loss_rank = compute_listmle_loss(pred, y_rank, prog_groups)
                loss = loss + listmle_weight * loss_rank
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if (epoch >= 10 and epoch % 2 == 0) or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_pred = model(val_packed).numpy()
            vm = evaluate_predictions(val_cfgs, val_pred)
            score = vm["kendall_tau"] - 0.15 * vm["log_rmse"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = {
            "validation": model(val_packed).numpy(),
            "test": model(test_packed).numpy(),
        }
    return preds, {"best_epoch": best_epoch, "best_val_score": best_score}, best_state


def describe_split(name: str, cfgs: list[dict]) -> str:
    fams = sorted({c["family"] for c in cfgs})
    full_fams = sorted({c["family"] for c in cfgs if c.get("level") == 3})
    l2_fams = sorted({c["family"] for c in cfgs if c.get("level") == 2})
    preview = ", ".join(full_fams[:6]) + ("..." if len(full_fams) > 6 else "")
    return f"{name.upper()} SPLIT ({len(fams)} families: {len(full_fams)} full [{preview}], {len(l2_fams)} L2)"


def print_table(title: str, rows: list[tuple[str, dict]]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Model':<26} | {'logRMSE':>7} | {'MAPE%':>6} | {'Tau':>6} | {'FamTau':>6} | "
        f"{'Top1%':>6} | {'Top5%':>6} | {'TriSpd':>6} | {'WhlSpd':>6} | {'Regr':>7} | {'Regr>2%':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows:
        lrmse = "    n/a" if math.isnan(m["log_rmse"]) else f"{m['log_rmse']:7.3f}"
        mape = "   n/a" if math.isnan(m["mape_pct"]) else f"{m['mape_pct']:6.1f}"
        print(
            f"{name:<26} | {lrmse} | {mape} | {m['kendall_tau']:6.3f} | {m['fam_macro_tau']:6.3f} | "
            f"{m['top1_regret_pct']:6.2f} | {m['top5_regret_pct']:6.2f} | {m['triton_speedup_geo']:5.3f}x | "
            f"{m['whole_speedup_geo']:5.3f}x | {m['regressions_any']:>3d}/{m['n_multi_prog']:<3d} | {m['regressions_gt2']:>3d}/{m['n_multi_prog']:<3d}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data/unified-pt29-bf16-graphs/dataset.json.gz")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results/cost-model")
    p.add_argument("--tag", type=str, default="unified_core", help="Filename prefix for summary/predictions JSON")
    p.add_argument("--suite", choices=("core", "gine", "core_gine", "roofline_gine", "full"), default="core", help="core: 4 minimal models; gine: base GINEConv; core_gine: Roofline+DeepSets+GINEConv; roofline_gine: roofline-anchored GINEConv; full: all")
    p.add_argument("--drop-overlaps", action="store_true", help="Exclude tagged is_overlap_variant models from train/val/test")
    p.add_argument("--exclude-sources", type=str, nargs="+", default=[], help="Exclude source_group values (e.g. kb_l2 kb_l3)")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument(
        "--kernel-mse-weight",
        type=float,
        default=1.0,
        help="Weight on direct per-kernel CUPTI log-MSE supervision (0.0 disables)",
    )
    p.add_argument(
        "--batch-sampling",
        choices=("one_fixed", "one_per_epoch", "all"),
        default="one_fixed",
        help="one_fixed: pick 1 of 4 batch sizes per base model once per seed (default); one_per_epoch: resample each epoch; all: use all batch sizes",
    )
    p.add_argument(
        "--rank-target",
        choices=("triton_total_ms", "latency_ms"),
        default="triton_total_ms",
        help="Target latency for ListMLE within-program ranking loss (default: triton_total_ms; latency_ms for whole-model ranking)",
    )
    p.add_argument(
        "--batch-programs",
        type=int,
        default=0,
        help="Programs per mini-batch (0 = auto: full-split if <=4000 train configs, else 64)",
    )
    p.add_argument("--save-checkpoints", action="store_true", help="Save best seed state_dicts + norm stats")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()

    t0 = time.time()
    ds = load_dataset(args.dataset)
    kernels = ds["kernels"]
    configs = ds["configs"]
    if args.drop_overlaps:
        before = len(configs)
        configs = [c for c in configs if not c.get("is_overlap_variant", False)]
        print(f"Filtered out overlap variants: {before} -> {len(configs)} configs", flush=True)
    if args.exclude_sources:
        excl = set(args.exclude_sources)
        before = len(configs)
        configs = [c for c in configs if c.get("source_group") not in excl]
        print(f"Excluded sources {sorted(excl)}: {before} -> {len(configs)} configs", flush=True)
    in_dim = int(ds["node_feat_dim"])

    by_split = {sp: [c for c in configs if c["split"] == sp] for sp in ("train", "validation", "test")}
    eval_map = {"validation": by_split["validation"], "test": by_split["test"]}
    x_mean, x_std, e_mean, e_std = compute_norm_stats(configs, kernels)

    effective_batch = args.batch_programs
    if effective_batch == 0 and len(by_split["train"]) > 4000:
        effective_batch = 64

    train_packed = (
        prepare_split_tensors(by_split["train"], kernels, x_mean, x_std, e_mean, e_std)
        if effective_batch == 0
        else None
    )
    val_packed = prepare_split_tensors(by_split["validation"], kernels, x_mean, x_std, e_mean, e_std)
    test_packed = prepare_split_tensors(by_split["test"], kernels, x_mean, x_std, e_mean, e_std)

    print(
        f"Loaded {len(configs)} configs (train={len(by_split['train'])}, "
        f"val={len(by_split['validation'])}, test={len(by_split['test'])}) | "
        f"in_dim={in_dim} | batch_programs={effective_batch} | packed in {time.time() - t0:.1f}s",
        flush=True,
    )

    all_preds: dict[str, dict] = {}
    val_rows: list[tuple[str, dict]] = []
    test_rows: list[tuple[str, dict]] = []
    summary_out: dict[str, dict] = {}
    ckpt_dir = args.out / "checkpoints"
    if args.save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    # References
    for ref_name, fn in [
        ("oracle_best", lambda cfgs: np.array([c["triton_total_ms"] for c in cfgs])),
        ("stock_torch_compile", lambda cfgs: np.array([0.0 if c.get("policy") == "baseline" else 1.0 for c in cfgs])),
    ]:
        vm = evaluate_predictions(eval_map["validation"], fn(eval_map["validation"]), rank_only=True)
        tm = evaluate_predictions(eval_map["test"], fn(eval_map["test"]), rank_only=True)
        val_rows.append((ref_name, vm))
        test_rows.append((ref_name, tm))
        summary_out[ref_name] = {"validation": vm, "test": tm}

    # Baselines
    if args.suite == "full":
        ib_val = run_inductor_bytes_baseline(eval_map["validation"])
        ib_test = run_inductor_bytes_baseline(eval_map["test"])
        val_rows.append(("inductor_bytes", evaluate_predictions(eval_map["validation"], ib_val, rank_only=True)))
        test_rows.append(("inductor_bytes", evaluate_predictions(eval_map["test"], ib_test, rank_only=True)))
        summary_out["inductor_bytes"] = {"validation": val_rows[-1][1], "test": test_rows[-1][1]}

    rf_preds, rf_params = run_roofline_baseline(by_split["train"], eval_map)
    print(f"  [roofline_3param] learned: {rf_params[0]:.3f} ms/GB + {rf_params[1]:.4f} ms/10M + {rf_params[2]*1000:.1f} us/launch", flush=True)
    val_rows.append(("roofline_3param", evaluate_predictions(eval_map["validation"], rf_preds["validation"])))
    test_rows.append(("roofline_3param", evaluate_predictions(eval_map["test"], rf_preds["test"])))
    summary_out["roofline_3param"] = {"validation": val_rows[-1][1], "test": test_rows[-1][1]}
    all_preds["roofline_3param"] = {k: v.tolist() for k, v in rf_preds.items()}

    if args.suite == "full":
        gbdt_preds = run_gbdt_baseline(by_split["train"], eval_map, seed=args.seeds[0])
        val_rows.append(("gbdt_tabular", evaluate_predictions(eval_map["validation"], gbdt_preds["validation"])))
        test_rows.append(("gbdt_tabular", evaluate_predictions(eval_map["test"], gbdt_preds["test"])))
        summary_out["gbdt_tabular"] = {"validation": val_rows[-1][1], "test": test_rows[-1][1]}
        all_preds["gbdt_tabular"] = {k: v.tolist() for k, v in gbdt_preds.items()}

    # Neural progression (3 seeds each + 3-seed ensemble)
    if args.suite == "core":
        nn_specs = [
            ("deepsets_logmse", "deepsets", 0.0),
            ("graphsage_logmse", "graphsage", 0.0),
            ("graphsage_listmle", "graphsage", 0.5),
        ]
    elif args.suite == "gine":
        nn_specs = [
            ("gineconv_logmse", "gine", 0.0),
            ("gineconv_listmle", "gine", 0.5),
        ]
    elif args.suite == "core_gine":
        nn_specs = [
            ("deepsets_logmse", "deepsets", 0.0),
            ("gineconv_logmse", "gine", 0.0),
            ("gineconv_listmle", "gine", 0.5),
        ]
    elif args.suite == "roofline_gine":
        nn_specs = [
            ("roofline_gine_logmse", "roofline_gine", 0.0),
            ("roofline_gine_listmle", "roofline_gine", 0.5),
        ]
    else:
        nn_specs = [
            ("deepsets_logmse", "deepsets", 0.0),
            ("graphsage_logmse", "graphsage", 0.0),
            ("graphsage_listmle", "graphsage", 0.5),
            ("gineconv_logmse", "gine", 0.0),
            ("gineconv_listmle", "gine", 0.5),
            ("roofline_gine_listmle", "roofline_gine", 0.5),
            ("roofline_graphsage_listmle", "roofline_graphsage", 0.5),
        ]
    for model_name, arch, rank_w in nn_specs:
        seed_val_preds, seed_test_preds = [], []
        seed_metrics = {"validation": [], "test": []}
        t_m = time.time()
        for s in args.seeds:
            preds, info, best_state = train_additive_nn(
                train_cfgs=by_split["train"],
                kernels=kernels,
                x_mean=x_mean,
                x_std=x_std,
                e_mean=e_mean,
                e_std=e_std,
                train_packed=train_packed,
                val_packed=val_packed,
                test_packed=test_packed,
                val_cfgs=by_split["validation"],
                test_cfgs=by_split["test"],
                in_dim=in_dim,
                arch=arch,
                listmle_weight=rank_w,
                rank_target=args.rank_target,
                kernel_mse_weight=args.kernel_mse_weight,
                batch_sampling=args.batch_sampling,
                roofline_init=rf_params if arch.startswith("roofline_") else None,
                hidden_dim=args.hidden_dim,
                num_layers=args.layers,
                epochs=args.epochs,
                batch_programs=effective_batch,
                seed=s,
            )
            if args.save_checkpoints:
                torch.save(
                    {
                        "arch": arch,
                        "in_dim": in_dim,
                        "edge_dim": int(val_packed["edge_attr"].size(1)),
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.layers,
                        "x_mean": x_mean,
                        "x_std": x_std,
                        "e_mean": e_mean,
                        "e_std": e_std,
                        "state_dict": best_state,
                        "best_epoch": info["best_epoch"],
                    },
                    ckpt_dir / f"{model_name}_seed{s}.pt",
                )
            vm_s = evaluate_predictions(eval_map["validation"], preds["validation"])
            tm_s = evaluate_predictions(eval_map["test"], preds["test"])
            seed_val_preds.append(preds["validation"])
            seed_test_preds.append(preds["test"])
            seed_metrics["validation"].append(vm_s)
            seed_metrics["test"].append(tm_s)

        mean_val = {
            k: float(np.mean([m[k] for m in seed_metrics["validation"]]))
            if isinstance(seed_metrics["validation"][0][k], (int, float))
            else seed_metrics["validation"][0][k]
            for k in seed_metrics["validation"][0]
        }
        mean_test = {
            k: float(np.mean([m[k] for m in seed_metrics["test"]]))
            if isinstance(seed_metrics["test"][0][k], (int, float))
            else seed_metrics["test"][0][k]
            for k in seed_metrics["test"][0]
        }
        mean_val["regressions_any"] = round(mean_val["regressions_any"])
        mean_test["regressions_any"] = round(mean_test["regressions_any"])
        mean_val["regressions_gt2"] = round(mean_val["regressions_gt2"])
        mean_test["regressions_gt2"] = round(mean_test["regressions_gt2"])
        mean_val["n_multi_prog"] = seed_metrics["validation"][0]["n_multi_prog"]
        mean_test["n_multi_prog"] = seed_metrics["test"][0]["n_multi_prog"]

        ens_val = np.exp(np.mean(np.log(np.clip(seed_val_preds, 1e-6, None)), axis=0))
        ens_test = np.exp(np.mean(np.log(np.clip(seed_test_preds, 1e-6, None)), axis=0))
        vm_ens = evaluate_predictions(eval_map["validation"], ens_val)
        tm_ens = evaluate_predictions(eval_map["test"], ens_test)
        router_res = tune_and_eval_router(
            eval_map["validation"], eval_map["test"], seed_val_preds, seed_test_preds
        )

        rt = router_res["test_at_selected"]
        print(
            f"  [{model_name:<26}] 3s done in {time.time() - t_m:.1f}s | "
            f"val: rmse={vm_ens['log_rmse']:.3f} tau={vm_ens['kendall_tau']:.3f} spd={vm_ens['triton_speedup_geo']:.3f}x | "
            f"test: rmse={tm_ens['log_rmse']:.3f} tau={tm_ens['kendall_tau']:.3f} spd={tm_ens['triton_speedup_geo']:.3f}x | "
            f"routed_test: spd={rt['triton_speedup_geo']:.3f}x regr={rt['regressions_any']}/{rt['n_multi_prog']} "
            f"(m={rt['margin']}, a={rt['min_agree']})",
            flush=True,
        )

        val_rows.append((f"{model_name}(3s)", mean_val))
        test_rows.append((f"{model_name}(3s)", mean_test))
        val_rows.append((f"{model_name}(ens)", vm_ens))
        test_rows.append((f"{model_name}(ens)", tm_ens))

        summary_out[model_name] = {
            "seed_mean": {"validation": mean_val, "test": mean_test},
            "ensemble": {"validation": vm_ens, "test": tm_ens},
            "selective_router": router_res,
            "per_seed": seed_metrics,
        }
        all_preds[model_name] = {
            "validation_ens": ens_val.tolist(),
            "test_ens": ens_test.tolist(),
            "validation_seeds": [p.tolist() for p in seed_val_preds],
            "test_seeds": [p.tolist() for p in seed_test_preds],
        }

    print_table(describe_split("validation", by_split["validation"]), val_rows)
    print_table(describe_split("test", by_split["test"]), test_rows)

    # Per-batch-size test evaluation (ALL 0.5x, ALL 1.0x, ALL 2.0x, ALL 4.0x individually)
    test_by_bs_summary: dict[str, dict] = {}
    bs_models: list[tuple[str, np.ndarray, bool]] = [
        ("oracle_best", np.array([c["triton_total_ms"] for c in eval_map["test"]]), True),
        ("stock_torch_compile", np.array([0.0 if c.get("policy") == "baseline" else 1.0 for c in eval_map["test"]]), True),
        ("roofline_3param", rf_preds["test"], False),
    ]
    for mname, _, _ in nn_specs:
        bs_models.append((f"{mname}(ens)", np.asarray(all_preds[mname]["test_ens"]), False))
    for mname, mpreds, ro in bs_models:
        test_by_bs_summary[mname] = evaluate_by_batch_scale(eval_map["test"], mpreds, rank_only=ro)
    summary_out["test_by_batch_scale"] = test_by_bs_summary

    for sc_lbl in sorted(next(iter(test_by_bs_summary.values())).keys(), key=lambda s: float(s[:-1])):
        sc_rows = [(mname, test_by_bs_summary[mname][sc_lbl]) for mname, _, _ in bs_models]
        print_table(f"TEST SPLIT — BATCH SCALE {sc_lbl}", sc_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    (args.out / f"{args.tag}_predictions.json").write_text(json.dumps(all_preds), encoding="utf-8")
    print(f"\nSaved results to {args.out} ({args.tag}_summary.json) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
