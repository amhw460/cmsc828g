#!/usr/bin/env python3
"""
Drop-in TorchInductor compiler pass powered by our trained GNN cost model.

Intercepts Scheduler.fuse_nodes() before Triton codegen runs:
  1. Generates candidate legal fusion partitions on CPU (stock Inductor, unfused,
     and random relaxed-heuristic rollouts).
  2. Deduplicates identical kernels across all candidates and scores the whole
     pool in one batched CPU forward pass (~1-2 ms) with a 3-seed GNN ensemble.
  3. Only overrides stock torch.compile if the best candidate's predicted speedup
     clears `safety_margin` (and optional seed-agreement threshold).

Usage:
    reranker = GNNPartitionReranker.from_checkpoint_dir("results/cost-model/checkpoints")
    with reranker.installed():
        compiled = torch.compile(model)
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_kernel_graphs import build_buffer_dtype_map, build_kernel_graph, canonical_kernel_signature
from src.fusion_policy import apply_merge, digest, legal_candidates, members, node_record, partition
from src.train_cost_model import AdditiveKernelNet


def _is_fusable_kernel_node(node) -> bool:
    """Return True for Inductor Triton-fusable nodes, skipping cuBLAS/cuDNN externs and no-ops."""
    cls = type(node).__name__
    if "Extern" in cls or "Nop" in cls or "Foreach" in cls:
        return False
    if hasattr(node, "get_nodes"):
        kids = list(node.get_nodes())
        if kids and all("Extern" in type(c).__name__ or "Nop" in type(c).__name__ for c in kids):
            return False
    return True


class GNNEnsembleScorer:
    """
    Loads a multi-seed ensemble of trained AdditiveKernelNet checkpoints on CPU
    and predicts total Triton runtime for a batch of candidate partitions.
    """

    def __init__(self, checkpoint_paths: list[Path]) -> None:
        """Load model weights and per-seed train normalization stats from checkpoint files."""
        if not checkpoint_paths:
            raise ValueError("Need at least one checkpoint path")
        self.checkpoint_paths = [Path(p) for p in checkpoint_paths]
        self.models: list[AdditiveKernelNet] = []
        self.norm_stats = []
        self.arch = ""

        for p in self.checkpoint_paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            self.arch = ck["arch"]
            m = AdditiveKernelNet(int(ck["in_dim"]), int(ck["edge_dim"]), int(ck["hidden_dim"]), int(ck["num_layers"]), dropout=0.0, arch=ck["arch"])
            m.load_state_dict(ck["state_dict"])
            m.eval()
            self.models.append(m)
            self.norm_stats.append((np.asarray(ck["x_mean"], np.float32), np.asarray(ck["x_std"], np.float32), np.asarray(ck["e_mean"], np.float32), np.asarray(ck["e_std"], np.float32)))

    @classmethod
    def from_checkpoint_dir(cls, ckpt_dir: str | Path, model_name: str = "roofline_gine_listmle", seeds=(42, 43, 44)):
        """Convenience loader that picks up `<model_name>_seed<S>.pt` from a directory."""
        d = Path(ckpt_dir)
        paths = [d / f"{model_name}_seed{s}.pt" for s in seeds if (d / f"{model_name}_seed{s}.pt").exists()]
        if not paths:
            raise FileNotFoundError(f"No checkpoints for {model_name} in {d}")
        return cls(paths)

    def score_partitions(self, candidate_groups, pre_by_name, buf_elem_bytes):
        """
        Featurize and score a list of candidate partitions in one batched pass.

        Identical fused kernels shared across candidates are deduplicated by their
        pre-fusion graph signature so each unique kernel only runs through the GNN
        once. Seed predictions are combined via geometric mean to match log-space
        training. Returns (ensemble_ms, per_seed_matrix, timing_stats).
        """
        t0 = time.perf_counter()
        unique_sigs, sig_to_idx, sig_to_graph = [], {}, {}
        cfg_idx_list, kern_idx_list = [], []

        for ci, groups in enumerate(candidate_groups):
            for nnames in groups:
                g, ksum = build_kernel_graph(nnames, pre_by_name, buf_elem_bytes=buf_elem_bytes)
                sig = canonical_kernel_signature(g)
                if sig not in sig_to_idx:
                    sig_to_idx[sig] = len(unique_sigs)
                    unique_sigs.append(sig)
                    sig_to_graph[sig] = (g, ksum)
                cfg_idx_list.append(ci)
                kern_idx_list.append(sig_to_idx[sig])

        n_cfgs, n_kerns = len(candidate_groups), len(unique_sigs)
        if n_kerns == 0:
            zeros = np.full(n_cfgs, 1e-6, dtype=np.float64)
            return zeros, np.tile(zeros, (len(self.models), 1)), {"featurize_ms": (time.perf_counter() - t0) * 1000.0, "infer_ms": 0.0, "num_unique_kernels": 0}

        # Pack all unique kernel graphs into one flat batch for fast CPU inference
        raw_xs, raw_eas, srcs, dsts, n2k, k_phys = [], [], [], [], [], []
        off = 0
        for ki, sig in enumerate(unique_sigs):
            g, ksum = sig_to_graph[sig]
            x = np.asarray(g["x"], dtype=np.float32)
            raw_xs.append(x)
            n2k.append(np.full(len(x), ki, dtype=np.int64))
            k_phys.append([float(ksum.get("read_bytes", 0) + ksum.get("write_bytes", 0)) / 1e9, float(ksum.get("numel", 0)) / 1e7, 1.0])
            ei = g.get("edge_index")
            if ei and len(ei[0]) > 0:
                srcs.append(np.asarray(ei[0], dtype=np.int64) + off)
                dsts.append(np.asarray(ei[1], dtype=np.int64) + off)
                raw_eas.append(np.asarray(g["edge_attr"], dtype=np.float32))
            off += len(x)

        x_raw = np.concatenate(raw_xs, axis=0)
        n2k_t, kp_t = torch.from_numpy(np.concatenate(n2k, axis=0)), torch.tensor(k_phys, dtype=torch.float32)
        ci_t, ki_t = torch.tensor(cfg_idx_list, dtype=torch.long), torch.tensor(kern_idx_list, dtype=torch.long)
        src_t = torch.from_numpy(np.concatenate(srcs, axis=0)) if srcs else torch.zeros(0, dtype=torch.long)
        dst_t = torch.from_numpy(np.concatenate(dsts, axis=0)) if dsts else torch.zeros(0, dtype=torch.long)
        ea_raw = np.concatenate(raw_eas, axis=0) if raw_eas else None
        feat_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        seed_preds = []
        with torch.no_grad():
            for model, (xm, xs, em, es) in zip(self.models, self.norm_stats):
                ea_t = torch.from_numpy((ea_raw - em) / es) if ea_raw is not None else torch.zeros((0, len(em)), dtype=torch.float32)
                batch = {
                    "x": torch.from_numpy((x_raw - xm) / xs), "src": src_t, "dst": dst_t, "edge_attr": ea_t,
                    "node_to_kernel": n2k_t, "k_phys": kp_t, "num_kernels": n_kerns, "cfg_idx": ci_t, "kern_idx": ki_t, "num_configs": n_cfgs,
                }
                seed_preds.append(model(batch).numpy().astype(np.float64))
        infer_ms = (time.perf_counter() - t1) * 1000.0

        seed_mat = np.asarray(seed_preds, dtype=np.float64)
        ens_ms = np.exp(np.mean(np.log(np.clip(seed_mat, 1e-6, None)), axis=0))
        return ens_ms, seed_mat, {"featurize_ms": feat_ms, "infer_ms": infer_ms, "num_unique_kernels": n_kerns}


class GNNPartitionReranker:
    """
    Compiler pass wrapper that plugs GNNEnsembleScorer into TorchInductor's
    Scheduler.fuse_nodes() and logs timing/override telemetry in `self.history`.
    """

    def __init__(self, scorer: GNNEnsembleScorer, num_candidates=24, safety_margin=0.005, require_seed_agreement=0.0, relaxed=True, seed=42, max_search_seconds=1.5):
        self.scorer, self.num_candidates = scorer, max(2, int(num_candidates))
        self.safety_margin, self.require_seed_agreement = float(safety_margin), float(require_seed_agreement)
        self.relaxed, self.seed, self.max_search_seconds = bool(relaxed), int(seed), float(max_search_seconds)
        self.history: list[dict] = []

    @classmethod
    def from_checkpoint_dir(cls, ckpt_dir, model_name="roofline_gine_listmle", seeds=(42, 43, 44), **kwargs):
        return cls(GNNEnsembleScorer.from_checkpoint_dir(ckpt_dir, model_name=model_name, seeds=seeds), **kwargs)

    @staticmethod
    def _snapshot(scheduler, nodes):
        """Save scheduler node list, fused-node map, and unmet_dependencies so we can roll back between rollouts."""
        return list(nodes), dict(scheduler.name_to_fused_node), {n: copy.copy(n.unmet_dependencies) for n in nodes}

    @staticmethod
    def _restore(scheduler, snap):
        """Restore scheduler state from a snapshot before trying the next candidate rollout."""
        orig_nodes, orig_map, orig_unmet = snap
        scheduler.name_to_fused_node.clear()
        scheduler.name_to_fused_node.update(orig_map)
        for n, u in orig_unmet.items():
            n.unmet_dependencies = copy.copy(u)
        restored = list(orig_nodes)
        if hasattr(scheduler, "nodes"):
            scheduler.nodes = restored
        return restored

    def _run_reranked_fuse(self, scheduler, nodes, original_fuse, fused_class):
        """Generate candidate partitions, score them with the GNN, and replay the winner if it beats stock."""
        t_all = time.perf_counter()
        cur = list(nodes) if nodes is not None else list(scheduler.nodes)
        if not legal_candidates(scheduler, cur, relaxed=self.relaxed):
            return original_fuse(scheduler, cur)

        t_pre = time.perf_counter()
        pre_nodes = [node_record(n) for n in cur]
        buf_bytes = build_buffer_dtype_map(pre_nodes)
        pre_by_name = {m: pn for pn in pre_nodes for m in (pn.get("members") or [])}
        pre_ms = (time.perf_counter() - t_pre) * 1000.0

        clean_snap = self._snapshot(scheduler, cur)
        groups_of = lambda nl: [list(members(n)) for n in nl if _is_fusable_kernel_node(n)]

        # Always include stock Inductor and unfused as candidate baselines, then fill the rest with random rollouts
        t_gen = time.perf_counter()
        stock_nodes = original_fuse(scheduler, self._restore(scheduler, clean_snap))
        stock_snap = self._snapshot(scheduler, stock_nodes)
        stock_dig = digest(partition(stock_nodes))
        seen = {stock_dig}
        cands = [{"policy": "stock", "trace": None, "groups": groups_of(stock_nodes), "digest": stock_dig}]

        unfused = self._restore(scheduler, clean_snap)
        unfused_dig = digest(partition(unfused))
        if unfused_dig not in seen:
            seen.add(unfused_dig)
            cands.append({"policy": "unfused", "trace": [], "groups": groups_of(unfused), "digest": unfused_dig})

        rng = random.Random(self.seed)
        fusable_n = sum(1 for n in cur if _is_fusable_kernel_node(n))
        for attempt in range(self.num_candidates * 2):
            if len(cands) >= self.num_candidates or (time.perf_counter() - t_gen) >= self.max_search_seconds:
                break
            roll = self._restore(scheduler, clean_snap)
            trace = []
            for _ in range(rng.randint(1, max(1, fusable_n))):
                pairs = legal_candidates(scheduler, roll, relaxed=self.relaxed)
                if not pairs:
                    break
                pair = rng.choice(pairs)
                trace.append((members(pair[0]), members(pair[1])))
                roll = apply_merge(scheduler, roll, pair, fused_class=fused_class)
            dig = digest(partition(roll))
            if dig not in seen:
                seen.add(dig)
                cands.append({"policy": f"rollout_{attempt}", "trace": trace, "groups": groups_of(roll), "digest": dig})
        gen_ms = (time.perf_counter() - t_gen) * 1000.0

        # Stock torch.compile is already near-optimal on most models, so only override if predicted gain clears safety_margin
        ens_ms, seed_mat, info = self.scorer.score_partitions([c["groups"] for c in cands], pre_by_name, buf_bytes)
        stock_pred, best_idx = float(ens_ms[0]), int(np.argmin(ens_ms))
        best_pred = float(ens_ms[best_idx])
        gain = (stock_pred - best_pred) / max(stock_pred, 1e-9)
        agree = float(np.mean(seed_mat[:, best_idx] < seed_mat[:, 0])) if best_idx != 0 else 0.0
        override = best_idx != 0 and gain >= self.safety_margin and agree >= self.require_seed_agreement

        if not override:
            final_nodes, chosen_idx = self._restore(scheduler, stock_snap), 0
        else:
            chosen_idx = best_idx
            final_nodes = self._restore(scheduler, clean_snap)
            for m0, m1 in cands[best_idx]["trace"]:
                by_m = {members(n): n for n in final_nodes}
                final_nodes = apply_merge(scheduler, final_nodes, (by_m[m0], by_m[m1]), fused_class=fused_class)

        self.history.append({
            "num_pre_nodes": len(cur), "num_fusable_nodes": fusable_n, "num_unique_candidates": len(cands),
            "num_unique_kernels_scored": info["num_unique_kernels"], "pre_serialize_ms": pre_ms, "cand_gen_ms": gen_ms,
            "featurize_ms": info["featurize_ms"], "gnn_infer_ms": info["infer_ms"], "total_pass_ms": (time.perf_counter() - t_all) * 1000.0,
            "stock_pred_ms": stock_pred, "best_pred_ms": best_pred, "pred_gain_pct": gain * 100.0, "seed_agree": agree,
            "overrode_stock": override, "chosen_policy": cands[chosen_idx]["policy"],
            "stock_num_kernels": len(cands[0]["groups"]), "chosen_num_kernels": len(cands[chosen_idx]["groups"]),
        })
        return final_nodes

    @contextmanager
    def installed(self):
        """Patch Scheduler.fuse_nodes() (and relax Inductor fusion caps if enabled) for the duration of a compile."""
        from torch._inductor import config, scheduler as sched
        orig = sched.Scheduler.fuse_nodes
        prev_aggr, prev_max = config.aggressive_fusion, config.max_fusion_size
        sched.Scheduler.fuse_nodes = lambda inst, nodes=None: self._run_reranked_fuse(inst, nodes, orig, sched.FusedSchedulerNode)
        if self.relaxed:
            config.aggressive_fusion, config.max_fusion_size = True, 256
        try:
            yield self
        finally:
            sched.Scheduler.fuse_nodes = orig
            config.aggressive_fusion, config.max_fusion_size = prev_aggr, prev_max
