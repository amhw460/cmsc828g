#!/usr/bin/env python3
"""Drop-in TorchInductor compiler pass: CPU-only partition search + GNN reranking + stock safety gate.

Still compiles Triton/C++ ONCE (~1.05x-1.15x stock torch.compile time):
  1. Intercepts Scheduler.fuse_nodes() before codegen runs.
  2. Snapshots pre-fusion Scheduler state (node features, name_to_fused_node, unmet_dependencies).
  3. Generates N candidate legal partitions purely on CPU:
       - Candidate 0: Stock TorchInductor (original_fuse)
       - Candidate 1: Unfused (optional, when helpful)
       - Candidates 2..N-1: Randomized legal fusion rollouts (with optional relaxed legality)
     Each rollout restores the clean pre-fusion snapshot, so FX lowering never re-runs.
  4. Deduplicates unique kernel subgraphs across all candidates and scores them in ONE
     batched CPU forward pass per ensemble seed (~1-3 ms total).
  5. Applies a stock safety gate: adopts the GNN's best candidate only if its predicted
     Triton latency beats stock by >= safety_margin (and optional ensemble seed agreement);
     otherwise keeps stock's exact partition.
  6. Installs the single winning partition onto Scheduler and hands it to normal codegen.

Usage:
    from src.gnn_compiler_pass import GNNPartitionReranker

    reranker = GNNPartitionReranker.from_checkpoint_dir(
        "results/cost-model/checkpoints",
        model_name="gineconv_listmle",
        num_candidates=32,
        safety_margin=0.005,
    )
    with reranker.installed():
        compiled = torch.compile(model)
        out = compiled(x)
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import inspect
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_kernel_graphs import (
    build_buffer_dtype_map,
    build_kernel_graph,
    canonical_kernel_signature,
)
from src.fusion_policy import (
    apply_merge,
    digest,
    legal_candidates,
    members,
    node_record,
    partition,
)
from src.train_cost_model import AdditiveKernelNet


def _is_fusable_kernel_node(node) -> bool:
    """Return True for Inductor SchedulerNode / FusedSchedulerNode (compiled to Triton/C++),
    False for ExternKernelSchedulerNode (cuBLAS/cuDNN) and NopKernelSchedulerNode."""
    cls_name = type(node).__name__
    if "Extern" in cls_name or "Nop" in cls_name or "Foreach" in cls_name:
        return False
    # Check child nodes if fused
    if hasattr(node, "get_nodes"):
        children = list(node.get_nodes())
        if children and all(
            ("Extern" in type(c).__name__ or "Nop" in type(c).__name__)
            for c in children
        ):
            return False
    return True


class GNNEnsembleScorer:
    """Loads a 1..K seed AdditiveKernelNet ensemble on CPU and scores candidate partitions."""

    def __init__(self, checkpoint_paths: list[Path]) -> None:
        if not checkpoint_paths:
            raise ValueError("Need at least one checkpoint path")
        self.checkpoint_paths = [Path(p) for p in checkpoint_paths]
        self.models: list[AdditiveKernelNet] = []
        self.norm_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.arch = ""

        for p in self.checkpoint_paths:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            self.arch = ckpt["arch"]
            m = AdditiveKernelNet(
                in_dim=int(ckpt["in_dim"]),
                edge_dim=int(ckpt["edge_dim"]),
                hidden_dim=int(ckpt["hidden_dim"]),
                num_layers=int(ckpt["num_layers"]),
                dropout=0.0,
                arch=ckpt["arch"],
            )
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self.models.append(m)
            self.norm_stats.append((
                np.asarray(ckpt["x_mean"], dtype=np.float32),
                np.asarray(ckpt["x_std"], dtype=np.float32),
                np.asarray(ckpt["e_mean"], dtype=np.float32),
                np.asarray(ckpt["e_std"], dtype=np.float32),
            ))

    @classmethod
    def from_checkpoint_dir(
        cls,
        ckpt_dir: str | Path,
        model_name: str = "gineconv_listmle",
        seeds: tuple[int, ...] = (42, 43, 44),
    ) -> "GNNEnsembleScorer":
        d = Path(ckpt_dir)
        paths = [d / f"{model_name}_seed{s}.pt" for s in seeds if (d / f"{model_name}_seed{s}.pt").exists()]
        if not paths:
            raise FileNotFoundError(f"No checkpoints found for {model_name} in {d}")
        return cls(paths)

    def score_partitions(
        self,
        candidate_kernel_member_lists: list[list[list[str]]],
        pre_by_name: dict[str, dict],
        buf_elem_bytes: dict[str, int],
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Score N candidate partitions in a single deduplicated batched forward pass per seed.

        Returns:
            ens_ms: np.ndarray [N] geometric-mean predicted latency (ms)
            seed_ms: np.ndarray [S, N] per-seed predicted latency (ms)
            timing: dict with featurize_ms, infer_ms, num_unique_kernels
        """
        t_feat0 = time.perf_counter()
        unique_sigs: list[str] = []
        sig_to_idx: dict[str, int] = {}
        sig_to_graph: dict[str, tuple[dict, dict]] = {}
        cfg_idx_list: list[int] = []
        kern_idx_list: list[int] = []

        for c_idx, kern_groups in enumerate(candidate_kernel_member_lists):
            for nnames in kern_groups:
                graph, ksum = build_kernel_graph(nnames, pre_by_name, buf_elem_bytes=buf_elem_bytes)
                sig = canonical_kernel_signature(graph)
                if sig not in sig_to_idx:
                    sig_to_idx[sig] = len(unique_sigs)
                    unique_sigs.append(sig)
                    sig_to_graph[sig] = (graph, ksum)
                cfg_idx_list.append(c_idx)
                kern_idx_list.append(sig_to_idx[sig])

        n_cfgs = len(candidate_kernel_member_lists)
        n_kerns = len(unique_sigs)
        if n_kerns == 0:
            zeros = np.full(n_cfgs, 1e-6, dtype=np.float64)
            return zeros, np.tile(zeros, (len(self.models), 1)), {
                "featurize_ms": (time.perf_counter() - t_feat0) * 1000.0,
                "infer_ms": 0.0,
                "num_unique_kernels": 0,
            }

        # Pre-extract raw unnormalized arrays once
        raw_xs, raw_eas, src_chunks, dst_chunks, n2k_chunks, k_phys = [], [], [], [], [], []
        node_offset = 0
        for k_idx, sig in enumerate(unique_sigs):
            g, ksum = sig_to_graph[sig]
            x = np.asarray(g["x"], dtype=np.float32)
            n_nodes = x.shape[0]
            raw_xs.append(x)
            n2k_chunks.append(np.full(n_nodes, k_idx, dtype=np.int64))
            ext_bytes = float(ksum.get("read_bytes", 0) + ksum.get("write_bytes", 0))
            numel = float(ksum.get("numel", 0))
            k_phys.append([ext_bytes / 1e9, numel / 1e7, 1.0])
            ei = g.get("edge_index")
            if ei and len(ei[0]) > 0:
                src_chunks.append(np.asarray(ei[0], dtype=np.int64) + node_offset)
                dst_chunks.append(np.asarray(ei[1], dtype=np.int64) + node_offset)
                raw_eas.append(np.asarray(g["edge_attr"], dtype=np.float32))
            node_offset += n_nodes

        x_raw = np.concatenate(raw_xs, axis=0)
        n2k_t = torch.from_numpy(np.concatenate(n2k_chunks, axis=0))
        k_phys_t = torch.tensor(k_phys, dtype=torch.float32)
        cfg_idx_t = torch.tensor(cfg_idx_list, dtype=torch.long)
        kern_idx_t = torch.tensor(kern_idx_list, dtype=torch.long)
        if src_chunks:
            src_t = torch.from_numpy(np.concatenate(src_chunks, axis=0))
            dst_t = torch.from_numpy(np.concatenate(dst_chunks, axis=0))
            ea_raw = np.concatenate(raw_eas, axis=0)
        else:
            src_t = torch.zeros(0, dtype=torch.long)
            dst_t = torch.zeros(0, dtype=torch.long)
            ea_raw = None

        featurize_ms = (time.perf_counter() - t_feat0) * 1000.0

        t_inf0 = time.perf_counter()
        seed_preds = []
        with torch.no_grad():
            for model, (xm, xs, em, es) in zip(self.models, self.norm_stats):
                x_t = torch.from_numpy((x_raw - xm) / xs)
                if ea_raw is not None:
                    ea_t = torch.from_numpy((ea_raw - em) / es)
                else:
                    ea_t = torch.zeros((0, len(em)), dtype=torch.float32)
                batch = {
                    "x": x_t,
                    "src": src_t,
                    "dst": dst_t,
                    "edge_attr": ea_t,
                    "node_to_kernel": n2k_t,
                    "k_phys": k_phys_t,
                    "num_kernels": n_kerns,
                    "cfg_idx": cfg_idx_t,
                    "kern_idx": kern_idx_t,
                    "num_configs": n_cfgs,
                }
                pred = model(batch).numpy().astype(np.float64)
                seed_preds.append(pred)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        seed_mat = np.asarray(seed_preds, dtype=np.float64)
        ens_ms = np.exp(np.mean(np.log(np.clip(seed_mat, 1e-6, None)), axis=0))
        return ens_ms, seed_mat, {
            "featurize_ms": featurize_ms,
            "infer_ms": infer_ms,
            "num_unique_kernels": n_kerns,
        }


class GNNPartitionReranker:
    """Method 2: CPU-only multi-candidate partition search + GNN reranking + stock safety gate."""

    def __init__(
        self,
        scorer: GNNEnsembleScorer,
        num_candidates: int = 24,
        safety_margin: float = 0.005,
        require_seed_agreement: float = 0.0,
        relaxed: bool = True,
        seed: int = 42,
        max_search_seconds: float = 1.5,
    ) -> None:
        self.scorer = scorer
        self.num_candidates = max(2, int(num_candidates))
        self.safety_margin = float(safety_margin)
        self.require_seed_agreement = float(require_seed_agreement)
        self.relaxed = bool(relaxed)
        self.seed = int(seed)
        self.max_search_seconds = float(max_search_seconds)
        self.history: list[dict] = []

    @classmethod
    def from_checkpoint_dir(
        cls,
        ckpt_dir: str | Path,
        model_name: str = "gineconv_listmle",
        seeds: tuple[int, ...] = (42, 43, 44),
        **kwargs,
    ) -> "GNNPartitionReranker":
        scorer = GNNEnsembleScorer.from_checkpoint_dir(ckpt_dir, model_name=model_name, seeds=seeds)
        return cls(scorer=scorer, **kwargs)

    @staticmethod
    def _snapshot(scheduler, nodes):
        return (
            list(nodes),
            dict(scheduler.name_to_fused_node),
            {n: copy.copy(n.unmet_dependencies) for n in nodes},
        )

    @staticmethod
    def _restore(scheduler, snap):
        orig_nodes, orig_map, orig_unmet = snap
        scheduler.name_to_fused_node.clear()
        scheduler.name_to_fused_node.update(orig_map)
        for n, u in orig_unmet.items():
            n.unmet_dependencies = copy.copy(u)
        return list(orig_nodes)

    def _run_reranked_fuse(self, scheduler, nodes, original_fuse, fused_class):
        t_all0 = time.perf_counter()
        current_nodes = list(nodes) if nodes is not None else list(scheduler.nodes)

        # Quick exit if nothing is fusable
        init_pairs = legal_candidates(scheduler, current_nodes, relaxed=self.relaxed)
        if not init_pairs:
            return original_fuse(scheduler, current_nodes)

        # 1. Serialize pre-fusion nodes ONCE for leak-free GNN featurization
        t_pre0 = time.perf_counter()
        pre_nodes = [node_record(n) for n in current_nodes]
        buf_elem_bytes = build_buffer_dtype_map(pre_nodes)
        pre_by_name = {}
        for pn in pre_nodes:
            for m in pn.get("members") or []:
                pre_by_name[m] = pn
        pre_serialize_ms = (time.perf_counter() - t_pre0) * 1000.0

        # 2. Snapshot clean pre-fusion scheduler state
        clean_snap = self._snapshot(scheduler, current_nodes)

        # 3. Generate candidate partitions on CPU
        # Each candidate stores: (policy_name, merge_trace_or_None, final_kernel_member_lists, partition_digest)
        t_gen0 = time.perf_counter()
        candidates: list[dict] = []
        seen_digests: set[str] = set()

        def extract_fusable_groups(node_list):
            return [list(members(n)) for n in node_list if _is_fusable_kernel_node(n)]

        # Candidate 0: Stock TorchInductor
        stock_nodes = original_fuse(scheduler, self._restore(scheduler, clean_snap))
        stock_snap = self._snapshot(scheduler, stock_nodes)
        stock_part = partition(stock_nodes)
        stock_dig = digest(stock_part)
        seen_digests.add(stock_dig)
        candidates.append({
            "policy": "stock",
            "trace": None,
            "snap": stock_snap,
            "groups": extract_fusable_groups(stock_nodes),
            "digest": stock_dig,
        })

        # Candidate 1: Unfused (0 merges)
        unfused_nodes = self._restore(scheduler, clean_snap)
        unfused_dig = digest(partition(unfused_nodes))
        if unfused_dig not in seen_digests:
            seen_digests.add(unfused_dig)
            candidates.append({
                "policy": "unfused",
                "trace": [],
                "snap": None,
                "groups": extract_fusable_groups(unfused_nodes),
                "digest": unfused_dig,
            })

        # Candidates 2..N-1: Randomized legal rollouts (time-capped so compile overhead stays tiny)
        rng = random.Random(self.seed)
        max_attempts = self.num_candidates * 2
        fusable_count = sum(1 for n in current_nodes if _is_fusable_kernel_node(n))
        for attempt in range(max_attempts):
            if len(candidates) >= self.num_candidates:
                break
            if (time.perf_counter() - t_gen0) >= self.max_search_seconds:
                break

            roll_nodes = self._restore(scheduler, clean_snap)
            # Bias merge budgets across partial and aggressive fusions
            budget = rng.randint(1, max(1, fusable_count))
            trace = []
            for _ in range(budget):
                pairs = legal_candidates(scheduler, roll_nodes, relaxed=self.relaxed)
                if not pairs:
                    break
                pair = rng.choice(pairs)
                trace.append((members(pair[0]), members(pair[1])))
                roll_nodes = apply_merge(scheduler, roll_nodes, pair, fused_class=fused_class)

            dig = digest(partition(roll_nodes))
            if dig not in seen_digests:
                seen_digests.add(dig)
                candidates.append({
                    "policy": f"rollout_{attempt}",
                    "trace": trace,
                    "snap": None,
                    "groups": extract_fusable_groups(roll_nodes),
                    "digest": dig,
                })

        cand_gen_ms = (time.perf_counter() - t_gen0) * 1000.0

        # 4. Score all unique candidate partitions in one batched GNN pass
        ens_ms, seed_mat, score_info = self.scorer.score_partitions(
            [c["groups"] for c in candidates],
            pre_by_name=pre_by_name,
            buf_elem_bytes=buf_elem_bytes,
        )

        stock_pred = float(ens_ms[0])
        best_idx = int(np.argmin(ens_ms))
        best_pred = float(ens_ms[best_idx])
        pred_gain = (stock_pred - best_pred) / max(stock_pred, 1e-9)
        seed_agree = float(np.mean(seed_mat[:, best_idx] < seed_mat[:, 0])) if best_idx != 0 else 0.0

        override = (
            best_idx != 0
            and pred_gain >= self.safety_margin
            and seed_agree >= self.require_seed_agreement
        )

        # 5. Materialize ONLY the winning partition onto the real Scheduler
        if not override:
            final_nodes = self._restore(scheduler, stock_snap)
            chosen_policy = "stock"
            chosen_idx = 0
        else:
            chosen_idx = best_idx
            chosen_policy = candidates[best_idx]["policy"]
            final_nodes = self._restore(scheduler, clean_snap)
            for m0, m1 in candidates[best_idx]["trace"]:
                by_m = {members(n): n for n in final_nodes}
                pair = (by_m[m0], by_m[m1])
                final_nodes = apply_merge(scheduler, final_nodes, pair, fused_class=fused_class)

        total_overhead_ms = (time.perf_counter() - t_all0) * 1000.0
        self.history.append({
            "num_pre_nodes": len(current_nodes),
            "num_fusable_nodes": fusable_count,
            "num_unique_candidates": len(candidates),
            "num_unique_kernels_scored": score_info["num_unique_kernels"],
            "pre_serialize_ms": pre_serialize_ms,
            "cand_gen_ms": cand_gen_ms,
            "featurize_ms": score_info["featurize_ms"],
            "gnn_infer_ms": score_info["infer_ms"],
            "total_pass_ms": total_overhead_ms,
            "stock_pred_ms": stock_pred,
            "best_pred_ms": best_pred,
            "pred_gain_pct": pred_gain * 100.0,
            "seed_agree": seed_agree,
            "overrode_stock": override,
            "chosen_policy": chosen_policy,
            "stock_num_kernels": len(candidates[0]["groups"]),
            "chosen_num_kernels": len(candidates[chosen_idx]["groups"]),
        })
        return final_nodes

    @contextmanager
    def installed(self):
        from torch._inductor import scheduler as sched

        original_fuse = sched.Scheduler.fuse_nodes
        reranker = self

        def hooked_fuse(instance, nodes=None):
            return reranker._run_reranked_fuse(instance, nodes, original_fuse, sched.FusedSchedulerNode)

        sched.Scheduler.fuse_nodes = hooked_fuse
        try:
            yield self
        finally:
            sched.Scheduler.fuse_nodes = original_fuse


def _run_local_smoke_benchmark() -> None:
    """Compile 3 real PyTorch models locally on CPU: Stock torch.compile vs GNNPartitionReranker."""
    import torch.nn as nn

    class ConvNormBlock(nn.Module):
        def __init__(self, c=32):
            super().__init__()
            self.conv1 = nn.Conv2d(c, c, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(c)
            self.conv2 = nn.Conv2d(c, c, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(c)

        def forward(self, x):
            y = torch.nn.functional.gelu(self.bn1(self.conv1(x)))
            y = self.bn2(self.conv2(y)) + x
            return torch.nn.functional.silu(y) * torch.sigmoid(y)

    class TransformerBlock(nn.Module):
        def __init__(self, d=128, nhead=4):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
            self.ln2 = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, d * 4)
            self.fc2 = nn.Linear(d * 4, d)

        def forward(self, x):
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, need_weights=False)
            x = x + a
            h2 = self.ln2(x)
            return x + self.fc2(torch.nn.functional.gelu(self.fc1(h2)))

    class MultiBranchMLP(nn.Module):
        def __init__(self, d=256):
            super().__init__()
            self.w1 = nn.Linear(d, d)
            self.w2 = nn.Linear(d, d)
            self.ln = nn.LayerNorm(d)

        def forward(self, x):
            a = torch.nn.functional.silu(self.w1(x))
            b = torch.tanh(self.w2(x))
            z = self.ln(a * b + x)
            return z * torch.sigmoid(z) + torch.relu(a - b)

    workloads = [
        ("ConvNormBlock", ConvNormBlock().eval(), (torch.randn(4, 32, 32, 32),)),
        ("TransformerBlock", TransformerBlock().eval(), (torch.randn(4, 32, 128),)),
        ("MultiBranchMLP", MultiBranchMLP().eval(), (torch.randn(32, 256),)),
    ]

    ckpt_dir = PROJECT_ROOT / "results/cost-model/checkpoints"
    reranker = GNNPartitionReranker.from_checkpoint_dir(
        ckpt_dir,
        model_name="gineconv_listmle",
        num_candidates=24,
        safety_margin=0.005,
        relaxed=True,
    )

    torch._inductor.config.force_disable_caches = True
    print(f"Loaded {len(reranker.scorer.models)}-seed {reranker.scorer.arch} ensemble from {ckpt_dir}")
    print(f"{'Model':<18} | {'Stock (s)':>9} | {'GNN (s)':>8} | {'Ratio':>6} | {'Cands':>5} | {'Gen ms':>7} | {'GNN ms':>6} | {'Ovrd':>4} | {'Gain%':>6} | {'Match':>5}")
    print("-" * 102)

    for name, mod, inputs in workloads:
        with torch.no_grad():
            ref = mod(*inputs)

        torch._dynamo.reset()
        t0 = time.perf_counter()
        c_stock = torch.compile(mod)
        with torch.no_grad():
            out_stock = c_stock(*inputs)
        stock_s = time.perf_counter() - t0

        torch._dynamo.reset()
        reranker.history.clear()
        t1 = time.perf_counter()
        with reranker.installed():
            c_gnn = torch.compile(mod)
            with torch.no_grad():
                out_gnn = c_gnn(*inputs)
        gnn_s = time.perf_counter() - t1

        ok = torch.allclose(ref, out_gnn, atol=1e-4, rtol=1e-4) and torch.allclose(out_stock, out_gnn, atol=1e-4, rtol=1e-4)
        st = reranker.history[-1] if reranker.history else {}
        print(
            f"{name:<18} | {stock_s:9.2f} | {gnn_s:8.2f} | {gnn_s/max(stock_s,1e-6):5.2f}x | "
            f"{st.get('num_unique_candidates', 0):5d} | {st.get('cand_gen_ms', 0.0):7.1f} | "
            f"{st.get('gnn_infer_ms', 0.0):6.2f} | {str(st.get('overrode_stock', False)):>4} | "
            f"{st.get('pred_gain_pct', 0.0):+5.2f}% | {str(ok):>5}"
        )


if __name__ == "__main__":
    _run_local_smoke_benchmark()
