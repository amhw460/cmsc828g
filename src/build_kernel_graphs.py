#!/usr/bin/env python3
"""Build kernel graphs, tabular features, and a clean 80/10/10 family split from Modal A100 results."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import random
import re
import statistics

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OP_VOCAB = [
    "add", "sub", "mul", "div", "exp", "log", "sqrt", "rsqrt",
    "relu", "tanh", "sigmoid", "gelu", "max", "min", "sum", "mean",
    "softmax", "pool", "norm", "clamp", "pow", "reciprocal", "where", "cat",
]

DTYPE_BYTES = {
    "torch.float32": 4, "torch.float": 4,
    "torch.float16": 2, "torch.bfloat16": 2,
    "torch.float64": 8,
    "torch.int64": 8, "torch.int32": 4, "torch.int16": 2, "torch.int8": 1,
    "torch.uint8": 1, "torch.bool": 1,
}


def safe_int(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 1


def prod_int(dims) -> int:
    out = 1
    for d in dims or ():
        out *= max(1, safe_int(d))
    return out


def dep_numel(dep: dict, fallback_numel: int) -> int:
    sz = dep.get("size") or []
    if sz:
        return prod_int(sz)
    return fallback_numel


def parse_node_features(node: dict) -> tuple[list[float], dict]:
    """Turn one pre-fusion SchedulerNode dict into a fixed-size numeric feature vector."""
    comps = node.get("components") or [{}]
    c0 = comps[0]
    kind = node.get("kind", "")
    dtype = c0.get("dtype", "torch.float32")
    elem_bytes = DTYPE_BYTES.get(dtype, 4)
    size_list = [safe_int(x) for x in (c0.get("size") or [])]
    stride_list = [safe_int(x) for x in (c0.get("stride") or [])]
    numel = prod_int(size_list) if size_list else 1
    rank = len(size_list)
    is_contig = 1.0 if (not stride_list or stride_list[-1] == 1) else 0.0

    loop_ir = (node.get("loop_ir") or "").lower()
    is_reduction = 1.0 if ("reduction" in loop_ir or "ops.reduction" in loop_ir) else 0.0

    reads = node.get("reads") or []
    writes = node.get("writes") or []
    read_bytes = sum(dep_numel(d, numel) * elem_bytes for d in reads)
    write_bytes = sum(dep_numel(d, numel) * elem_bytes for d in writes)

    has_broadcast = 0.0
    has_strided = 0.0
    for d in reads:
        idx = str(d.get("index", ""))
        if "*" in idx or "+" in idx or "-" in idx:
            has_strided = 1.0
        elif idx and idx != "c0" and "built-in" not in idx:
            has_broadcast = 1.0

    # Kind one-hot (4)
    kind_vec = [
        1.0 if kind == "SchedulerNode" else 0.0,
        1.0 if "Extern" in kind else 0.0,
        1.0 if "Nop" in kind else 0.0,
        1.0 if kind not in ("SchedulerNode",) and "Extern" not in kind and "Nop" not in kind else 0.0,
    ]
    # Dtype one-hot (6)
    dtype_vec = [
        1.0 if dtype in ("torch.float32", "torch.float") else 0.0,
        1.0 if dtype == "torch.float16" else 0.0,
        1.0 if dtype == "torch.bfloat16" else 0.0,
        1.0 if "int" in dtype else 0.0,
        1.0 if dtype == "torch.bool" else 0.0,
        1.0 if dtype not in ("torch.float32", "torch.float", "torch.float16", "torch.bfloat16", "torch.bool") and "int" not in dtype else 0.0,
    ]
    # Padded log shapes (6)
    padded_shape = [math.log1p(size_list[i]) if i < len(size_list) else 0.0 for i in range(6)]

    # Op multi-hot from origins + loop_ir (24)
    origins_text = " ".join(
        str(o).lower() for comp in comps for o in (comp.get("origins") or [])
    )
    combined_ops = origins_text + " " + loop_ir
    op_vec = [1.0 if op in combined_ops else 0.0 for op in OP_VOCAB]

    scalars = [
        is_reduction,
        math.log1p(numel),
        math.log1p(elem_bytes),
        math.log1p(read_bytes),
        math.log1p(write_bytes),
        math.log1p(len(reads)),
        math.log1p(len(writes)),
        float(rank),
        is_contig,
        has_broadcast,
        has_strided,
        math.log1p(len(comps)),
    ]
    feat = kind_vec + dtype_vec + scalars + padded_shape + op_vec
    meta = {
        "numel": numel,
        "elem_bytes": elem_bytes,
        "read_bytes": read_bytes,
        "write_bytes": write_bytes,
        "is_reduction": int(is_reduction),
        "reads": reads,
        "writes": writes,
    }
    return feat, meta


def build_kernel_graph(node_names: list[str], pre_by_name: dict[str, dict]) -> tuple[dict, dict]:
    """Construct a node/edge graph for one fused Triton kernel from its pre-fusion child nodes."""
    # Deduplicate preserving order
    ordered = []
    seen = set()
    for n in node_names:
        if n in pre_by_name and n not in seen:
            ordered.append(n)
            seen.add(n)

    if not ordered:
        # Fallback single dummy node if node_schedule was empty
        dummy_x = [0.0] * (4 + 6 + 12 + 6 + len(OP_VOCAB))
        return {"x": [dummy_x], "edge_index": [[], []], "edge_attr": []}, {
            "num_nodes": 0, "read_bytes": 0, "write_bytes": 0,
            "internal_bytes": 0, "numel": 0, "num_reductions": 0, "num_internal_edges": 0,
        }

    x_list = []
    metas = []
    writer_of: dict[str, int] = {}
    for idx, name in enumerate(ordered):
        feat, meta = parse_node_features(pre_by_name[name])
        x_list.append(feat)
        metas.append(meta)
        writer_of[name] = idx
        for w in meta["writes"]:
            b = w.get("buffer")
            if b:
                writer_of[b] = idx

    src_edges, dst_edges, edge_attrs = [], [], []
    internal_bytes = 0
    internal_edges = 0
    external_read_bytes = 0
    external_write_bytes = 0

    # Buffers read by a later node inside the same kernel are fused (avoiding HBM round-trip).
    internally_consumed_bufs = set()
    for v, meta in enumerate(metas):
        for r in meta["reads"]:
            b = r.get("buffer")
            eb = dep_numel(r, meta["numel"]) * meta["elem_bytes"]
            if b in writer_of and writer_of[b] != v:
                u = writer_of[b]
                internally_consumed_bufs.add(b)
                internal_bytes += eb
                internal_edges += 1
                idx_str = str(r.get("index", ""))
                non_contig = 1.0 if ("*" in idx_str or "+" in idx_str or (idx_str and idx_str != "c0" and "built-in" not in idx_str)) else 0.0
                # Bidirectional edges: forward (producer -> consumer) and reverse (consumer -> producer)
                src_edges.extend([u, v])
                dst_edges.extend([v, u])
                edge_attrs.append([1.0, 0.0, math.log1p(eb), non_contig])
                edge_attrs.append([0.0, 1.0, math.log1p(eb), non_contig])
            else:
                external_read_bytes += eb

    for u, meta in enumerate(metas):
        for w in meta["writes"]:
            b = w.get("buffer")
            eb = dep_numel(w, meta["numel"]) * meta["elem_bytes"]
            if b not in internally_consumed_bufs:
                external_write_bytes += eb

    summary = {
        "num_nodes": len(ordered),
        "read_bytes": external_read_bytes,
        "write_bytes": external_write_bytes,
        "internal_bytes": internal_bytes,
        "numel": sum(m["numel"] for m in metas),
        "num_reductions": sum(m["is_reduction"] for m in metas),
        "num_internal_edges": internal_edges,
    }
    return {"x": x_list, "edge_index": [src_edges, dst_edges], "edge_attr": edge_attrs}, summary


def resplit_80_10_10(workloads: list[dict], seed: int = 42) -> dict[str, str]:
    """Re-split passing workloads 80/10/10 grouped by family and stratified by KernelBench level."""
    rng = random.Random(seed)
    fam_to_split: dict[str, str] = {}
    for level in sorted({w["level"] for w in workloads}):
        fams = sorted({w["family"] for w in workloads if w["level"] == level})
        rng.shuffle(fams)
        n = len(fams)
        n_val = max(1, round(n * 0.10)) if n >= 3 else 0
        n_test = max(1, round(n * 0.10)) if n >= 3 else 0
        n_train = n - n_val - n_test
        for f in fams[:n_train]:
            fam_to_split[f] = "train"
        for f in fams[n_train : n_train + n_val]:
            fam_to_split[f] = "validation"
        for f in fams[n_train + n_val :]:
            fam_to_split[f] = "test"
    return {w["program_id"]: fam_to_split[w["family"]] for w in workloads}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=PROJECT_ROOT / "results/modal-kb-a100")
    p.add_argument("--assignments", type=Path, default=PROJECT_ROOT / "data/kernelbench-splits/assignments.csv")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/modal-a100-graphs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    fam_meta = {}
    with args.assignments.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fam_meta[r["id"]] = {
                "family": r["family"],
                "level": int(r["level"]),
                "symbol": r["symbol"],
                "batch_scale": float(r["batch_scale"]),
            }

    # 1. Load all passing trials across all shards
    prog_dirs: dict[str, Path] = {}
    prog_trials: dict[str, list[dict]] = {}
    for tpath in sorted(args.results.rglob("trials.jsonl")):
        if "preflight" in tpath.parts:
            continue
        pid = tpath.parent.name
        if pid not in fam_meta:
            continue
        rows = []
        for line in tpath.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "passed" and r.get("per_kernel_triton_timings_performed"):
                rows.append(r)
        if rows:
            prog_dirs[pid] = tpath.parent
            prog_trials[pid] = rows

    workloads_meta = [
        {"program_id": pid, **fam_meta[pid], "num_configs": len(prog_trials[pid])}
        for pid in sorted(prog_trials)
    ]
    new_split = resplit_80_10_10(workloads_meta, seed=args.seed)

    # 2. Extract kernel graphs & config-level tabular features
    kernels_store: dict[str, dict] = {}
    configs_out: list[dict] = []

    for w in workloads_meta:
        pid = w["program_id"]
        pdir = prog_dirs[pid]
        sp = new_split[pid]
        trials = prog_trials[pid]

        # Pre-fusion nodes are identical for every config of the same program; load once from first IR file.
        first_ir_path = pdir / trials[0]["ir_file"]
        first_ir = json.loads(gzip.open(first_ir_path, "rt").read())
        pre_nodes = first_ir.get("pre_fusion_nodes") or []
        pre_by_name = {}
        for pn in pre_nodes:
            for m in pn.get("members") or []:
                pre_by_name[m] = pn

        base_row = next((r for r in trials if r.get("policy") == "baseline"), None)
        base_triton_ms = base_row["triton_total_ms"] if base_row else None
        base_latency_ms = base_row["latency_ms"] if base_row else None

        for r in trials:
            dks = r.get("defined_kernels") or []
            kernel_ids = []
            tot_read = tot_write = tot_internal = tot_numel = tot_red = tot_int_edges = 0
            group_sizes = []
            for dk in dks:
                nnames = dk.get("node_names") or []
                src_sha = dk["source_sha256"]
                kid = f"{pid}::{src_sha[:16]}::{','.join(nnames)}"
                if kid not in kernels_store:
                    graph, ksum = build_kernel_graph(nnames, pre_by_name)
                    kernels_store[kid] = {
                        "kernel_id": kid,
                        "source_sha256": src_sha,
                        "graph": graph,
                        "summary": ksum,
                    }
                ksum = kernels_store[kid]["summary"]
                kernel_ids.append(kid)
                tot_read += ksum["read_bytes"]
                tot_write += ksum["write_bytes"]
                tot_internal += ksum["internal_bytes"]
                tot_numel += ksum["numel"]
                tot_red += ksum["num_reductions"]
                tot_int_edges += ksum["num_internal_edges"]
                group_sizes.append(ksum["num_nodes"])

            triton_ms = float(r["triton_total_ms"])
            lat_ms = float(r["latency_ms"])
            tab = {
                "num_triton_launches": len(kernel_ids),
                "num_unique_triton_kernels": len({kernels_store[k]["source_sha256"] for k in kernel_ids}),
                "log_read_bytes": math.log1p(tot_read),
                "log_write_bytes": math.log1p(tot_write),
                "log_total_bytes": math.log1p(tot_read + tot_write),
                "log_internal_bytes": math.log1p(tot_internal),
                "log_numel": math.log1p(tot_numel),
                "num_reductions": tot_red,
                "num_internal_edges": tot_int_edges,
                "max_group_size": max(group_sizes) if group_sizes else 0,
                "mean_group_size": (sum(group_sizes) / len(group_sizes)) if group_sizes else 0.0,
                "total_bytes_raw": tot_read + tot_write,
                "total_numel_raw": tot_numel,
            }
            configs_out.append({
                "program_id": pid,
                "family": w["family"],
                "level": w["level"],
                "batch_scale": w["batch_scale"],
                "split": sp,
                "configuration_id": r["configuration_id"],
                "policy": r.get("policy"),
                "triton_total_ms": triton_ms,
                "extern_total_ms": float(r.get("extern_total_ms", 0.0)),
                "latency_ms": lat_ms,
                "triton_launch_count": float(r.get("triton_launch_count", len(kernel_ids))),
                "triton_speedup_vs_baseline": (base_triton_ms / triton_ms) if (base_triton_ms and triton_ms > 0) else None,
                "whole_speedup_vs_baseline": (base_latency_ms / lat_ms) if (base_latency_ms and lat_ms > 0) else None,
                "kernel_ids": kernel_ids,
                "tabular": tab,
            })

    # 3. Save compact dataset + split summary
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / "dataset.json.gz", "wt", encoding="utf-8") as f:
        json.dump({
            "node_feat_dim": 4 + 6 + 12 + 6 + len(OP_VOCAB),
            "edge_feat_dim": 4,
            "op_vocab": OP_VOCAB,
            "kernels": kernels_store,
            "configs": configs_out,
        }, f)

    (args.out / "splits.json").write_text(json.dumps(new_split, indent=2) + "\n", encoding="utf-8")

    # 4. Print clean split distribution + beat torch.compile stats
    pct = lambda v, q: sorted(v)[min(len(v)-1, int(q*(len(v)-1)))] if v else float("nan")
    by_sp_progs = defaultdict(list)
    by_sp_cfgs = defaultdict(list)
    by_sp_srcs = defaultdict(set)
    for c in configs_out:
        sp = c["split"]
        by_sp_cfgs[sp].append(c)
        for kid in c["kernel_ids"]:
            by_sp_srcs[sp].add(kernels_store[kid]["source_sha256"])

    by_prog_cfgs = defaultdict(list)
    for c in configs_out:
        by_prog_cfgs[c["program_id"]].append(c)
    for pid, cfgs in by_prog_cfgs.items():
        by_sp_progs[new_split[pid]].append((pid, cfgs))

    summary_report = {}
    print("=== CLEAN 80/10/10 FAMILY-GROUPED DATASET SUMMARY ===")
    for sp in ("train", "validation", "test"):
        progs = by_sp_progs[sp]
        multi = [(pid, cfgs) for pid, cfgs in progs if len(cfgs) >= 2]
        fams = {fam_meta[pid]["family"] for pid, _ in progs}
        l3_fams = sorted({fam_meta[pid]["family"] for pid, _ in progs if fam_meta[pid]["level"] == 3})
        tr_sps, whole_sps, spreads = [], [], []
        for pid, cfgs in multi:
            best_tr = min(cfgs, key=lambda x: x["triton_total_ms"])
            worst_tr = max(cfgs, key=lambda x: x["triton_total_ms"])
            best_all = min(cfgs, key=lambda x: x["latency_ms"])
            if best_tr["triton_total_ms"] > 0:
                spreads.append(worst_tr["triton_total_ms"] / best_tr["triton_total_ms"])
            if best_tr["triton_speedup_vs_baseline"]:
                tr_sps.append(best_tr["triton_speedup_vs_baseline"])
            if best_all["whole_speedup_vs_baseline"]:
                whole_sps.append(best_all["whole_speedup_vs_baseline"])

        unseen = len(by_sp_srcs[sp] - by_sp_srcs["train"]) if sp != "train" else 0
        gt2 = sum(s > 1.02 for s in tr_sps)
        gt5 = sum(s > 1.05 for s in tr_sps)
        gt10 = sum(s > 1.10 for s in tr_sps)
        wgt2 = sum(s > 1.02 for s in whole_sps)
        wgt5 = sum(s > 1.05 for s in whole_sps)

        print(f"\n[{sp.upper()}]")
        print(f"  Workloads: {len(progs)} (multi-config: {len(multi)}) | Configs: {len(by_sp_cfgs[sp])}")
        print(f"  Families: {len(fams)} total | L3 families ({len(l3_fams)}): {l3_fams}")
        print(f"  Unique Triton kernels: {len(by_sp_srcs[sp])}" + (f" (unseen in train: {unseen}, {100*unseen/max(1,len(by_sp_srcs[sp])):.1f}%)" if sp != "train" else ""))
        if tr_sps:
            print(f"  Triton spread (worst/best):  median={pct(spreads,0.5):.3f}x  p90={pct(spreads,0.9):.3f}x  max={max(spreads):.3f}x")
            print(f"  Beat torch.compile (Triton): >2%: {gt2}/{len(tr_sps)} ({100*gt2/len(tr_sps):.1f}%) | >5%: {gt5}/{len(tr_sps)} ({100*gt5/len(tr_sps):.1f}%) | >10%: {gt10}/{len(tr_sps)} ({100*gt10/len(tr_sps):.1f}%) | max={max(tr_sps):.3f}x")
            print(f"  Beat torch.compile (Whole):  >2%: {wgt2}/{len(whole_sps)} ({100*wgt2/len(whole_sps):.1f}%) | >5%: {wgt5}/{len(whole_sps)} ({100*wgt5/len(whole_sps):.1f}%) | max={max(whole_sps):.3f}x")

        summary_report[sp] = {
            "workloads": len(progs), "multi_config": len(multi), "configs": len(by_sp_cfgs[sp]),
            "families": len(fams), "l3_families": l3_fams,
            "unique_triton_kernels": len(by_sp_srcs[sp]), "unseen_in_train": unseen,
        }

    (args.out / "summary.json").write_text(json.dumps(summary_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved graph dataset to {args.out / 'dataset.json.gz'} ({(args.out / 'dataset.json.gz').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
