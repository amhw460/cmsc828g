#!/usr/bin/env python3
"""Build leak-free pre-fusion kernel graphs and tabular features from collected fusion runs.

Zero post-codegen leakage:
  - Node and edge features come exclusively from `pre_fusion_nodes` captured before
    Scheduler.fuse_nodes() merges or Triton codegen runs.
  - Kernel deduplication keys use canonical pre-fusion graph signatures (never Triton
    `source_sha256` or wrapper names).
  - Saved splits from `assignments.csv` are respected by default (`--split-mode use_saved`),
    preserving canonical family splits and locked overlap derivatives.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OP_VOCAB = [
    "add", "sub", "mul", "div", "exp", "log", "sqrt", "rsqrt",
    "relu", "tanh", "sigmoid", "gelu", "erf", "max", "min", "sum", "mean",
    "softmax", "pool", "norm", "clamp", "pow", "reciprocal", "where", "cat",
]

# Precompiled word-boundary patterns for origins fallback (eliminates substring false positives
# like "add" matching "padding", "max" matching "softmax", "cat" matching "scatter").
_OP_WORD_PATTERNS = {op: re.compile(rf"(?<![a-z0-9]){re.escape(op)}(?![a-z0-9])") for op in OP_VOCAB}
_IR_OP_CALL_RE = re.compile(r"\bops\.([a-zA-Z0-9_]+)\(")
_ITERATION_RE = re.compile(r"\.group\.iteration\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")
_REDUCTION_OP_RE = re.compile(r"\bops\.reduction\(")
_SIMPLE_INDEX_RE = re.compile(r"^c(\d+)$")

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


def parse_iteration_space(loop_ir: str, fallback_numel: int) -> tuple[int, int]:
    """Extract (pointwise_iter, reduction_iter) from TorchInductor loop_ir."""
    m = _ITERATION_RE.search(loop_ir)
    if m:
        return max(1, int(m.group(1))), max(1, int(m.group(2)))
    return max(1, fallback_numel), 1


def is_broadcast_or_strided_dep(dep: dict, node_numel: int) -> tuple[bool, bool]:
    """Classify a MemoryDep index expression as broadcast and/or strided without brittle heuristics."""
    idx = str(dep.get("index", "")).strip()
    if not idx or "built-in" in idx:
        return False, False
    sz = dep.get("size") or []
    # Arithmetic expression in index (e.g. "4*c0 + c1", "c0 // 2", "c0 % 8") -> strided / non-unit.
    if any(tok in idx for tok in ("*", "+", "-", "//", "%", "ModularIndexing", "FloorDiv")):
        return False, True
    # Pure symbol cK: if K > 0 or tensor has multiple dims and only 1 symbol indexes it, it's a broadcast.
    m = _SIMPLE_INDEX_RE.match(idx)
    if m:
        sym_idx = int(m.group(1))
        if sym_idx > 0 or (len(sz) > 1 and prod_int(sz) > node_numel):
            return True, False
        return False, False
    if idx == "0":
        return True, False
    return False, True


def estimate_dep_bytes(
    dep: dict,
    fallback_numel: int,
    fallback_elem_bytes: int,
    buf_elem_bytes: dict[str, int],
) -> int:
    """Estimate bytes transferred by a single MemoryDep, accounting for buffer dtype and broadcast indexing."""
    buf = dep.get("buffer", "")
    eb = buf_elem_bytes.get(buf, fallback_elem_bytes)
    sz = [safe_int(x) for x in (dep.get("size") or [])]
    if not sz:
        return fallback_numel * eb
    idx = str(dep.get("index", "")).strip()
    m = _SIMPLE_INDEX_RE.match(idx)
    if m and len(sz) > 1:
        # MemoryDep(index=cK, size=(d0, d1, ...)) only indexes dimension K (other dims are broadcast).
        k = int(m.group(1))
        if 0 <= k < len(sz):
            return sz[k] * eb
    if idx == "0":
        return eb
    return prod_int(sz) * eb


def extract_op_presence(loop_ir: str, origins: list[str]) -> list[float]:
    """Extract exact op presence from `ops.<name>(` in loop_ir plus word-boundary origin matching."""
    ir_ops = {name.lower() for name in _IR_OP_CALL_RE.findall(loop_ir)}
    # Strip trailing numeric suffixes from FX origin names (e.g. "add_1" -> "add", "mul_2" -> "mul").
    norm_origins = " ".join(re.sub(r"_\d+$", "", str(o).lower()) for o in origins)
    out = []
    for op in OP_VOCAB:
        hit = (op in ir_ops) or bool(_OP_WORD_PATTERNS[op].search(norm_origins))
        out.append(1.0 if hit else 0.0)
    return out


def parse_node_features(
    node: dict,
    buf_elem_bytes: dict[str, int] | None = None,
) -> tuple[list[float], dict]:
    """Turn one pre-fusion SchedulerNode dict into a fixed-size numeric feature vector."""
    buf_elem_bytes = buf_elem_bytes or {}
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

    loop_ir = node.get("loop_ir") or ""
    iter_y, iter_r = parse_iteration_space(loop_ir, numel)
    is_reduction = 1.0 if (_REDUCTION_OP_RE.search(loop_ir) or iter_r > 1) else 0.0

    reads = node.get("reads") or []
    writes = node.get("writes") or []

    # Deduplicate reads by buffer (sum distinct reads; cap broadcast dims via estimate_dep_bytes).
    read_bytes = sum(estimate_dep_bytes(d, numel, elem_bytes, buf_elem_bytes) for d in reads)

    # Fix reduction write overcounting: TorchInductor emits two MemoryDeps for a reduction write
    # (one with the full (Y, R) scratch iteration space, one with the actual Y output size).
    # Deduplicate writes by buffer name and take the minimum byte size per written buffer.
    write_by_buf: dict[str, int] = {}
    for d in writes:
        buf = d.get("buffer") or ""
        b = estimate_dep_bytes(d, numel, elem_bytes, buf_elem_bytes)
        if buf not in write_by_buf or b < write_by_buf[buf]:
            write_by_buf[buf] = b
    write_bytes = sum(write_by_buf.values())

    has_broadcast = 0.0
    has_strided = 0.0
    for d in reads:
        bcast, strided = is_broadcast_or_strided_dep(d, numel)
        if bcast:
            has_broadcast = 1.0
        if strided:
            has_strided = 1.0

    # Kind one-hot (4)
    kind_vec = [
        1.0 if kind == "SchedulerNode" else 0.0,
        1.0 if "Extern" in kind else 0.0,
        1.0 if "Nop" in kind else 0.0,
        1.0 if kind != "SchedulerNode" and "Extern" not in kind and "Nop" not in kind else 0.0,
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

    # Exact IR op calls + word-boundary FX origins (len(OP_VOCAB) = 25)
    origins_all = [o for comp in comps for o in (comp.get("origins") or [])]
    op_vec = extract_op_presence(loop_ir, origins_all)

    # Scalar features (14): includes exact pointwise + reduction iteration sizes from loop_ir
    scalars = [
        is_reduction,
        math.log1p(numel),
        math.log1p(iter_y),
        math.log1p(iter_r),
        math.log1p(elem_bytes),
        math.log1p(read_bytes),
        math.log1p(write_bytes),
        math.log1p(len(reads)),
        math.log1p(len(write_by_buf)),
        float(rank),
        is_contig,
        has_broadcast,
        has_strided,
        math.log1p(len(comps)),
    ]
    feat = kind_vec + dtype_vec + scalars + padded_shape + op_vec
    meta = {
        "numel": numel,
        "iter_y": iter_y,
        "iter_r": iter_r,
        "elem_bytes": elem_bytes,
        "read_bytes": read_bytes,
        "write_bytes": write_bytes,
        "write_by_buf": write_by_buf,
        "is_reduction": int(is_reduction),
        "reads": reads,
        "writes": writes,
    }
    return feat, meta


def canonical_kernel_signature(graph: dict) -> str:
    """Deterministic pre-fusion hash of a kernel graph (zero post-codegen leakage)."""
    payload = {
        "x": [[round(v, 5) for v in row] for row in graph["x"]],
        "edge_index": graph["edge_index"],
        "edge_attr": [[round(v, 5) for v in row] for row in graph["edge_attr"]],
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def build_buffer_dtype_map(pre_nodes: list[dict]) -> dict[str, int]:
    """Build program-wide buffer -> element_bytes map from all pre-fusion nodes."""
    buf_bytes: dict[str, int] = {}
    for pn in pre_nodes:
        comps = pn.get("components") or [{}]
        eb = DTYPE_BYTES.get(comps[0].get("dtype", "torch.float32"), 4)
        for m in pn.get("members") or []:
            buf_bytes[m] = eb
        for w in pn.get("writes") or []:
            b = w.get("buffer")
            if b:
                buf_bytes[b] = eb
    return buf_bytes


def build_kernel_graph(
    node_names: list[str],
    pre_by_name: dict[str, dict],
    buf_elem_bytes: dict[str, int] | None = None,
) -> tuple[dict, dict]:
    """Construct a node/edge graph for one fused Triton kernel from its pre-fusion child nodes."""
    buf_elem_bytes = buf_elem_bytes or {}
    ordered = []
    seen = set()
    for n in node_names:
        if n in pre_by_name and n not in seen:
            ordered.append(n)
            seen.add(n)

    feat_dim = 4 + 6 + 14 + 6 + len(OP_VOCAB)
    if not ordered:
        dummy_x = [0.0] * feat_dim
        return {"x": [dummy_x], "edge_index": [[], []], "edge_attr": []}, {
            "num_nodes": 0, "read_bytes": 0, "write_bytes": 0,
            "internal_bytes": 0, "numel": 0, "num_reductions": 0, "num_internal_edges": 0,
        }

    x_list = []
    metas = []
    writer_of: dict[str, int] = {}
    for idx, name in enumerate(ordered):
        feat, meta = parse_node_features(pre_by_name[name], buf_elem_bytes=buf_elem_bytes)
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

    # Buffers read by a later node inside the same kernel stay in registers/SRAM (avoiding HBM round-trip).
    internally_consumed_bufs = set()
    for v, meta in enumerate(metas):
        for r in meta["reads"]:
            b = r.get("buffer")
            eb = estimate_dep_bytes(r, meta["numel"], meta["elem_bytes"], buf_elem_bytes)
            if b in writer_of and writer_of[b] != v:
                u = writer_of[b]
                internally_consumed_bufs.add(b)
                internal_bytes += eb
                internal_edges += 1
                bcast, strided = is_broadcast_or_strided_dep(r, meta["numel"])
                non_contig = 1.0 if (bcast or strided) else 0.0
                src_edges.extend([u, v])
                dst_edges.extend([v, u])
                edge_attrs.append([1.0, 0.0, math.log1p(eb), non_contig])
                edge_attrs.append([0.0, 1.0, math.log1p(eb), non_contig])
            else:
                external_read_bytes += eb

    for meta in metas:
        for b, eb in meta["write_by_buf"].items():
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
    """Re-split passing workloads 80/10/10 grouped by family and stratified by source/level."""
    rng = random.Random(seed)
    fam_to_split: dict[str, str] = {}
    strata = sorted({(w.get("source_group", ""), w["level"]) for w in workloads})
    for sg, level in strata:
        fams = sorted({
            w["family"] for w in workloads
            if w.get("source_group", "") == sg and w["level"] == level and w["family"] not in fam_to_split
        })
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


def load_assignments(path: Path) -> dict[str, dict]:
    fam_meta: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fam_meta[r["id"]] = {
                "split": r.get("split", ""),
                "family": r["family"],
                "level": int(r["level"]),
                "symbol": r["symbol"],
                "batch_scale": float(r["batch_scale"]),
                "source_group": r.get("source_group", f"kb_l{r['level']}"),
                "is_overlap_variant": str(r.get("is_overlap_variant", "False")).lower() == "true",
                "overlaps_with": r.get("overlaps_with", ""),
                "overlap_degree": r.get("overlap_degree", "unique"),
            }
    return fam_meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=PROJECT_ROOT / "results/modal-kb-a100")
    p.add_argument("--assignments", type=Path, default=PROJECT_ROOT / "data/unified-splits/assignments.csv")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/modal-a100-graphs")
    p.add_argument(
        "--split-mode",
        choices=("use_saved", "resplit"),
        default="use_saved",
        help="use_saved: preserve splits from assignments.csv; resplit: re-split passing families 80/10/10",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    fam_meta = load_assignments(args.assignments)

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
    if not workloads_meta:
        raise RuntimeError(f"No passing profiled workloads matched between {args.results} and {args.assignments}")

    if args.split_mode == "use_saved":
        missing_sp = [w["program_id"] for w in workloads_meta if w["split"] not in ("train", "validation", "test")]
        if missing_sp:
            raise ValueError(f"Missing saved split for {len(missing_sp)} workloads (e.g. {missing_sp[:3]}); use --split-mode resplit")
        split_map = {w["program_id"]: w["split"] for w in workloads_meta}
    else:
        split_map = resplit_80_10_10(workloads_meta, seed=args.seed)

    # 2. Extract pre-fusion kernel graphs & zero-leakage config-level tabular features
    kernels_store: dict[str, dict] = {}
    configs_out: list[dict] = []

    for w in workloads_meta:
        pid = w["program_id"]
        pdir = prog_dirs[pid]
        sp = split_map[pid]
        trials = prog_trials[pid]

        # Pre-fusion nodes are identical for every config of the same program; load once from first IR file.
        first_ir_path = pdir / trials[0]["ir_file"]
        first_ir = json.loads(gzip.open(first_ir_path, "rt").read())
        pre_nodes = first_ir.get("pre_fusion_nodes") or []
        buf_elem_bytes = build_buffer_dtype_map(pre_nodes)
        pre_by_name = {}
        for pn in pre_nodes:
            for m in pn.get("members") or []:
                pre_by_name[m] = pn

        base_row = next((r for r in trials if r.get("policy") == "baseline"), None)
        base_triton_ms = base_row["triton_total_ms"] if base_row else None
        base_latency_ms = base_row["latency_ms"] if base_row else None

        for r in trials:
            dks = r.get("defined_kernels") or []
            tkt = r.get("triton_kernel_timings") or []
            timings_by_name = {t["name"]: t for t in tkt if t.get("name")}
            kernel_ids = []
            kernel_cupti_ms = []
            kernel_sigs = set()
            tot_read = tot_write = tot_internal = tot_numel = tot_red = tot_int_edges = 0
            group_sizes = []
            for dk in dks:
                nnames = dk.get("node_names") or []
                graph, ksum = build_kernel_graph(nnames, pre_by_name, buf_elem_bytes=buf_elem_bytes)
                sig = canonical_kernel_signature(graph)
                kid = f"{pid}::{sig}"
                if kid not in kernels_store:
                    kernels_store[kid] = {
                        "kernel_id": kid,
                        "graph_sig": sig,
                        "graph": graph,
                        "summary": ksum,
                    }
                ksum = kernels_store[kid]["summary"]
                kernel_ids.append(kid)
                wn = dk.get("wrapper_name")
                t_rec = timings_by_name.get(wn) if wn else None
                kernel_cupti_ms.append(
                    float(t_rec["avg_us"]) / 1000.0 if (t_rec and t_rec.get("avg_us", 0.0) > 0.0) else None
                )
                kernel_sigs.add(sig)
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
                "num_unique_kernel_sigs": len(kernel_sigs),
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
                "source_group": w["source_group"],
                "is_overlap_variant": w["is_overlap_variant"],
                "overlaps_with": w["overlaps_with"],
                "overlap_degree": w["overlap_degree"],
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
                "kernel_cupti_ms": kernel_cupti_ms,
                "tabular": tab,
            })

    # 3. Save compact dataset + split summary
    node_feat_dim = 4 + 6 + 14 + 6 + len(OP_VOCAB)
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / "dataset.json.gz", "wt", encoding="utf-8") as f:
        json.dump({
            "schema": "pre-fusion-kernel-graphs-v2",
            "node_feat_dim": node_feat_dim,
            "edge_feat_dim": 4,
            "op_vocab": OP_VOCAB,
            "kernels": kernels_store,
            "configs": configs_out,
        }, f)

    (args.out / "splits.json").write_text(json.dumps(split_map, indent=2) + "\n", encoding="utf-8")

    # 4. Print split distribution + beat torch.compile stats
    pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * (len(v) - 1)))] if v else float("nan")
    by_sp_progs = defaultdict(list)
    by_sp_cfgs = defaultdict(list)
    by_sp_sigs = defaultdict(set)
    for c in configs_out:
        sp = c["split"]
        by_sp_cfgs[sp].append(c)
        for kid in c["kernel_ids"]:
            by_sp_sigs[sp].add(kernels_store[kid]["graph_sig"])

    by_prog_cfgs = defaultdict(list)
    for c in configs_out:
        by_prog_cfgs[c["program_id"]].append(c)
    for pid, cfgs in by_prog_cfgs.items():
        by_sp_progs[split_map[pid]].append((pid, cfgs))

    summary_report = {}
    print(f"=== DATASET SUMMARY (split_mode={args.split_mode}, node_feat_dim={node_feat_dim}) ===")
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

        unseen = len(by_sp_sigs[sp] - by_sp_sigs["train"]) if sp != "train" else 0
        gt2 = sum(s > 1.02 for s in tr_sps)
        gt5 = sum(s > 1.05 for s in tr_sps)
        gt10 = sum(s > 1.10 for s in tr_sps)
        wgt2 = sum(s > 1.02 for s in whole_sps)
        wgt5 = sum(s > 1.05 for s in whole_sps)

        print(f"\n[{sp.upper()}]")
        print(f"  Workloads: {len(progs)} (multi-config: {len(multi)}) | Configs: {len(by_sp_cfgs[sp])}")
        print(f"  Families: {len(fams)} total | Full-model families ({len(l3_fams)}): {l3_fams}")
        print(f"  Unique kernel graph sigs: {len(by_sp_sigs[sp])}" + (f" (unseen in train: {unseen}, {100*unseen/max(1,len(by_sp_sigs[sp])):.1f}%)" if sp != "train" else ""))
        if tr_sps:
            print(f"  Triton spread (worst/best):  median={pct(spreads,0.5):.3f}x  p90={pct(spreads,0.9):.3f}x  max={max(spreads):.3f}x")
            print(f"  Beat torch.compile (Triton): >2%: {gt2}/{len(tr_sps)} ({100*gt2/len(tr_sps):.1f}%) | >5%: {gt5}/{len(tr_sps)} ({100*gt5/len(tr_sps):.1f}%) | >10%: {gt10}/{len(tr_sps)} ({100*gt10/len(tr_sps):.1f}%) | max={max(tr_sps):.3f}x")
            print(f"  Beat torch.compile (Whole):  >2%: {wgt2}/{len(whole_sps)} ({100*wgt2/len(whole_sps):.1f}%) | >5%: {wgt5}/{len(whole_sps)} ({100*wgt5/len(whole_sps):.1f}%) | max={max(whole_sps):.3f}x")

        summary_report[sp] = {
            "workloads": len(progs), "multi_config": len(multi), "configs": len(by_sp_cfgs[sp]),
            "families": len(fams), "full_model_families": l3_fams,
            "unique_kernel_sigs": len(by_sp_sigs[sp]), "unseen_in_train": unseen,
        }

    (args.out / "summary.json").write_text(json.dumps(summary_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved graph dataset to {args.out / 'dataset.json.gz'} ({(args.out / 'dataset.json.gz').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
