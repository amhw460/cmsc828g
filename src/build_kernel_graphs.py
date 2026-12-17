#!/usr/bin/env python3
"""
Pre-fusion kernel graph builder (raw A100 shard logs -> dataset.json.gz).

Reads collected fusion trials from results/lambda-unified-pt29-bf16-a100/ and
turns every emitted Triton kernel into a directed op graph over its pre-fusion
SchedulerNodes:
  - 55 node features: 4 node-kind one-hot + 6 dtype one-hot + 14 compute/memory
    scalars (numel, y/r iteration space, read/write bytes & counts, rank,
    contiguity, broadcast/strided flags) + 6 log-padded shape dims + 25 op-vocab
    multi-hot flags.
  - 4 edge features (for each intermediate buffer passed in registers/SRAM
    instead of HBM): 2 direction flags (producer->consumer / reverse) +
    log(buffer bytes saved) + 1 non-contiguous (broadcast/strided) flag.

Key design rules:
  - Strictly leak-free: all features come from `pre_fusion_nodes` captured BEFORE
    codegen (no Triton block sizes, num_warps, or post-compile hashes).
  - Preserves family-grouped train/val/test splits from assignments.csv so no
    model architecture family ever straddles splits.
  - Deduplicates identical kernels per program using a canonical hash of their
    pre-fusion graph features and stores per-kernel CUPTI timings when available.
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

# Fixed 25-op vocabulary extracted from Inductor loop_ir + FX origin names
OP_VOCAB = [
    "add", "sub", "mul", "div", "exp", "log", "sqrt", "rsqrt",
    "relu", "tanh", "sigmoid", "gelu", "erf", "max", "min", "sum", "mean",
    "softmax", "pool", "norm", "clamp", "pow", "reciprocal", "where", "cat",
]

# Word-boundary regexes so "add" doesn't match "padding" or "max" doesn't match "softmax"
_OP_WORD_PATTERNS = {op: re.compile(rf"(?<![a-z0-9]){re.escape(op)}(?![a-z0-9])") for op in OP_VOCAB}
_IR_OP_CALL_RE = re.compile(r"\bops\.([a-zA-Z0-9_]+)\(")
_ITERATION_RE = re.compile(r"\.group\.iteration\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")
_REDUCTION_OP_RE = re.compile(r"\bops\.reduction\(")
_SIMPLE_INDEX_RE = re.compile(r"^c(\d+)$")

DTYPE_BYTES = {
    "torch.float32": 4, "torch.float": 4, "torch.float16": 2, "torch.bfloat16": 2,
    "torch.float64": 8, "torch.int64": 8, "torch.int32": 4, "torch.int16": 2,
    "torch.int8": 1, "torch.uint8": 1, "torch.bool": 1,
}


def safe_int(x) -> int:
    """Convert symbolic/string dim sizes to int, defaulting to 1 when unparseable."""
    try:
        return int(x)
    except (TypeError, ValueError):
        return 1


def prod_int(dims) -> int:
    """Product of positive integer dimensions (returns 1 for empty/scalar shapes)."""
    out = 1
    for d in dims or ():
        out *= max(1, safe_int(d))
    return out


def parse_iteration_space(loop_ir: str, fallback_numel: int) -> tuple[int, int]:
    """Parse Inductor's `.group.iteration = (iter_y, iter_r)` tuple from loop_ir."""
    m = _ITERATION_RE.search(loop_ir)
    return (max(1, int(m.group(1))), max(1, int(m.group(2)))) if m else (max(1, fallback_numel), 1)


def is_broadcast_or_strided_dep(dep: dict, node_numel: int) -> tuple[bool, bool]:
    """Classify a MemoryDep's index expression as (is_broadcast, is_strided)."""
    idx = str(dep.get("index", "")).strip()
    if not idx or "built-in" in idx:
        return False, False
    sz = dep.get("size") or []
    if any(tok in idx for tok in ("*", "+", "-", "//", "%", "ModularIndexing", "FloorDiv")):
        return False, True
    m = _SIMPLE_INDEX_RE.match(idx)
    if m:
        sym_idx = int(m.group(1))
        return (True, False) if (sym_idx > 0 or (len(sz) > 1 and prod_int(sz) > node_numel)) else (False, False)
    return (True, False) if idx == "0" else (False, True)


def estimate_dep_bytes(dep: dict, fallback_numel: int, fallback_elem_bytes: int, buf_elem_bytes: dict[str, int]) -> int:
    """
    Estimate HBM bytes moved by one MemoryDep.
    Handles broadcast indexing (e.g., `c1` or scalar `0`) so 1D bias/scale reads
    aren't inflated by the full broadcast iteration space.
    """
    eb = buf_elem_bytes.get(dep.get("buffer", ""), fallback_elem_bytes)
    sz = [safe_int(x) for x in (dep.get("size") or [])]
    if not sz:
        return fallback_numel * eb
    idx = str(dep.get("index", "")).strip()
    m = _SIMPLE_INDEX_RE.match(idx)
    if m and len(sz) > 1:
        k = int(m.group(1))
        if 0 <= k < len(sz):
            return sz[k] * eb
    return eb if idx == "0" else prod_int(sz) * eb


def extract_op_presence(loop_ir: str, origins: list[str]) -> list[float]:
    """Build a 25-dim multi-hot vector indicating which ops from OP_VOCAB appear in this node."""
    ir_ops = {name.lower() for name in _IR_OP_CALL_RE.findall(loop_ir)}
    norm_origins = " ".join(re.sub(r"_\d+$", "", str(o).lower()) for o in origins)
    return [1.0 if (op in ir_ops or bool(_OP_WORD_PATTERNS[op].search(norm_origins))) else 0.0 for op in OP_VOCAB]


def parse_node_features(node: dict, buf_elem_bytes: dict[str, int] | None = None) -> tuple[list[float], dict]:
    """
    Convert one pre-fusion SchedulerNode dict into a 55-dim feature vector plus
    raw byte/numel metadata used when assembling kernel-level roofline stats.

    Feature layout (55 dims total):
      - 4 dims: node kind one-hot (SchedulerNode, Extern, Nop, other)
      - 6 dims: dtype one-hot (fp32, fp16, bf16, int, bool, other)
      - 14 dims: log-scaled numel, iteration space (y, r), elem_bytes, read/write
                 bytes, read/write counts, rank, contiguity, broadcast/strided flags
      - 6 dims: log1p-padded tensor shape (up to 6D)
      - 25 dims: OP_VOCAB multi-hot op presence
    """
    buf_elem_bytes = buf_elem_bytes or {}
    comps = node.get("components") or [{}]
    c0, kind = comps[0], node.get("kind", "")
    dtype = c0.get("dtype", "torch.float32")
    elem_bytes = DTYPE_BYTES.get(dtype, 4)
    size_list = [safe_int(x) for x in (c0.get("size") or [])]
    stride_list = [safe_int(x) for x in (c0.get("stride") or [])]
    numel, rank = (prod_int(size_list) if size_list else 1), len(size_list)
    is_contig = 1.0 if (not stride_list or stride_list[-1] == 1) else 0.0

    loop_ir = node.get("loop_ir") or ""
    iter_y, iter_r = parse_iteration_space(loop_ir, numel)
    is_reduction = 1.0 if (_REDUCTION_OP_RE.search(loop_ir) or iter_r > 1) else 0.0

    reads, writes = node.get("reads") or [], node.get("writes") or []
    read_bytes = sum(estimate_dep_bytes(d, numel, elem_bytes, buf_elem_bytes) for d in reads)

    # Reductions emit two MemoryDeps per write (full scratch + reduced output), so take min bytes per buffer
    write_by_buf: dict[str, int] = {}
    for d in writes:
        buf, b = d.get("buffer") or "", estimate_dep_bytes(d, numel, elem_bytes, buf_elem_bytes)
        if buf not in write_by_buf or b < write_by_buf[buf]:
            write_by_buf[buf] = b
    write_bytes = sum(write_by_buf.values())

    has_broadcast = has_strided = 0.0
    for d in reads:
        bcast, strided = is_broadcast_or_strided_dep(d, numel)
        if bcast:
            has_broadcast = 1.0
        if strided:
            has_strided = 1.0

    kind_vec = [1.0 if kind == "SchedulerNode" else 0.0, 1.0 if "Extern" in kind else 0.0, 1.0 if "Nop" in kind else 0.0, 1.0 if kind != "SchedulerNode" and "Extern" not in kind and "Nop" not in kind else 0.0]
    dtype_vec = [
        1.0 if dtype in ("torch.float32", "torch.float") else 0.0, 1.0 if dtype == "torch.float16" else 0.0,
        1.0 if dtype == "torch.bfloat16" else 0.0, 1.0 if "int" in dtype else 0.0, 1.0 if dtype == "torch.bool" else 0.0,
        1.0 if dtype not in ("torch.float32", "torch.float", "torch.float16", "torch.bfloat16", "torch.bool") and "int" not in dtype else 0.0,
    ]
    padded_shape = [math.log1p(size_list[i]) if i < len(size_list) else 0.0 for i in range(6)]
    op_vec = extract_op_presence(loop_ir, [o for comp in comps for o in (comp.get("origins") or [])])
    scalars = [
        is_reduction, math.log1p(numel), math.log1p(iter_y), math.log1p(iter_r), math.log1p(elem_bytes),
        math.log1p(read_bytes), math.log1p(write_bytes), math.log1p(len(reads)), math.log1p(len(write_by_buf)),
        float(rank), is_contig, has_broadcast, has_strided, math.log1p(len(comps)),
    ]
    feat = kind_vec + dtype_vec + scalars + padded_shape + op_vec
    meta = {
        "numel": numel, "iter_y": iter_y, "iter_r": iter_r, "elem_bytes": elem_bytes,
        "read_bytes": read_bytes, "write_bytes": write_bytes, "write_by_buf": write_by_buf,
        "is_reduction": int(is_reduction), "reads": reads, "writes": writes,
    }
    return feat, meta


def canonical_kernel_signature(graph: dict) -> str:
    """24-char deterministic hash computed purely from pre-fusion node/edge features."""
    payload = {
        "x": [[round(v, 5) for v in row] for row in graph["x"]],
        "edge_index": graph["edge_index"],
        "edge_attr": [[round(v, 5) for v in row] for row in graph["edge_attr"]],
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()[:24]


def build_buffer_dtype_map(pre_nodes: list[dict]) -> dict[str, int]:
    """Map every buffer name in the graph to its element byte width so cross-dtype reads are sized accurately."""
    buf_bytes: dict[str, int] = {}
    for pn in pre_nodes:
        eb = DTYPE_BYTES.get((pn.get("components") or [{}])[0].get("dtype", "torch.float32"), 4)
        for m in pn.get("members") or []:
            buf_bytes[m] = eb
        for w in pn.get("writes") or []:
            if w.get("buffer"):
                buf_bytes[w["buffer"]] = eb
    return buf_bytes


def build_kernel_graph(node_names: list[str], pre_by_name: dict[str, dict], buf_elem_bytes: dict[str, int] | None = None) -> tuple[dict, dict]:
    """
    Assemble one fused Triton kernel's op graph and external HBM byte summary.

    Nodes are the pre-fusion SchedulerNodes fused into this kernel. Edges connect
    producer -> consumer pairs that share an intermediate buffer kept in registers/SRAM
    instead of spilling to HBM (with bidirectional edges and explicit direction flags
    so GINEConv can propagate context both ways). Only reads/writes that cross the
    kernel boundary count toward external `read_bytes` / `write_bytes`.
    """
    buf_elem_bytes = buf_elem_bytes or {}
    ordered, seen = [], set()
    for n in node_names:
        if n in pre_by_name and n not in seen:
            ordered.append(n); seen.add(n)

    feat_dim = 4 + 6 + 14 + 6 + len(OP_VOCAB)
    if not ordered:
        return {"x": [[0.0] * feat_dim], "edge_index": [[], []], "edge_attr": []}, {
            "num_nodes": 0, "read_bytes": 0, "write_bytes": 0, "internal_bytes": 0, "numel": 0, "num_reductions": 0, "num_internal_edges": 0,
        }

    x_list, metas, writer_of = [], [], {}
    for idx, name in enumerate(ordered):
        feat, meta = parse_node_features(pre_by_name[name], buf_elem_bytes=buf_elem_bytes)
        x_list.append(feat); metas.append(meta); writer_of[name] = idx
        for w in meta["writes"]:
            if w.get("buffer"):
                writer_of[w["buffer"]] = idx

    src_edges, dst_edges, edge_attrs = [], [], []
    internal_bytes = internal_edges = external_read_bytes = external_write_bytes = 0
    internally_consumed = set()

    for v, meta in enumerate(metas):
        for r in meta["reads"]:
            b = r.get("buffer")
            eb = estimate_dep_bytes(r, meta["numel"], meta["elem_bytes"], buf_elem_bytes)
            if b in writer_of and writer_of[b] != v:
                # Buffer produced and consumed inside the same fused kernel -> internal edge, no HBM traffic
                u = writer_of[b]
                internally_consumed.add(b)
                internal_bytes += eb; internal_edges += 1
                bcast, strided = is_broadcast_or_strided_dep(r, meta["numel"])
                nc = 1.0 if (bcast or strided) else 0.0
                src_edges.extend([u, v]); dst_edges.extend([v, u])
                edge_attrs.append([1.0, 0.0, math.log1p(eb), nc])
                edge_attrs.append([0.0, 1.0, math.log1p(eb), nc])
            else:
                external_read_bytes += eb

    for meta in metas:
        for b, eb in meta["write_by_buf"].items():
            if b not in internally_consumed:
                external_write_bytes += eb

    summary = {
        "num_nodes": len(ordered), "read_bytes": external_read_bytes, "write_bytes": external_write_bytes,
        "internal_bytes": internal_bytes, "numel": sum(m["numel"] for m in metas),
        "num_reductions": sum(m["is_reduction"] for m in metas), "num_internal_edges": internal_edges,
    }
    return {"x": x_list, "edge_index": [src_edges, dst_edges], "edge_attr": edge_attrs}, summary


def resplit_80_10_10(workloads: list[dict], seed: int = 42) -> dict[str, str]:
    """Stratified 80/10/10 family-grouped split fallback (used only with --split-mode resplit)."""
    rng = random.Random(seed)
    fam_to_split: dict[str, str] = {}
    for sg, level in sorted({(w.get("source_group", ""), w["level"]) for w in workloads}):
        fams = sorted({w["family"] for w in workloads if w.get("source_group", "") == sg and w["level"] == level and w["family"] not in fam_to_split})
        rng.shuffle(fams)
        n = len(fams)
        n_val = n_test = (max(1, round(n * 0.10)) if n >= 3 else 0)
        n_train = n - n_val - n_test
        for f in fams[:n_train]:
            fam_to_split[f] = "train"
        for f in fams[n_train : n_train + n_val]:
            fam_to_split[f] = "validation"
        for f in fams[n_train + n_val :]:
            fam_to_split[f] = "test"
    return {w["program_id"]: fam_to_split[w["family"]] for w in workloads}


def load_assignments(path: Path) -> dict[str, dict]:
    """Load program family, split, batch_scale, source_group, and overlap metadata from assignments.csv."""
    fam_meta: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fam_meta[r["id"]] = {
                "split": r.get("split", ""), "family": r["family"], "level": int(r["level"]),
                "symbol": r["symbol"], "batch_scale": float(r["batch_scale"]),
                "source_group": r.get("source_group", f"kb_l{r['level']}"),
                "is_overlap_variant": str(r.get("is_overlap_variant", "False")).lower() == "true",
                "overlaps_with": r.get("overlaps_with", ""), "overlap_degree": r.get("overlap_degree", "unique"),
            }
    return fam_meta


def main() -> None:
    """CLI entry point: scan all shard trials.jsonl files, build kernel graphs, and write dataset.json.gz."""
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=PROJECT_ROOT / "results/lambda-unified-pt29-bf16-a100")
    p.add_argument("--assignments", type=Path, default=PROJECT_ROOT / "data/unified-splits/assignments.csv")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/unified-pt29-bf16-graphs")
    p.add_argument("--split-mode", choices=("use_saved", "resplit"), default="use_saved")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    fam_meta = load_assignments(args.assignments)
    prog_dirs, prog_trials = {}, {}
    for tpath in sorted(args.results.rglob("trials.jsonl")):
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
            prog_dirs[pid], prog_trials[pid] = tpath.parent, rows

    workloads_meta = [{"program_id": pid, **fam_meta[pid], "num_configs": len(prog_trials[pid])} for pid in sorted(prog_trials)]
    if not workloads_meta:
        raise RuntimeError(f"No passing profiled workloads matched between {args.results} and {args.assignments}")

    if args.split_mode == "use_saved":
        missing_sp = [w["program_id"] for w in workloads_meta if w["split"] not in ("train", "validation", "test")]
        if missing_sp:
            raise ValueError(f"Missing saved split for {len(missing_sp)} workloads (e.g. {missing_sp[:3]}); use --split-mode resplit")
        split_map = {w["program_id"]: w["split"] for w in workloads_meta}
    else:
        split_map = resplit_80_10_10(workloads_meta, seed=args.seed)

    kernels_store, configs_out = {}, []
    for w in workloads_meta:
        pid, pdir, sp, trials = w["program_id"], prog_dirs[w["program_id"]], split_map[w["program_id"]], prog_trials[w["program_id"]]
        # Pre-fusion nodes are identical across all partitions of the same program, so read them once
        pre_nodes = json.loads(gzip.open(pdir / trials[0]["ir_file"], "rt").read()).get("pre_fusion_nodes") or []
        buf_elem_bytes = build_buffer_dtype_map(pre_nodes)
        pre_by_name = {m: pn for pn in pre_nodes for m in (pn.get("members") or [])}

        base_row = next((r for r in trials if r.get("policy") == "baseline"), None)
        base_triton_ms = base_row["triton_total_ms"] if base_row else None
        base_latency_ms = base_row["latency_ms"] if base_row else None

        for r in trials:
            timings_by_name = {t["name"]: t for t in (r.get("triton_kernel_timings") or []) if t.get("name")}
            kernel_ids, kernel_cupti_ms, kernel_sigs, group_sizes = [], [], set(), []
            tot_read = tot_write = tot_internal = tot_numel = tot_red = tot_int_edges = 0
            for dk in r.get("defined_kernels") or []:
                graph, ksum = build_kernel_graph(dk.get("node_names") or [], pre_by_name, buf_elem_bytes=buf_elem_bytes)
                sig = canonical_kernel_signature(graph)
                kid = f"{pid}::{sig}"
                if kid not in kernels_store:
                    kernels_store[kid] = {"kernel_id": kid, "graph_sig": sig, "graph": graph, "summary": ksum}
                ksum = kernels_store[kid]["summary"]
                kernel_ids.append(kid); kernel_sigs.add(sig)
                t_rec = timings_by_name.get(dk.get("wrapper_name")) if dk.get("wrapper_name") else None
                kernel_cupti_ms.append(float(t_rec["avg_us"]) / 1000.0 if (t_rec and t_rec.get("avg_us", 0.0) > 0.0) else None)
                tot_read += ksum["read_bytes"]; tot_write += ksum["write_bytes"]; tot_internal += ksum["internal_bytes"]
                tot_numel += ksum["numel"]; tot_red += ksum["num_reductions"]; tot_int_edges += ksum["num_internal_edges"]
                group_sizes.append(ksum["num_nodes"])

            triton_ms, lat_ms = float(r["triton_total_ms"]), float(r["latency_ms"])
            configs_out.append({
                "program_id": pid, "family": w["family"], "level": w["level"], "source_group": w["source_group"],
                "is_overlap_variant": w["is_overlap_variant"], "overlaps_with": w["overlaps_with"], "overlap_degree": w["overlap_degree"],
                "batch_scale": w["batch_scale"], "split": sp, "configuration_id": r["configuration_id"], "policy": r.get("policy"),
                "triton_total_ms": triton_ms, "extern_total_ms": float(r.get("extern_total_ms", 0.0)), "latency_ms": lat_ms,
                "triton_launch_count": float(r.get("triton_launch_count", len(kernel_ids))),
                "triton_speedup_vs_baseline": (base_triton_ms / triton_ms) if (base_triton_ms and triton_ms > 0) else None,
                "whole_speedup_vs_baseline": (base_latency_ms / lat_ms) if (base_latency_ms and lat_ms > 0) else None,
                "kernel_ids": kernel_ids, "kernel_cupti_ms": kernel_cupti_ms,
                "tabular": {
                    "num_triton_launches": len(kernel_ids), "num_unique_kernel_sigs": len(kernel_sigs),
                    "log_read_bytes": math.log1p(tot_read), "log_write_bytes": math.log1p(tot_write),
                    "log_total_bytes": math.log1p(tot_read + tot_write), "log_internal_bytes": math.log1p(tot_internal),
                    "log_numel": math.log1p(tot_numel), "num_reductions": tot_red, "num_internal_edges": tot_int_edges,
                    "max_group_size": max(group_sizes) if group_sizes else 0,
                    "mean_group_size": (sum(group_sizes) / len(group_sizes)) if group_sizes else 0.0,
                    "total_bytes_raw": tot_read + tot_write, "total_numel_raw": tot_numel,
                },
            })

    node_feat_dim = 4 + 6 + 14 + 6 + len(OP_VOCAB)
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / "dataset.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"schema": "pre-fusion-kernel-graphs-v2", "node_feat_dim": node_feat_dim, "edge_feat_dim": 4, "op_vocab": OP_VOCAB, "kernels": kernels_store, "configs": configs_out}, f)
    (args.out / "splits.json").write_text(json.dumps(split_map, indent=2) + "\n", encoding="utf-8")

    # Print quick split summary so we can sanity check counts and unseen kernel sigs
    by_sp_cfgs, by_sp_sigs, by_prog_cfgs, by_sp_progs = defaultdict(list), defaultdict(set), defaultdict(list), defaultdict(list)
    for c in configs_out:
        by_sp_cfgs[c["split"]].append(c); by_prog_cfgs[c["program_id"]].append(c)
        for kid in c["kernel_ids"]:
            by_sp_sigs[c["split"]].add(kernels_store[kid]["graph_sig"])
    for pid, cfgs in by_prog_cfgs.items():
        by_sp_progs[split_map[pid]].append((pid, cfgs))

    summary_report = {}
    for sp in ("train", "validation", "test"):
        progs = by_sp_progs[sp]
        multi = [(pid, cfgs) for pid, cfgs in progs if len(cfgs) >= 2]
        fams = {fam_meta[pid]["family"] for pid, _ in progs}
        l3_fams = sorted({fam_meta[pid]["family"] for pid, _ in progs if fam_meta[pid]["level"] == 3})
        unseen = len(by_sp_sigs[sp] - by_sp_sigs["train"]) if sp != "train" else 0
        summary_report[sp] = {"workloads": len(progs), "multi_config": len(multi), "configs": len(by_sp_cfgs[sp]), "families": len(fams), "full_model_families": l3_fams, "unique_kernel_sigs": len(by_sp_sigs[sp]), "unseen_in_train": unseen}
        print(f"[{sp.upper()}] workloads={len(progs)} (multi={len(multi)}) configs={len(by_sp_cfgs[sp])} families={len(fams)} unique_sigs={len(by_sp_sigs[sp])}")

    (args.out / "summary.json").write_text(json.dumps(summary_report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out / 'dataset.json.gz'} ({(args.out / 'dataset.json.gz').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
