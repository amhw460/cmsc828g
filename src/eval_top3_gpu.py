#!/usr/bin/env python3
"""Live A100 GPU 5-fold CV benchmark: Stock torch.compile vs. Cached GNN Top-K (+ Stock).

Measures real end-to-end GPU latency (CUDA Graph), per-kernel Triton time (CUPTI),
numerical correctness, and real *cached* compile-time overhead when Triton's disk cache
is cold across different models but shared across Stock + the K GNN-selected candidates
of the same model.

Every workload is scored strictly out-of-fold using the 3-seed GINEConv ListMLE ensemble
trained on the other 4 architecture-family folds (`results/cost-model/checkpoints_5fold/`).

Examples:
    # Local Mac dry-run (verifies 307 workloads + 15 checkpoints, no GPU required):
    python3 src/eval_top3_gpu.py --dry-run

    # Quick ~15 min smoke run on 1x A100 (11 winning families + 8 unseen test families):
    python3 src/eval_top3_gpu.py --top-families-only --num-gpus 1

    # Full 307-workload 5-fold live A100 benchmark across 8x A100 (~20-30 min):
    python3 src/eval_top3_gpu.py --num-gpus 8 --resume

    # Full 307-workload 5-fold live A100 benchmark on 1x A100 (~2-3 hrs):
    python3 src/eval_top3_gpu.py --num-gpus 1 --resume
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import copy
import csv
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Winning families from offline 5-fold CV + the 8 locked unseen test families
TOP_FAMILIES = {
    # Top offline 5-fold whole-model winners (>2%)
    "timm_gernet",
    "timm_tinyvit",
    "timm_efficientvit_m",
    "timm_efficientvit_b",
    "hf_bert",
    "l3_netvlad",
    "ta_conv_tasnet",
    "hf_nystromformer",
    "timm_fastvit",
    "hf_opt",
    "l3_regnet",
    # Locked unseen test families
    "hf_gpt_neox",
    "l3_mlp",
    "l3_resnet",
    "timm_crossvit",
    "timm_efficientformer",
    "timm_ghostnet",
    "timm_hrnet",
    "timm_poolformer",
}


class _SearchComplete(Exception):
    """Internal sentinel to abort compile_fx right after CPU candidate search & GNN scoring."""


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, allow_nan=False) + "\n"
    with path.open("a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _geomean(vals: list[float]) -> float:
    clean = [v for v in vals if v is not None and math.isfinite(v) and v > 0]
    if not clean:
        return 1.0
    return float(math.exp(sum(math.log(v) for v in clean) / len(clean)))


def _load_workloads(
    fivefold_csv: Path,
    manifest_jsonl: Path,
    fold_map_json: Path,
    ckpt_dir: Path,
    top_families_only: bool = False,
    program_ids: list[str] | None = None,
    limit: int | None = None,
) -> list[dict]:
    manifest_by_id: dict[str, dict] = {}
    for line in manifest_jsonl.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            manifest_by_id[row["id"]] = row

    fold_info = json.loads(fold_map_json.read_text())
    family_to_fold: dict[str, int] = fold_info["family_to_fold"]

    selected: list[dict] = []
    with fivefold_csv.open() as f:
        for row in csv.DictReader(f):
            pid = row["program_id"]
            fam = row["family"]
            if top_families_only and fam not in TOP_FAMILIES:
                continue
            if program_ids and pid not in set(program_ids):
                continue
            if pid not in manifest_by_id:
                raise KeyError(f"Program {pid} missing from {manifest_jsonl}")
            if fam not in family_to_fold:
                raise KeyError(f"Family {fam} missing from {fold_map_json}")
            fold = int(family_to_fold[fam])
            ckpts = [
                str((ckpt_dir / f"fold{fold}_gineconv_listmle_seed{s}.pt").resolve())
                for s in (42, 43, 44)
                if (ckpt_dir / f"fold{fold}_gineconv_listmle_seed{s}.pt").exists()
            ]
            if not ckpts:
                raise FileNotFoundError(f"No checkpoints found for fold {fold} in {ckpt_dir}")
            selected.append({
                "program_id": pid,
                "family": fam,
                "source": row["source"],
                "batch_scale": float(row["batch_scale"]),
                "fold": fold,
                "checkpoints": ckpts,
                "manifest_row": manifest_by_id[pid],
            })

    if limit is not None and limit > 0:
        selected = selected[:limit]
    return selected


# ---------------------------------------------------------------------------
# Worker (runs inside an isolated subprocess pinned to 1 GPU + 1 fresh cache)
# ---------------------------------------------------------------------------

def _run_worker(request_path: Path) -> None:
    import torch
    import torch._dynamo
    from torch._inductor import config, metrics, scheduler as sched
    from torch._inductor.compile_fx import compile_fx

    from src.benchmark_fusions import benchmark, profile_kernels
    from src.build_kernel_graphs import build_buffer_dtype_map
    from src.fusion_policy import apply_merge, digest, legal_candidates, members, node_record, partition
    from src.fusion_workload import assert_close, capture_workload, load_workload
    from src.gnn_compiler_pass import GNNEnsembleScorer, _is_fusable_kernel_node

    req = json.loads(request_path.read_text())
    item = req["item"]
    settings = req["settings"]
    corpus = Path(req["corpus"])
    result_path = Path(req["result_path"])

    row = item["manifest_row"]
    pid = item["program_id"]
    prec = row.get("precision", "bf16")
    eff_rtol = max(settings["rtol"], 5e-2) if prec == "bf16" else settings["rtol"]
    eff_atol = max(settings["atol"], 1e-1) if prec == "bf16" else settings["atol"]

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch._dynamo.config.suppress_errors = False
    config.triton.cudagraphs = False
    torch.backends.cudnn.benchmark = False

    record: dict = {
        "program_id": pid,
        "family": item["family"],
        "source": item["source"],
        "batch_scale": item["batch_scale"],
        "fold": item["fold"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "status": "error",
        "timestamp_unix": time.time(),
    }

    t_wall0 = time.perf_counter()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run eval_top3_gpu.py on an NVIDIA GPU.")

        # 1. Load model and capture FX graph + eager reference once
        model, call_args, call_kwargs = load_workload(row, corpus, settings["input_seed"])
        with torch.no_grad():
            gm, inputs, reference = capture_workload(model, call_args, call_kwargs, eff_rtol, eff_atol)
        del model, call_args, call_kwargs
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Compile & benchmark Stock torch.compile (populates Triton disk cache for this model)
        stock_digest_holder: list[str] = []
        stock_num_kernels_holder: list[int] = []
        orig_fuse = sched.Scheduler.fuse_nodes

        def stock_observe_fuse(instance, nodes=None):
            res = orig_fuse(instance, nodes)
            stock_digest_holder.append(digest(partition(res)))
            stock_num_kernels_holder.append(sum(1 for n in res if _is_fusable_kernel_node(n)))
            return res

        t_s0 = time.perf_counter()
        compiled_stock = None
        with torch.no_grad():
            fresh_stock = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
            metrics.reset()
            sched.Scheduler.fuse_nodes = stock_observe_fuse
            try:
                compiled_stock = compile_fx(fresh_stock, inputs, config_patches={"triton.cudagraphs": False})
                out_stock = compiled_stock(*inputs)
                torch.cuda.synchronize()
            finally:
                sched.Scheduler.fuse_nodes = orig_fuse
            stock_compile_s = time.perf_counter() - t_s0
            assert_close(out_stock, reference, eff_rtol, eff_atol)
            del out_stock
            stock_timing = benchmark(
                compiled_stock,
                inputs,
                warmup=settings["warmup"],
                repeats=settings["repeats"],
                iterations=settings["iterations"],
                use_cudagraph=True,
            )
            stock_prof = profile_kernels(compiled_stock, inputs, iterations=max(5, settings["iterations"] // 2))
        del compiled_stock, fresh_stock
        gc.collect()
        torch.cuda.empty_cache()

        stock_latency_ms = float(stock_timing["latency_ms"])
        stock_triton_ms = float(stock_prof.get("triton_total_ms") or 0.0)
        stock_digest = stock_digest_holder[0] if stock_digest_holder else ""
        stock_num_kernels = stock_num_kernels_holder[0] if stock_num_kernels_holder else 0

        # 3. CPU-only candidate search + out-of-fold 3-seed GNN scoring (no codegen)
        scorer = GNNEnsembleScorer([Path(p) for p in item["checkpoints"]])
        search_result: dict = {}

        def snapshot(scheduler_obj, node_list):
            return (
                list(node_list),
                dict(scheduler_obj.name_to_fused_node),
                {n: copy.copy(n.unmet_dependencies) for n in node_list},
            )

        def restore(scheduler_obj, snap):
            orig_nodes, orig_map, orig_unmet = snap
            scheduler_obj.name_to_fused_node.clear()
            scheduler_obj.name_to_fused_node.update(orig_map)
            for n, u in orig_unmet.items():
                n.unmet_dependencies = copy.copy(u)
            return list(orig_nodes)

        def search_only_fuse(instance, nodes=None):
            t_pass0 = time.perf_counter()
            cur_nodes = list(nodes) if nodes is not None else list(instance.nodes)
            init_pairs = legal_candidates(instance, cur_nodes, relaxed=True)
            if not init_pairs:
                search_result["candidates"] = []
                search_result["search_pass_s"] = time.perf_counter() - t_pass0
                raise _SearchComplete()

            pre_nodes = [node_record(n) for n in cur_nodes]
            buf_elem_bytes = build_buffer_dtype_map(pre_nodes)
            pre_by_name = {}
            for pn in pre_nodes:
                for m in pn.get("members") or []:
                    pre_by_name[m] = pn

            clean_snap = snapshot(instance, cur_nodes)
            seen_digests = {stock_digest} if stock_digest else set()
            candidates: list[dict] = []

            def extract_groups(node_list):
                return [list(members(n)) for n in node_list if _is_fusable_kernel_node(n)]

            # Candidate: unfused (0 merges)
            unfused_nodes = restore(instance, clean_snap)
            unfused_dig = digest(partition(unfused_nodes))
            if unfused_dig not in seen_digests:
                seen_digests.add(unfused_dig)
                candidates.append({
                    "policy": "unfused",
                    "trace": [],
                    "groups": extract_groups(unfused_nodes),
                    "digest": unfused_dig,
                })

            # Randomized legal rollouts (time-capped so huge graphs never stall)
            t_gen0 = time.perf_counter()
            rng = random.Random(settings["seed"] + (hash(pid) & 0xFFFFFFFF))
            fusable_count = sum(1 for n in cur_nodes if _is_fusable_kernel_node(n))
            max_cands = int(settings["num_candidates"])
            max_search_s = float(settings["max_search_seconds"])
            for attempt in range(max_cands * 2):
                if len(candidates) >= max_cands:
                    break
                if (time.perf_counter() - t_gen0) >= max_search_s:
                    break
                roll_nodes = restore(instance, clean_snap)
                budget = rng.randint(1, max(1, fusable_count))
                trace = []
                for _ in range(budget):
                    pairs = legal_candidates(instance, roll_nodes, relaxed=True)
                    if not pairs:
                        break
                    pair = rng.choice(pairs)
                    trace.append((members(pair[0]), members(pair[1])))
                    roll_nodes = apply_merge(instance, roll_nodes, pair, fused_class=sched.FusedSchedulerNode)
                dig = digest(partition(roll_nodes))
                if dig not in seen_digests:
                    seen_digests.add(dig)
                    candidates.append({
                        "policy": f"rollout_{attempt}",
                        "trace": trace,
                        "groups": extract_groups(roll_nodes),
                        "digest": dig,
                    })

            if not candidates:
                search_result["candidates"] = []
                search_result["search_pass_s"] = time.perf_counter() - t_pass0
                raise _SearchComplete()

            ens_ms, _, score_info = scorer.score_partitions(
                [c["groups"] for c in candidates],
                pre_by_name=pre_by_name,
                buf_elem_bytes=buf_elem_bytes,
            )
            order = np.argsort(ens_ms)
            top_k = int(settings["top_k"])
            picked = []
            for rank_i, idx in enumerate(order[:top_k]):
                c = candidates[int(idx)]
                picked.append({
                    "rank": rank_i + 1,
                    "policy": c["policy"],
                    "trace": c["trace"],
                    "pred_ms": float(ens_ms[int(idx)]),
                    "num_kernels": len(c["groups"]),
                    "digest": c["digest"],
                })
            search_result["candidates"] = picked
            search_result["num_unique_candidates"] = len(candidates)
            search_result["gnn_infer_ms"] = float(score_info["infer_ms"])
            search_result["featurize_ms"] = float(score_info["featurize_ms"])
            search_result["search_pass_s"] = time.perf_counter() - t_pass0
            raise _SearchComplete()

        with torch.no_grad():
            fresh_search = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
            sched.Scheduler.fuse_nodes = search_only_fuse
            try:
                compile_fx(
                    fresh_search,
                    inputs,
                    config_patches={"triton.cudagraphs": False, "aggressive_fusion": True, "max_fusion_size": 256},
                )
            except _SearchComplete:
                pass
            finally:
                sched.Scheduler.fuse_nodes = orig_fuse
        del fresh_search
        gc.collect()

        top_candidates = search_result.get("candidates", [])
        search_pass_s = float(search_result.get("search_pass_s", 0.0))

        # 4. Compile & benchmark each of the Top-K GNN candidates using the WARM Triton cache
        cand_results: list[dict] = []
        best_latency_ms = stock_latency_ms
        best_triton_ms = stock_triton_ms
        best_policy = "stock"
        total_cand_compile_s = 0.0

        for cand in top_candidates:
            trace = cand["trace"]

            def replay_fuse(instance, nodes=None, _trace=trace):
                cur = list(nodes) if nodes is not None else list(instance.nodes)
                for m0, m1 in _trace:
                    by_m = {members(n): n for n in cur}
                    pair = (by_m[m0], by_m[m1])
                    cur = apply_merge(instance, cur, pair, fused_class=sched.FusedSchedulerNode)
                return cur

            c_rec = {
                "rank": cand["rank"],
                "policy": cand["policy"],
                "pred_ms": cand["pred_ms"],
                "num_kernels": cand["num_kernels"],
                "status": "error",
            }
            t_c0 = time.perf_counter()
            compiled_c = None
            try:
                with torch.no_grad():
                    fresh_c = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
                    metrics.reset()
                    sched.Scheduler.fuse_nodes = replay_fuse
                    try:
                        compiled_c = compile_fx(
                            fresh_c,
                            inputs,
                            config_patches={
                                "triton.cudagraphs": False,
                                "aggressive_fusion": True,
                                "max_fusion_size": 256,
                            },
                        )
                        out_c = compiled_c(*inputs)
                        torch.cuda.synchronize()
                    finally:
                        sched.Scheduler.fuse_nodes = orig_fuse
                    c_compile_s = time.perf_counter() - t_c0
                    total_cand_compile_s += c_compile_s
                    assert_close(out_c, reference, eff_rtol, eff_atol)
                    del out_c
                    c_timing = benchmark(
                        compiled_c,
                        inputs,
                        warmup=settings["warmup"],
                        repeats=settings["repeats"],
                        iterations=settings["iterations"],
                        use_cudagraph=True,
                    )
                    c_prof = profile_kernels(compiled_c, inputs, iterations=max(5, settings["iterations"] // 2))
                c_lat = float(c_timing["latency_ms"])
                c_trit = float(c_prof.get("triton_total_ms") or 0.0)
                c_rec.update({
                    "status": "passed",
                    "compile_s": c_compile_s,
                    "latency_ms": c_lat,
                    "triton_total_ms": c_trit,
                    "whole_speedup_vs_stock": stock_latency_ms / c_lat if c_lat > 0 else 1.0,
                    "triton_speedup_vs_stock": stock_triton_ms / c_trit if (stock_triton_ms > 0 and c_trit > 0) else 1.0,
                })
                if c_lat < best_latency_ms:
                    best_latency_ms = c_lat
                    best_triton_ms = c_trit
                    best_policy = cand["policy"]
            except Exception as exc:
                c_rec["compile_s"] = time.perf_counter() - t_c0
                total_cand_compile_s += c_rec["compile_s"]
                c_rec["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                del compiled_c
                gc.collect()
                torch.cuda.empty_cache()
            cand_results.append(c_rec)

        top3_compile_s = stock_compile_s + search_pass_s + total_cand_compile_s
        record.update({
            "status": "passed",
            "stock_latency_ms": stock_latency_ms,
            "stock_triton_ms": stock_triton_ms,
            "stock_num_kernels": stock_num_kernels,
            "stock_compile_s": stock_compile_s,
            "search_pass_s": search_pass_s,
            "gnn_infer_ms": float(search_result.get("gnn_infer_ms", 0.0)),
            "num_unique_candidates": int(search_result.get("num_unique_candidates", 0)),
            "num_compiled_candidates": len(cand_results),
            "cand_compile_s": total_cand_compile_s,
            "top3_total_compile_s": top3_compile_s,
            "compile_time_ratio": top3_compile_s / max(stock_compile_s, 1e-6),
            "best_latency_ms": best_latency_ms,
            "best_triton_ms": best_triton_ms,
            "best_policy": best_policy,
            "whole_speedup": stock_latency_ms / best_latency_ms if best_latency_ms > 0 else 1.0,
            "triton_speedup": (
                stock_triton_ms / best_triton_ms
                if (stock_triton_ms > 0 and best_triton_ms > 0)
                else 1.0
            ),
            "candidates": cand_results,
            "wall_s": time.perf_counter() - t_wall0,
        })
    except Exception as exc:
        record.update({
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "wall_s": time.perf_counter() - t_wall0,
        })

    _atomic_json(result_path, record)


# ---------------------------------------------------------------------------
# Coordinator (parallel across --num-gpus GPUs, isolated cache per workload)
# ---------------------------------------------------------------------------

def _run_one_workload_subprocess(
    item: dict,
    gpu_id: int,
    out_dir: Path,
    corpus: Path,
    settings: dict,
    timeout_s: float,
) -> dict:
    pid = item["program_id"]
    work_dir = out_dir / "work" / pid
    work_dir.mkdir(parents=True, exist_ok=True)
    req_path = work_dir / "request.json"
    res_path = work_dir / "result.json"
    log_path = out_dir / "logs" / f"{pid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    _atomic_json(req_path, {
        "item": item,
        "corpus": str(corpus),
        "settings": settings,
        "result_path": str(res_path),
    })

    # Fresh per-workload cache dir: cold between models, shared across Stock + Top-K of THIS model
    cache_root = Path(tempfile.mkdtemp(prefix=f"gnn_top3_{pid[:24]}_"))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env.setdefault("OMP_NUM_THREADS", "4")

    t0 = time.perf_counter()
    try:
        with log_path.open("w") as logf:
            proc = subprocess.Popen(
                [sys.executable, __file__, "--worker", str(req_path)],
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                return {
                    "program_id": pid,
                    "family": item["family"],
                    "source": item["source"],
                    "batch_scale": item["batch_scale"],
                    "fold": item["fold"],
                    "status": "timeout",
                    "wall_s": time.perf_counter() - t0,
                }
        if res_path.exists():
            return json.loads(res_path.read_text())
        return {
            "program_id": pid,
            "family": item["family"],
            "source": item["source"],
            "batch_scale": item["batch_scale"],
            "fold": item["fold"],
            "status": f"crash_exit_{proc.returncode}",
            "wall_s": time.perf_counter() - t0,
        }
    finally:
        shutil.rmtree(cache_root, ignore_errors=True)


def _summarize(results: list[dict], out_dir: Path) -> None:
    passed = [r for r in results if r.get("status") == "passed"]
    csv_path = out_dir / "summary.csv"
    fields = [
        "program_id", "family", "source", "batch_scale", "fold", "status",
        "stock_latency_ms", "best_latency_ms", "whole_speedup",
        "stock_triton_ms", "best_triton_ms", "triton_speedup",
        "stock_compile_s", "search_pass_s", "cand_compile_s",
        "top3_total_compile_s", "compile_time_ratio",
        "num_unique_candidates", "num_compiled_candidates", "best_policy", "wall_s",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(results, key=lambda x: x["program_id"]):
            w.writerow({k: r.get(k) for k in fields})

    if not passed:
        print("No passed workloads to summarize.")
        return

    whole_sp = [r["whole_speedup"] for r in passed]
    trit_sp = [r["triton_speedup"] for r in passed]
    ratios = [r["compile_time_ratio"] for r in passed]
    stock_cs = [r["stock_compile_s"] for r in passed]
    top3_cs = [r["top3_total_compile_s"] for r in passed]
    wins_2pct = [r for r in passed if r["whole_speedup"] >= 1.02]
    regr_2pct = [r for r in passed if r["whole_speedup"] <= 0.98]

    print("\n" + "=" * 78)
    print(f"LIVE GPU 5-FOLD CV SUMMARY  (passed={len(passed)}/{len(results)})")
    print("=" * 78)
    print(f"Whole-model geomean speedup : {_geomean(whole_sp):.4f}x  (wins >2%: {len(wins_2pct)}, regr >2%: {len(regr_2pct)})")
    print(f"Triton-only geomean speedup : {_geomean(trit_sp):.4f}x")
    print(f"Stock compile time (s)      : median {np.median(stock_cs):.2f}s | mean {np.mean(stock_cs):.2f}s")
    print(f"Cached Top-3 compile (s)    : median {np.median(top3_cs):.2f}s | mean {np.mean(top3_cs):.2f}s")
    print(f"Cached compile ratio        : median {np.median(ratios):.2f}x | mean {np.mean(ratios):.2f}x")

    by_src: dict[str, list[dict]] = {}
    for r in passed:
        by_src.setdefault(r["source"], []).append(r)
    print("\nBy source:")
    for src in sorted(by_src):
        rs = by_src[src]
        w2 = sum(1 for r in rs if r["whole_speedup"] >= 1.02)
        print(
            f"  {src:<14} n={len(rs):3d} | Whole {_geomean([r['whole_speedup'] for r in rs]):.4f}x | "
            f"Triton {_geomean([r['triton_speedup'] for r in rs]):.4f}x | "
            f"wins>2%: {w2:2d} | compile {np.median([r['compile_time_ratio'] for r in rs]):.2f}x"
        )

    if wins_2pct:
        print("\nTop live whole-model wins (>2%):")
        for r in sorted(wins_2pct, key=lambda x: -x["whole_speedup"])[:15]:
            print(
                f"  {r['program_id']:<44} {r['whole_speedup']:.3f}x "
                f"({r['stock_latency_ms']:.2f} -> {r['best_latency_ms']:.2f} ms) | "
                f"compile {r['stock_compile_s']:.1f}s -> {r['top3_total_compile_s']:.1f}s ({r['compile_time_ratio']:.2f}x)"
            )
    print(f"\nSaved: {csv_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fivefold-csv", type=Path, default=PROJECT_ROOT / "results/cost-model/fivefold_top3_per_program.csv")
    p.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/unified-corpus/manifest.jsonl")
    p.add_argument("--corpus", type=Path, default=PROJECT_ROOT / "data/unified-corpus")
    p.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "results/cost-model/checkpoints_5fold")
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/live_gpu_5fold_top3")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--num-candidates", type=int, default=24)
    p.add_argument("--max-search-seconds", type=float, default=2.0)
    p.add_argument("--worker-timeout", type=float, default=300.0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input-seed", type=int, default=0)
    p.add_argument("--rtol", type=float, default=1e-3)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--top-families-only", action="store_true",
                   help="Run only the 11 offline winning families + 8 unseen test families (~70 workloads)")
    p.add_argument("--program-id", action="append")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Verify workloads & checkpoints without running CUDA")
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker:
        _run_worker(args.worker)
        return

    workloads = _load_workloads(
        fivefold_csv=args.fivefold_csv,
        manifest_jsonl=args.manifest,
        fold_map_json=args.ckpt_dir / "fold_map.json",
        ckpt_dir=args.ckpt_dir,
        top_families_only=args.top_families_only,
        program_ids=args.program_id,
        limit=args.limit if args.limit > 0 else None,
    )

    fold_counts: dict[int, int] = {}
    for w in workloads:
        fold_counts[w["fold"]] = fold_counts.get(w["fold"], 0) + 1

    print(
        f"Loaded {len(workloads)} workloads across {len({w['family'] for w in workloads})} families "
        f"| fold distribution: {dict(sorted(fold_counts.items()))}"
    )

    if args.dry_run:
        # Also verify GNNEnsembleScorer can load fold 0 checkpoints on CPU
        from src.gnn_compiler_pass import GNNEnsembleScorer
        scorer = GNNEnsembleScorer([Path(p) for p in workloads[0]["checkpoints"]])
        print(
            f"Dry-run OK: verified {len(scorer.models)}-seed {scorer.arch} ensemble on CPU "
            f"(first workload: {workloads[0]['program_id']}, fold {workloads[0]['fold']})."
        )
        return

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"

    existing = _read_jsonl(results_jsonl) if args.resume else []
    done_ids = {r["program_id"] for r in existing if r.get("status") == "passed"}
    pending = [w for w in workloads if w["program_id"] not in done_ids]
    print(f"Output: {out_dir} | already passed: {len(done_ids)} | pending: {len(pending)} | GPUs: {args.num_gpus}")

    settings = {
        "top_k": args.top_k,
        "num_candidates": args.num_candidates,
        "max_search_seconds": args.max_search_seconds,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "iterations": args.iterations,
        "seed": args.seed,
        "input_seed": args.input_seed,
        "rtol": args.rtol,
        "atol": args.atol,
    }

    t_start = time.perf_counter()
    all_results = list(existing)
    if pending:
        # Simple round-robin GPU queue using ThreadPoolExecutor with 1 thread per GPU
        import queue
        gpu_q: queue.Queue[int] = queue.Queue()
        for g in range(args.num_gpus):
            gpu_q.put(g)

        def run_with_gpu(item: dict) -> dict:
            g = gpu_q.get()
            try:
                return _run_one_workload_subprocess(
                    item=item,
                    gpu_id=g,
                    out_dir=out_dir,
                    corpus=args.corpus.resolve(),
                    settings=settings,
                    timeout_s=args.worker_timeout,
                )
            finally:
                gpu_q.put(g)

        completed = 0
        with ThreadPoolExecutor(max_workers=args.num_gpus) as pool:
            futs = {pool.submit(run_with_gpu, w): w for w in pending}
            for fut in as_completed(futs):
                res = fut.result()
                _append_jsonl(results_jsonl, res)
                all_results.append(res)
                completed += 1
                elapsed = time.perf_counter() - t_start
                eta = (elapsed / completed) * (len(pending) - completed)
                if res.get("status") == "passed":
                    print(
                        f"[{completed:3d}/{len(pending)}] {res['program_id']:<42} "
                        f"whole={res['whole_speedup']:.3f}x ({res['stock_latency_ms']:.2f}->{res['best_latency_ms']:.2f}ms) "
                        f"compile={res['stock_compile_s']:.1f}s->{res['top3_total_compile_s']:.1f}s ({res['compile_time_ratio']:.2f}x) "
                        f"ETA={eta/60:.1f}m",
                        flush=True,
                    )
                else:
                    print(
                        f"[{completed:3d}/{len(pending)}] {res['program_id']:<42} "
                        f"status={res.get('status')} err={res.get('error', '')[:80]} ETA={eta/60:.1f}m",
                        flush=True,
                    )

    # Deduplicate by program_id keeping latest passed
    by_pid: dict[str, dict] = {}
    for r in all_results:
        pid = r["program_id"]
        if pid not in by_pid or r.get("status") == "passed":
            by_pid[pid] = r
    _summarize(list(by_pid.values()), out_dir)


if __name__ == "__main__":
    main()
