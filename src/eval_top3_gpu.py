#!/usr/bin/env python3
"""
Live GPU 5-fold Top-K + Stock compiler evaluation harness.

End-to-end validation of our learned cost model inside real TorchInductor runs:
for each held-out workload, spawns an isolated GPU subprocess with its own
Inductor/Triton cache directory that:
  1. Compiles and benchmarks stock torch.compile as the baseline.
  2. Samples candidate fusion partitions on CPU and uses that fold's unseen
     3-seed GNN ensemble to pick the top-K candidates.
  3. Compiles, verifies correctness, and benchmarks each top-K candidate on GPU,
     keeping the fastest latency vs. stock (plus full compile-time overhead).

Supports multi-GPU parallelism (--num-gpus) and crash-safe resumption (--resume).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy, csv, gc, json, math, os, queue, random, shutil, signal, subprocess, sys, tempfile, time, traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Curated subset of 19 high-headroom/diverse architecture families reserved for future ablation studies.
TOP_FAMILIES = {
    "timm_gernet", "timm_tinyvit", "timm_efficientvit_m", "timm_efficientvit_b",
    "hf_bert", "l3_netvlad", "ta_conv_tasnet", "hf_nystromformer", "timm_fastvit",
    "hf_opt", "l3_regnet", "hf_gpt_neox", "l3_mlp", "l3_resnet", "timm_crossvit",
    "timm_efficientformer", "timm_ghostnet", "timm_hrnet", "timm_poolformer",
}


class _SearchComplete(Exception):
    """Control-flow exception to abort compile_fx() right after CPU candidate scoring."""
    pass


def _atomic_json(path: Path, obj: dict) -> None:
    """Write JSON via a temp file + rename so workers never leave half-written state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _append_jsonl(path: Path, obj: dict) -> None:
    """Append one JSON record and fsync so completed workloads survive hard kills."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n"); f.flush(); os.fsync(f.fileno())


def _read_jsonl(path: Path) -> list[dict]:
    """Read previously completed JSONL records (silently skipping blank/corrupted lines)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _geomean(vals) -> float:
    """Geometric mean over positive finite speedup ratios."""
    clean = [v for v in vals if v is not None and math.isfinite(v) and v > 0]
    return float(math.exp(sum(math.log(v) for v in clean) / len(clean))) if clean else 1.0


def _load_workloads(fivefold_csv, manifest_jsonl, fold_map_json, ckpt_dir, model_name="roofline_gine_listmle", seeds=(42, 43, 44), top_families_only=False, program_ids=None, limit=None):
    """Pair each workload from the 5-fold CSV with its manifest row and its held-out fold's checkpoints."""
    manifest_by_id = {row["id"]: row for line in manifest_jsonl.read_text().splitlines() if line.strip() and (row := json.loads(line))}
    fam_to_fold = json.loads(fold_map_json.read_text())["family_to_fold"]

    selected = []
    with fivefold_csv.open() as f:
        for row in csv.DictReader(f):
            pid, fam = row["program_id"], row["family"]
            if (top_families_only and fam not in TOP_FAMILIES) or (program_ids and pid not in set(program_ids)):
                continue
            fold = int(fam_to_fold[fam])
            ckpts = [str((ckpt_dir / f"fold{fold}_{model_name}_seed{s}.pt").resolve()) for s in seeds if (ckpt_dir / f"fold{fold}_{model_name}_seed{s}.pt").exists()]
            if not ckpts:
                raise FileNotFoundError(f"No checkpoints for fold {fold} ({model_name}) in {ckpt_dir}")
            selected.append({"program_id": pid, "family": fam, "source": row["source"], "batch_scale": float(row["batch_scale"]), "fold": fold, "checkpoints": ckpts, "manifest_row": manifest_by_id[pid]})
    return selected[:limit] if limit and limit > 0 else selected


def _run_worker(request_path: Path) -> None:
    """
    Subprocess worker that evaluates one workload on a single GPU:
      1. Captures the fullgraph FX trace and eager reference output.
      2. Compiles + benchmarks stock torch.compile.
      3. Runs CPU partition search + GNN scoring (aborting before Triton codegen).
      4. Compiles + verifies + benchmarks the GNN's top-K candidates and writes result.json.
    """
    import torch, torch._dynamo
    from torch._inductor import config, metrics, scheduler as sched
    from torch._inductor.compile_fx import compile_fx
    from src.benchmark_fusions import benchmark, profile_kernels
    from src.build_kernel_graphs import build_buffer_dtype_map
    from src.fusion_policy import apply_merge, digest, legal_candidates, members, node_record, partition
    from src.fusion_workload import assert_close, capture_workload, load_workload
    from src.gnn_compiler_pass import GNNEnsembleScorer, GNNPartitionReranker, _is_fusable_kernel_node

    req = json.loads(request_path.read_text())
    item, settings, corpus, result_path = req["item"], req["settings"], Path(req["corpus"]), Path(req["result_path"])
    row, pid = item["manifest_row"], item["program_id"]
    prec = row.get("precision", "bf16")
    eff_rtol, eff_atol = (max(settings["rtol"], 5e-2) if prec == "bf16" else settings["rtol"]), (max(settings["atol"], 1e-1) if prec == "bf16" else settings["atol"])

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch._dynamo.config.suppress_errors = False
    config.triton.cudagraphs = False
    torch.backends.cudnn.benchmark = False

    record = {
        "program_id": pid, "family": item["family"], "source": item["source"], "batch_scale": item["batch_scale"], "fold": item["fold"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "status": "error", "timestamp_unix": time.time(),
    }

    t_wall0 = time.perf_counter()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        model, call_args, call_kwargs = load_workload(row, corpus, settings["input_seed"])
        with torch.no_grad():
            gm, inputs, reference = capture_workload(model, call_args, call_kwargs, eff_rtol, eff_atol)
        del model, call_args, call_kwargs; gc.collect(); torch.cuda.empty_cache()

        # 1. Compile and time stock torch.compile as the baseline
        orig_fuse, stock_info = sched.Scheduler.fuse_nodes, {}

        def observe_stock(inst, nodes=None):
            res = orig_fuse(inst, nodes)
            stock_info.update(digest=digest(partition(res)), num_kernels=sum(1 for n in res if _is_fusable_kernel_node(n)))
            return res

        t_s0 = time.perf_counter()
        with torch.no_grad():
            fresh = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
            metrics.reset(); sched.Scheduler.fuse_nodes = observe_stock
            try:
                compiled_stock = compile_fx(fresh, inputs, config_patches={"triton.cudagraphs": False})
                out_stock = compiled_stock(*inputs); torch.cuda.synchronize()
            finally:
                sched.Scheduler.fuse_nodes = orig_fuse
            stock_compile_s = time.perf_counter() - t_s0
            assert_close(out_stock, reference, eff_rtol, eff_atol); del out_stock
            stock_timing = benchmark(compiled_stock, inputs, settings["warmup"], settings["repeats"], settings["iterations"], use_cudagraph=True)
            stock_prof = profile_kernels(compiled_stock, inputs, iterations=max(5, settings["iterations"] // 2))
        del compiled_stock, fresh; gc.collect(); torch.cuda.empty_cache()

        stock_lat, stock_trit, stock_dig = float(stock_timing["latency_ms"]), float(stock_prof.get("triton_total_ms") or 0.0), stock_info.get("digest", "")

        # 2. Sample candidate partitions on CPU and pick top-K with the fold's 3-seed GNN ensemble
        scorer, search_res = GNNEnsembleScorer([Path(p) for p in item["checkpoints"]]), {}

        def search_only_fuse(inst, nodes=None):
            t0 = time.perf_counter()
            cur = list(nodes) if nodes is not None else list(inst.nodes)
            if not legal_candidates(inst, cur, relaxed=True):
                search_res.update(candidates=[], search_pass_s=time.perf_counter() - t0); raise _SearchComplete()

            pre_nodes = [node_record(n) for n in cur]
            buf_bytes = build_buffer_dtype_map(pre_nodes)
            pre_by_name = {m: pn for pn in pre_nodes for m in (pn.get("members") or [])}
            snap = GNNPartitionReranker._snapshot(inst, cur)
            groups_of = lambda nl: [list(members(n)) for n in nl if _is_fusable_kernel_node(n)]

            seen, cands = ({stock_dig} if stock_dig else set()), []
            unfused = GNNPartitionReranker._restore(inst, snap)
            udig = digest(partition(unfused))
            if udig not in seen:
                seen.add(udig); cands.append({"policy": "unfused", "trace": [], "groups": groups_of(unfused), "digest": udig})

            t_gen = time.perf_counter()
            # Deterministic per-program seed so reruns sample the exact same candidate pool
            rng = random.Random(settings["seed"] + int(digest(pid)[:8], 16))
            fusable_n = sum(1 for n in cur if _is_fusable_kernel_node(n))
            for attempt in range(int(settings["num_candidates"]) * 2):
                if len(cands) >= int(settings["num_candidates"]) or (time.perf_counter() - t_gen) >= float(settings["max_search_seconds"]):
                    break
                roll, trace = GNNPartitionReranker._restore(inst, snap), []
                for _ in range(rng.randint(1, max(1, fusable_n))):
                    pairs = legal_candidates(inst, roll, relaxed=True)
                    if not pairs:
                        break
                    pair = rng.choice(pairs)
                    trace.append((members(pair[0]), members(pair[1])))
                    roll = apply_merge(inst, roll, pair, fused_class=sched.FusedSchedulerNode)
                dig = digest(partition(roll))
                if dig not in seen:
                    seen.add(dig); cands.append({"policy": f"rollout_{attempt}", "trace": trace, "groups": groups_of(roll), "digest": dig})

            if not cands:
                search_res.update(candidates=[], search_pass_s=time.perf_counter() - t0); raise _SearchComplete()

            ens_ms, _, info = scorer.score_partitions([c["groups"] for c in cands], pre_by_name, buf_bytes)
            picked = [{"rank": r + 1, "policy": cands[int(i)]["policy"], "trace": cands[int(i)]["trace"], "pred_ms": float(ens_ms[int(i)]), "num_kernels": len(cands[int(i)]["groups"]), "digest": cands[int(i)]["digest"]} for r, i in enumerate(np.argsort(ens_ms)[: int(settings["top_k"])])]
            search_res.update(candidates=picked, num_unique_candidates=len(cands), gnn_infer_ms=float(info["infer_ms"]), search_pass_s=time.perf_counter() - t0)
            raise _SearchComplete()

        with torch.no_grad():
            fresh_s = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
            sched.Scheduler.fuse_nodes = search_only_fuse
            try:
                compile_fx(fresh_s, inputs, config_patches={"triton.cudagraphs": False, "aggressive_fusion": True, "max_fusion_size": 256})
            except _SearchComplete:
                pass
            finally:
                sched.Scheduler.fuse_nodes = orig_fuse
        del fresh_s; gc.collect()

        # 3. Compile and benchmark each top-K candidate on GPU, keeping the fastest vs stock
        cand_results, best_lat, best_trit, best_policy, cand_compile_s = [], stock_lat, stock_trit, "stock", 0.0
        for cand in search_res.get("candidates", []):
            def replay_fuse(inst, nodes=None, _trace=cand["trace"]):
                cur = list(nodes) if nodes is not None else list(inst.nodes)
                for m0, m1 in _trace:
                    by_m = {members(n): n for n in cur}
                    cur = apply_merge(inst, cur, (by_m[m0], by_m[m1]), fused_class=sched.FusedSchedulerNode)
                return cur

            c_rec = {"rank": cand["rank"], "policy": cand["policy"], "pred_ms": cand["pred_ms"], "num_kernels": cand["num_kernels"], "status": "error"}
            t_c0, compiled_c = time.perf_counter(), None
            try:
                with torch.no_grad():
                    fresh_c = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
                    metrics.reset(); sched.Scheduler.fuse_nodes = replay_fuse
                    try:
                        compiled_c = compile_fx(fresh_c, inputs, config_patches={"triton.cudagraphs": False, "aggressive_fusion": True, "max_fusion_size": 256})
                        out_c = compiled_c(*inputs); torch.cuda.synchronize()
                    finally:
                        sched.Scheduler.fuse_nodes = orig_fuse
                    dt = time.perf_counter() - t_c0; cand_compile_s += dt
                    assert_close(out_c, reference, eff_rtol, eff_atol); del out_c
                    ct = benchmark(compiled_c, inputs, settings["warmup"], settings["repeats"], settings["iterations"], use_cudagraph=True)
                    cp = profile_kernels(compiled_c, inputs, iterations=max(5, settings["iterations"] // 2))
                c_lat, c_trit = float(ct["latency_ms"]), float(cp.get("triton_total_ms") or 0.0)
                c_rec.update(status="passed", compile_s=dt, latency_ms=c_lat, triton_total_ms=c_trit, whole_speedup_vs_stock=stock_lat / c_lat if c_lat > 0 else 1.0, triton_speedup_vs_stock=stock_trit / c_trit if (stock_trit > 0 and c_trit > 0) else 1.0)
                if c_lat < best_lat:
                    best_lat, best_trit, best_policy = c_lat, c_trit, cand["policy"]
            except Exception as exc:
                dt = time.perf_counter() - t_c0; cand_compile_s += dt
                c_rec.update(compile_s=dt, error=f"{type(exc).__name__}: {exc}")
            finally:
                del compiled_c; gc.collect(); torch.cuda.empty_cache()
            cand_results.append(c_rec)

        search_s = float(search_res.get("search_pass_s", 0.0))
        top3_compile_s = stock_compile_s + search_s + cand_compile_s
        record.update({
            "status": "passed", "stock_latency_ms": stock_lat, "stock_triton_ms": stock_trit, "stock_num_kernels": stock_info.get("num_kernels", 0),
            "stock_compile_s": stock_compile_s, "search_pass_s": search_s, "gnn_infer_ms": float(search_res.get("gnn_infer_ms", 0.0)),
            "num_unique_candidates": int(search_res.get("num_unique_candidates", 0)), "num_compiled_candidates": len(cand_results),
            "cand_compile_s": cand_compile_s, "top3_total_compile_s": top3_compile_s, "compile_time_ratio": top3_compile_s / max(stock_compile_s, 1e-6),
            "best_latency_ms": best_lat, "best_triton_ms": best_trit, "best_policy": best_policy,
            "whole_speedup": stock_lat / best_lat if best_lat > 0 else 1.0,
            "triton_speedup": stock_trit / best_trit if (stock_trit > 0 and best_trit > 0) else 1.0,
            "candidates": cand_results, "wall_s": time.perf_counter() - t_wall0,
        })
    except Exception as exc:
        record.update(status="error", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(), wall_s=time.perf_counter() - t_wall0)

    _atomic_json(result_path, record)


def _run_one_workload_subprocess(item, gpu_id, out_dir, corpus, settings, timeout_s):
    """Spawn an isolated worker process on `gpu_id` with a fresh temp cache dir and hard timeout."""
    pid = item["program_id"]
    work_dir = out_dir / "work" / pid
    work_dir.mkdir(parents=True, exist_ok=True)
    req_path, res_path, log_path = work_dir / "request.json", work_dir / "result.json", out_dir / "logs" / f"{pid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(req_path, {"item": item, "corpus": str(corpus), "settings": settings, "result_path": str(res_path)})

    # Give each workload a clean Inductor/Triton cache so cached kernels never distort compile-time ratios
    cache_root = Path(tempfile.mkdtemp(prefix=f"gnn_top3_{pid[:24]}_"))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu_id), TORCHINDUCTOR_CACHE_DIR=str(cache_root / "inductor"), TRITON_CACHE_DIR=str(cache_root / "triton"))
    env.setdefault("OMP_NUM_THREADS", "4")

    t0 = time.perf_counter()
    try:
        with log_path.open("w") as logf:
            proc = subprocess.Popen([sys.executable, __file__, "--worker", str(req_path)], stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                return {"program_id": pid, "family": item["family"], "source": item["source"], "batch_scale": item["batch_scale"], "fold": item["fold"], "status": "timeout", "wall_s": time.perf_counter() - t0}
        return json.loads(res_path.read_text()) if res_path.exists() else {"program_id": pid, "family": item["family"], "source": item["source"], "batch_scale": item["batch_scale"], "fold": item["fold"], "status": f"crash_exit_{proc.returncode}", "wall_s": time.perf_counter() - t0}
    finally:
        shutil.rmtree(cache_root, ignore_errors=True)


def _summarize(results: list[dict], out_dir: Path) -> None:
    """Write summary.csv and print geomean speedups and compile-time overhead."""
    passed = [r for r in results if r.get("status") == "passed"]
    csv_path = out_dir / "summary.csv"
    fields = [
        "program_id", "family", "source", "batch_scale", "fold", "status", "stock_latency_ms", "best_latency_ms",
        "whole_speedup", "stock_triton_ms", "best_triton_ms", "triton_speedup", "stock_compile_s", "search_pass_s",
        "cand_compile_s", "top3_total_compile_s", "compile_time_ratio", "num_unique_candidates", "num_compiled_candidates", "best_policy", "wall_s",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in sorted(results, key=lambda x: x["program_id"]):
            w.writerow({k: r.get(k) for k in fields})

    if not passed:
        print("No passed workloads."); return

    wins, regr = [r for r in passed if r["whole_speedup"] >= 1.02], [r for r in passed if r["whole_speedup"] <= 0.98]
    print(f"\nLive GPU 5-fold CV (passed={len(passed)}/{len(results)})")
    print(f"  Whole geomean : {_geomean([r['whole_speedup'] for r in passed]):.4f}x  (wins>2%: {len(wins)}, regr>2%: {len(regr)})")
    print(f"  Triton geomean: {_geomean([r['triton_speedup'] for r in passed]):.4f}x")
    print(f"  Compile ratio : median {np.median([r['compile_time_ratio'] for r in passed]):.2f}x | stock med {np.median([r['stock_compile_s'] for r in passed]):.1f}s -> top3 med {np.median([r['top3_total_compile_s'] for r in passed]):.1f}s")
    print(f"Saved: {csv_path}")


def main() -> None:
    """CLI entry point: dispatches workloads across available GPUs and aggregates results."""
    p = argparse.ArgumentParser()
    p.add_argument("--fivefold-csv", type=Path, default=PROJECT_ROOT / "results/cost-model/fivefold_top3_per_program.csv")
    p.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/unified-corpus/manifest.jsonl")
    p.add_argument("--corpus", type=Path, default=PROJECT_ROOT / "data/unified-corpus")
    p.add_argument("--ckpt-dir", type=Path, default=PROJECT_ROOT / "results/cost-model/checkpoints_5fold")
    p.add_argument("--model-name", type=str, default="roofline_gine_listmle")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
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
    p.add_argument("--top-families-only", action="store_true")
    p.add_argument("--program-id", action="append")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker:
        _run_worker(args.worker); return

    workloads = _load_workloads(args.fivefold_csv, args.manifest, args.ckpt_dir / "fold_map.json", args.ckpt_dir, args.model_name, tuple(args.seeds), args.top_families_only, args.program_id, args.limit or None)
    if args.dry_run:
        from src.gnn_compiler_pass import GNNEnsembleScorer
        scorer = GNNEnsembleScorer([Path(x) for x in workloads[0]["checkpoints"]])
        print(f"Dry-run OK: {len(scorer.models)}-seed {scorer.arch} loaded (first: {workloads[0]['program_id']}, fold {workloads[0]['fold']})")
        return

    out_dir = args.output.resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"
    existing = _read_jsonl(results_jsonl) if args.resume else []
    done_ids = {r["program_id"] for r in existing if r.get("status") == "passed"}
    pending = [w for w in workloads if w["program_id"] not in done_ids]
    print(f"Output: {out_dir} | done: {len(done_ids)} | pending: {len(pending)} | GPUs: {args.num_gpus}")

    settings = {k: getattr(args, k) for k in ("top_k", "num_candidates", "max_search_seconds", "warmup", "repeats", "iterations", "seed", "input_seed", "rtol", "atol")}
    all_results = list(existing)
    if pending:
        t_start, gpu_q = time.perf_counter(), queue.Queue()
        for g in range(args.num_gpus):
            gpu_q.put(g)

        def run_with_gpu(item):
            g = gpu_q.get()
            try:
                return _run_one_workload_subprocess(item, g, out_dir, args.corpus.resolve(), settings, args.worker_timeout)
            finally:
                gpu_q.put(g)

        completed = 0
        with ThreadPoolExecutor(max_workers=args.num_gpus) as pool:
            for fut in as_completed([pool.submit(run_with_gpu, w) for w in pending]):
                res = fut.result(); _append_jsonl(results_jsonl, res); all_results.append(res); completed += 1
                eta = ((time.perf_counter() - t_start) / completed) * (len(pending) - completed)
                msg = f"whole={res['whole_speedup']:.3f}x compile={res['compile_time_ratio']:.2f}x" if res.get("status") == "passed" else f"status={res.get('status')}"
                print(f"[{completed:3d}/{len(pending)}] {res['program_id']:<42} {msg} ETA={eta/60:.1f}m", flush=True)

    by_pid = {}
    for r in all_results:
        if r["program_id"] not in by_pid or r.get("status") == "passed":
            by_pid[r["program_id"]] = r
    _summarize(list(by_pid.values()), out_dir)


if __name__ == "__main__":
    main()
