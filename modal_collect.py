"""Run unified bf16 fusion data collection in parallel on Modal A100-40GB GPUs.

Usage:
  1. Quick 1-GPU sanity check (~6 min):
       python3.12 -m modal run modal_collect.py --test-run

  2. Check 4.0x VRAM fit across all models (~2 min):
       python3.12 -m modal run modal_collect.py --check-vram-4x

  3. Full 10-GPU collection (110 GPU-hrs):
       python3.12 -m modal run modal_collect.py --num-shards 10 --total-hours 11.0

  4. Download results:
       python3.12 -m modal volume get pytorch-cost-model-data unified-pt29-bf16-a100 ./results/modal-unified-a100
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import modal

app = modal.App("pytorch-cost-model-collect")
vol = modal.Volume.from_name("pytorch-cost-model-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "g++")
    .pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        "torchaudio==2.9.1",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    .pip_install("numpy", "einops", "timm", "transformers")
    .add_local_dir("src", remote_path="/workspace/src")
    .add_local_dir("tests", remote_path="/workspace/tests")
    .add_local_dir("data/unified-corpus", remote_path="/workspace/data/unified-corpus")
    .add_local_dir("data/unified-splits", remote_path="/workspace/data/unified-splits")
)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=4,
    memory=32768,
    timeout=1800,
    volumes={"/vol": vol},
)
def check_vram_at_scale(scale: float = 4.0) -> dict:
    """Run an eager no_grad forward pass at `scale` on all unified workloads to verify A100-40GB VRAM fit."""
    sys.path.insert(0, "/workspace/src")
    import torch
    from fusion_workload import load_workload

    corpus_dir = Path("/workspace/data/unified-corpus")
    rows = [json.loads(line) for line in (corpus_dir / "manifest.jsonl").read_text().splitlines() if line.strip()]
    target_rows = [r for r in rows if abs(float(r.get("batch_scale", 1.0)) - scale) < 1e-6]

    passed, failed = [], []
    t0 = time.time()
    for idx, row in enumerate(target_rows, 1):
        pid = row["id"]
        try:
            torch.cuda.reset_peak_memory_stats()
            model, args, kwargs = load_workload(row, corpus_dir, seed=0)
            with torch.no_grad():
                _ = model(*args, **kwargs)
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            passed.append({"id": pid, "peak_gb": round(peak_gb, 2)})
            flag = "  <-- HIGH VRAM!" if peak_gb > 24.0 else ""
            print(f"[{idx:3d}/{len(target_rows)}] OK   {pid:<42} peak={peak_gb:5.2f} GB{flag}", flush=True)
            del model, args, kwargs
        except Exception as exc:
            err = f"{type(exc).__name__}: {str(exc)[:160]}"
            failed.append({"id": pid, "error": err})
            print(f"[{idx:3d}/{len(target_rows)}] ERR  {pid:<42} {err}", flush=True)
        finally:
            torch.cuda.empty_cache()

    passed.sort(key=lambda x: -x["peak_gb"])
    report = {
        "scale": scale,
        "total": len(target_rows),
        "passed_count": len(passed),
        "failed_count": len(failed),
        "elapsed_s": round(time.time() - t0, 1),
        "top_vram": passed[:10],
        "failed": failed,
    }
    out_dir = Path("/vol/vram-checks")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"vram_check_{scale}x.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return report


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=4,
    memory=32768,
    timeout=43200,
    volumes={"/vol": vol},
)
def run_shard(
    shard_index: int,
    num_shards: int,
    run_name: str,
    total_hours: float,
    max_configs: int,
    program_seconds: float,
    worker_timeout: float,
    stall_timeout: float = 240.0,
) -> dict:
    """Run fusion search on one shard of the unified corpus on a single A100."""
    out_dir = Path(f"/vol/{run_name}/shard-{shard_index}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(tempfile.mkdtemp(prefix=f"fusion-cache-{shard_index}-"))

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "4",
        "TORCHINDUCTOR_COMPILE_THREADS": "4",
        "PYTHONHASHSEED": "0",
        "PYTHONUNBUFFERED": "1",
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "inductor"),
        "TRITON_CACHE_DIR": str(cache_root / "triton"),
    })

    effective_worker_timeout = max(worker_timeout, program_seconds + stall_timeout)
    cmd = [
        "python",
        "/workspace/src/run_fusion_search.py",
        "--corpus", "/workspace/data/unified-corpus",
        "--splits", "/workspace/data/unified-splits",
        "--output", str(out_dir),
        "--num-shards", str(num_shards),
        "--shard-index", str(shard_index),
        "--relax-heuristics",
        "--warmup", "10",
        "--max-configs", str(max_configs),
        "--program-seconds", str(program_seconds),
        "--worker-timeout", str(effective_worker_timeout),
        "--stall-timeout", str(stall_timeout),
        "--total-hours", str(total_hours),
        "--export",
    ]

    stop_committer = threading.Event()

    def _periodic_commit():
        while not stop_committer.wait(600.0):
            try:
                vol.commit()
            except Exception as exc:
                print(f"[shard {shard_index}] periodic vol.commit warning: {exc}", flush=True)

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()
    print(f"[shard {shard_index}/{num_shards}] Running: {' '.join(cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, cwd="/workspace", env=env, check=False)
        returncode = proc.returncode
    finally:
        stop_committer.set()
        committer.join(timeout=5.0)
        vol.commit()

    summary_path = out_dir / "summary.json"
    summary_text = summary_path.read_text() if summary_path.exists() else "{}"
    return {
        "shard_index": shard_index,
        "returncode": returncode,
        "out_dir": str(out_dir),
        "summary": summary_text,
    }


@app.local_entrypoint()
def main(
    test_run: bool = False,
    check_vram_4x: bool = False,
    num_shards: int = 10,
    total_hours: float = 11.0,
    max_configs: int = 500,
    program_seconds: float = 900.0,
    worker_timeout: float = 1140.0,
    stall_timeout: float = 240.0,
    run_name: str = "unified-pt29-bf16-a100",
):
    if check_vram_4x:
        rep = check_vram_at_scale.remote(scale=4.0)
        print(f"4.0x VRAM check ({rep['elapsed_s']}s): {rep['passed_count']}/{rep['total']} passed, {rep['failed_count']} failed")
        for item in rep["top_vram"][:5]:
            print(f"  top: {item['id']}: {item['peak_gb']:.2f} GB")
        for item in rep["failed"]:
            print(f"  ERR: {item['id']}: {item['error']}")
        return

    if test_run:
        res = run_shard.remote(
            shard_index=0,
            num_shards=num_shards,
            run_name=f"{run_name}-check",
            total_hours=0.10,
            max_configs=15,
            program_seconds=45.0,
            worker_timeout=285.0,
            stall_timeout=240.0,
        )
        print(f"Check result (rc={res['returncode']}):\n{res['summary']}")
        return

    effective_worker_timeout = max(worker_timeout, program_seconds + stall_timeout)
    print(f"Launching {num_shards} parallel A100-40GB shards ({total_hours}h each, max_configs={max_configs})...", flush=True)
    args = [
        (i, num_shards, run_name, total_hours, max_configs, program_seconds, effective_worker_timeout, stall_timeout)
        for i in range(num_shards)
    ]
    results = list(run_shard.starmap(args))
    for r in sorted(results, key=lambda x: x["shard_index"]):
        print(f"\n=== Shard {r['shard_index']} (rc={r['returncode']}) ===\n{r['summary']}")
