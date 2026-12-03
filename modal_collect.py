"""Run KernelBench fusion data collection in parallel across A100 GPUs on Modal.

Usage:
  1. Quick 6-minute check on 1 GPU (~$0.22):
       modal run modal_collect.py --test-run

  2. Full 10-GPU run (~1.15 hours total, ~$25):
       modal run modal_collect.py

  3. Download the results to your Mac:
       modal volume get pytorch-cost-model-data kb-a100 ./results/modal-kb-a100
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
import modal

app = modal.App("pytorch-cost-model-collect")

# Persistent storage on Modal so finished trials stay saved across runs.
vol = modal.Volume.from_name("pytorch-cost-model-data", create_if_missing=True)

# Container image pinned to PyTorch 2.0.1 + Triton 2.0.0 to match our scheduler hook.
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("build-essential", "g++")
    .pip_install(
        "torch==2.0.1",
        "triton==2.0.0",
        extra_index_url="https://download.pytorch.org/whl/cu118",
    )
    .pip_install("numpy<2", "einops")
    .add_local_dir("src", remote_path="/workspace/src")
    .add_local_dir("tests", remote_path="/workspace/tests")
    .add_local_dir("data/kernelbench-corpus", remote_path="/workspace/data/kernelbench-corpus")
    .add_local_dir("data/kernelbench-splits", remote_path="/workspace/data/kernelbench-splits")
)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=4,
    memory=32768,
    timeout=5400,  # 90-minute hard limit per GPU container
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
) -> dict:
    """Run fusion search on one slice (shard) of the dataset on a single A100."""
    out_dir = Path(f"/vol/{run_name}/shard-{shard_index}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Put Inductor/Triton compile caches on fast local container disk, not the Volume.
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

    cmd = [
        "python",
        "/workspace/src/run_fusion_search.py",
        "--corpus", "/workspace/data/kernelbench-corpus",
        "--splits", "/workspace/data/kernelbench-splits",
        "--output", str(out_dir),
        "--num-shards", str(num_shards),
        "--shard-index", str(shard_index),
        "--relax-heuristics",
        "--warmup", "10",
        "--max-configs", str(max_configs),
        "--program-seconds", str(program_seconds),
        "--worker-timeout", str(worker_timeout),
        "--total-hours", str(total_hours),
        "--export",
    ]
    print(f"[shard {shard_index}/{num_shards}] Running: {' '.join(cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, cwd="/workspace", env=env, check=False)
        returncode = proc.returncode
    finally:
        # Flush all saved trials to the Modal Volume even if the run stops early.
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
    num_shards: int = 10,
    total_hours: float = 1.15,
    max_configs: int = 60,
    program_seconds: float = 90.0,
    worker_timeout: float = 240.0,
    run_name: str = "kb-a100",
):
    """Launch either a 1-GPU quick check (--test-run) or all shards in parallel."""
    if test_run:
        print("Running 1-GPU 6-minute check on A100-40GB (~$0.22)...", flush=True)
        res = run_shard.remote(
            shard_index=0,
            num_shards=10,
            run_name="kb-a100-check",
            total_hours=0.10,
            max_configs=15,
            program_seconds=45.0,
            worker_timeout=150.0,
        )
        print(f"Check result (rc={res['returncode']}):\n{res['summary']}")
        return

    print(
        f"Launching {num_shards} parallel A100-40GB shards "
        f"({total_hours}h each, est ~${num_shards * total_hours * 2.19:.2f})...",
        flush=True,
    )
    args = [
        (i, num_shards, run_name, total_hours, max_configs, program_seconds, worker_timeout)
        for i in range(num_shards)
    ]
    results = list(run_shard.starmap(args))
    for r in sorted(results, key=lambda x: x["shard_index"]):
        print(f"\n=== Shard {r['shard_index']} (rc={r['returncode']}) ===")
        print(r["summary"])
