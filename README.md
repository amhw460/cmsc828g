# Learned GNN Cost Model for PyTorch TorchInductor + Triton Operator Fusion

Additive per-kernel GNN cost model for **PyTorch 2.9.1 TorchInductor + Triton** operator fusion on NVIDIA **A100-40GB** GPUs (`bf16`), paired with a selective fallback router to stock `torch.compile`.

## Repo Layout
- `src/fusion_policy.py` — TorchInductor `Scheduler.fuse_nodes()` & `TritonScheduling.define_kernel()` hooks capturing leak-free pre-fusion child IR.
- `src/fusion_workload.py` — Model loader (`bf16`/`fp16`/`fp32`, batch scaling) and FX capture with determinism/mutation checks.
- `src/benchmark_fusions.py` — CUDA Graph replay whole-graph timing (with automatic fallback) + CUPTI per-kernel Triton profiling.
- `src/run_fusion_search.py` — Resumable, sharded, subprocess-isolated fusion configuration collector.
- `src/build_kernel_graphs.py` — Builds leak-free pre-fusion kernel graph datasets (`dataset.json.gz`) preserving saved family splits.
- `src/train_cost_model.py` — Pure-PyTorch additive per-kernel GNN trainer/evaluator (baselines, 3-seed ensembles, selective fallback router).
- `src/prepare_*.py` — Corpus builders (`data/unified-corpus/`, `data/unified-splits/`: 219 official models, 855 `bf16` workloads across `0.5x–4.0x`).
- `run_lambda.sh` — Lambda Cloud A100 setup, multi-GPU sanity check, and detached `tmux` full collection runner.
- `modal_collect.py` — Modal A100 parallel runner.
- `tests/` — Offline unit tests and real PyTorch 2.9 `compile_fx` integration test.

## Running on Lambda Cloud (A100-40GB)
```bash
git clone <repo-url> && cd pytorch-cost-model
./run_lambda.sh setup          # Python 3.12 + PyTorch 2.9.1 (cu126 / Triton 3.x) + unit tests
./run_lambda.sh test 12        # ~3.5-min multi-GPU sanity check
./run_lambda.sh full 12        # Full 110 GPU-hr collection in tmux (max_configs=500, 15m/workload)
./run_lambda.sh status         # Monitor shard progress and GPU utilization
```

## Building Graphs & Training Locally
```bash
python3 src/build_kernel_graphs.py \
  --results results/lambda-unified-pt29-bf16-a100 \
  --assignments data/unified-splits/assignments.csv \
  --out data/unified-a100-graphs

python3 src/train_cost_model.py \
  --dataset data/unified-a100-graphs/dataset.json.gz \
  --out results/cost-model \
  --tag unified \
  --save-checkpoints
```

## Running Tests
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```
