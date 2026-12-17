# Learned GNN Cost Model for PyTorch TorchInductor + Triton Operator Fusion

Additive per-kernel GNN cost model for **PyTorch 2.9.1 TorchInductor + Triton 3.5.1** operator fusion on NVIDIA **A100-40GB** GPUs (`bf16`), paired with Top-3 candidate filtering and fallback to stock `torch.compile`.

## Repo Layout
- `src/fusion_policy.py` — TorchInductor `Scheduler.fuse_nodes()` & `TritonScheduling.define_kernel()` hooks capturing leak-free pre-fusion child IR.
- `src/fusion_workload.py` — Model loader (`bf16`/`fp16`/`fp32`, batch scaling) and FX capture with determinism/mutation checks.
- `src/benchmark_fusions.py` — CUDA Graph replay whole-graph timing (with automatic fallback) + CUPTI per-kernel Triton profiling.
- `src/run_fusion_search.py` — Resumable, sharded, subprocess-isolated fusion configuration collector.
- `src/build_kernel_graphs.py` — Builds leak-free pre-fusion kernel graph datasets (`dataset.json.gz`) preserving saved family splits.
- `src/train_cost_model.py` — Pure-PyTorch additive per-kernel GNN trainer/evaluator (80/10/10 split + family-grouped K-fold CV, 3-seed ensembles, Top-3 + Stock evaluation).
- `src/gnn_compiler_pass.py` — Drop-in `Scheduler.fuse_nodes()` reranker using trained GNN checkpoints.
- `src/eval_top3_gpu.py` — Live GPU 5-fold Top-3 + Stock verification harness.
- `run_lambda.sh` — Lambda Cloud A100 setup, multi-GPU sanity check, and detached `tmux` full collection runner.
- `RESULTS_SUMMARY.md` & `EXPERIMENTS.md` — Summary of final metrics and full ablation log.

## Running Data Collection on Lambda Cloud (A100-40GB)
```bash
git clone <repo-url> && cd pytorch-cost-model
./run_lambda.sh setup          # Python 3.12 + PyTorch 2.9.1 (cu126 / Triton 3.5)
./run_lambda.sh test 12        # ~3.5-min multi-GPU sanity check
./run_lambda.sh full 12        # Full 110 GPU-hr collection in tmux (max_configs=500, 15m/workload)
./run_lambda.sh status         # Monitor shard progress and GPU utilization
```

## Building Graphs & Training Locally
```bash
python3 src/build_kernel_graphs.py \
  --results results/lambda-unified-pt29-bf16-a100 \
  --assignments data/unified-splits/assignments.csv \
  --out data/unified-pt29-bf16-graphs

# 80/10/10 family-grouped split (Roofline-GINE)
python3 src/train_cost_model.py \
  --dataset data/unified-pt29-bf16-graphs/dataset.json.gz \
  --suite roofline_gine \
  --drop-overlaps --exclude-sources kb_l2 \
  --out results/cost-model \
  --tag pt29_bf16_rf_gine_no_kbl2_1bs_fixed \
  --save-checkpoints

# 5-fold family-grouped cross-validation
python3 src/train_cost_model.py \
  --dataset data/unified-pt29-bf16-graphs/dataset.json.gz \
  --suite roofline_gine --only-model roofline_gine_listmle \
  --cv-folds 5 --fold-map results/cost-model/checkpoints_5fold/fold_map.json \
  --drop-overlaps --exclude-sources kb_l2 \
  --rank-target latency_ms \
  --out results/cost-model \
  --tag pt29_bf16_rf_gine_5fold
```
