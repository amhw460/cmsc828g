#!/bin/bash
#SBATCH --job-name=kb-a100
#SBATCH --account=cmsc828-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --signal=B:TERM@120
#SBATCH --output=kb-a100-%A_%a.out

source /etc/profile
set -eo pipefail
module load cuda/12.3.0/gcc/11.3.0/zen2
module load pytorch/2.0.1/gcc/11.3.0/openmpi/4.1.5/cuda/12.3.0/zen2
source "$HOME/pytorch-cost-model-env/bin/activate"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1

FUSION_CACHE_ROOT=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/fusion-cache-${SLURM_ARRAY_TASK_ID}.XXXXXX")
export TORCHINDUCTOR_CACHE_DIR="$FUSION_CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$FUSION_CACHE_ROOT/triton"
FUSION_PARENT_PID=
forward_stop() {
    if [ -n "$FUSION_PARENT_PID" ]; then kill -TERM "$FUSION_PARENT_PID" 2>/dev/null || true; fi
}
trap forward_stop TERM INT
trap 'rm -rf -- "$FUSION_CACHE_ROOT"' EXIT

python src/run_fusion_search.py \
    --corpus data/kernelbench-corpus \
    --splits data/kernelbench-splits \
    --output "results/kb-shard-${SLURM_ARRAY_TASK_ID}" \
    --num-shards 4 \
    --shard-index "${SLURM_ARRAY_TASK_ID}" \
    --relax-heuristics \
    --warmup 10 \
    --max-configs 60 \
    --program-seconds 90 \
    --worker-timeout 240 \
    --total-hours 5.5 \
    --export &
FUSION_PARENT_PID=$!
set +e
wait "$FUSION_PARENT_PID"
FUSION_EXIT=$?
if kill -0 "$FUSION_PARENT_PID" 2>/dev/null; then
    wait "$FUSION_PARENT_PID"
    FUSION_EXIT=$?
fi
exit "$FUSION_EXIT"
