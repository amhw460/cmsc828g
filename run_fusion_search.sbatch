#!/bin/bash
#SBATCH --job-name=fusion-data
#SBATCH --account=cmsc828-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=fusion-data-%j.out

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

# Keep rebuildable compiler caches off the class's shared scratch quota.
FUSION_CACHE_ROOT=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/fusion-cache.XXXXXX")
export TORCHINDUCTOR_CACHE_DIR="$FUSION_CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$FUSION_CACHE_ROOT/triton"
FUSION_PARENT_PID=
forward_stop() {
    if [ -n "$FUSION_PARENT_PID" ]; then kill -TERM "$FUSION_PARENT_PID" 2>/dev/null || true; fi
}
trap forward_stop TERM INT
trap 'rm -rf -- "$FUSION_CACHE_ROOT"' EXIT

python src/run_fusion_search.py \
    --max-configs 1000 --program-seconds 20 --worker-timeout 60 \
    --total-hours 23 --export &
FUSION_PARENT_PID=$!
set +e
wait "$FUSION_PARENT_PID"
FUSION_EXIT=$?
# A trapped signal can interrupt wait before Python has checkpointed/exited.
if kill -0 "$FUSION_PARENT_PID" 2>/dev/null; then
    wait "$FUSION_PARENT_PID"
    FUSION_EXIT=$?
fi
exit "$FUSION_EXIT"
