#!/bin/bash
#SBATCH --job-name=paritybench-compile-check
#SBATCH --account=cmsc828-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=compile-check-%j.out

source /etc/profile
set -eo pipefail
module load cuda/12.3.0/gcc/11.3.0/zen2
module load pytorch/2.0.1/gcc/11.3.0/openmpi/4.1.5/cuda/12.3.0/zen2
source "$HOME/pytorch-cost-model-env/bin/activate"
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
python src/check_compilation.py --device cuda --timeout 90 --output results/compilation
