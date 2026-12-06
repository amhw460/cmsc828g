#!/usr/bin/env bash
# Setup, test, launch, and monitor unified fusion data collection on Lambda Cloud (A100-40GB).
# Uses latest PyTorch 2.9.1 (CUDA 12.6 + bundled Triton 3.x), bf16 corpus, and CUDA Graph replay.
#
# Usage:
#   ./run_lambda.sh setup               # Create isolated Python 3.12 venv with PyTorch 2.9.1 + cu126
#   ./run_lambda.sh test [THREADS]      # ~3.5-min multi-GPU sanity check (default COMPILE_THREADS=12)
#   ./run_lambda.sh full [THREADS]      # Full Option C run (110 GPU-hrs, 15m/workload, max 500 cfgs) in tmux
#   ./run_lambda.sh status              # Show live shard progress and GPU utilization
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv-pt29"
CORPUS_DIR="${ROOT_DIR}/data/unified-corpus"
SPLITS_DIR="${ROOT_DIR}/data/unified-splits"
RUN_NAME="${RUN_NAME:-lambda-unified-pt29-bf16-a100}"
OUT_ROOT="${ROOT_DIR}/results/${RUN_NAME}"
TMUX_SESSION="fusion-collect"

detect_hw() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Run this on a CUDA GPU instance." >&2
    exit 1
  fi
  NUM_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  NUM_CPUS="$(nproc)"
  MAX_SAFE_THREADS="$(( NUM_CPUS / NUM_GPUS ))"
  if [ "${MAX_SAFE_THREADS}" -lt 4 ]; then
    MAX_SAFE_THREADS=4
  fi
  REQUESTED_THREADS="${1:-12}"
  if [ "${REQUESTED_THREADS}" -gt "${MAX_SAFE_THREADS}" ]; then
    echo "NOTE: Clamping TORCHINDUCTOR_COMPILE_THREADS from ${REQUESTED_THREADS} -> ${MAX_SAFE_THREADS} (${NUM_CPUS} vCPUs / ${NUM_GPUS} GPUs)"
    COMPILE_THREADS="${MAX_SAFE_THREADS}"
  else
    COMPILE_THREADS="${REQUESTED_THREADS}"
  fi
}

cmd_setup() {
  echo "=== [1/4] Checking system build tools & tmux ==="
  if ! command -v g++ >/dev/null 2>&1 || ! command -v tmux >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq build-essential g++ tmux
  fi

  echo "=== [2/4] Creating isolated Python 3.12 venv at ${VENV_DIR} ==="
  if [ ! -x "${VENV_DIR}/bin/python" ]; then
    if command -v python3.12 >/dev/null 2>&1; then
      python3.12 -m venv "${VENV_DIR}"
    else
      echo "python3.12 not found on system; installing uv to provision standalone Python 3.12..."
      if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="${HOME}/.local/bin:${PATH}"
      fi
      uv venv --python 3.12 "${VENV_DIR}" --seed
    fi
  fi

  local PY="${VENV_DIR}/bin/python"
  echo "Using Python: $(${PY} --version)"

  echo "=== [3/4] Installing PyTorch 2.9.1 (cu126 + Triton 3.x) + latest official model libraries ==="
  "${PY}" -m pip install --upgrade pip -q
  "${PY}" -m pip install \
    torch==2.9.1 \
    torchvision==0.24.1 \
    torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu126
  "${PY}" -m pip install numpy einops timm transformers

  echo "=== [4/4] Verifying CUDA, versions, and unit tests ==="
  "${PY}" -c "
import torch, triton, timm, transformers, torchvision, torchaudio
assert torch.cuda.is_available(), 'CUDA unavailable!'
print('torch:', torch.__version__, '| triton:', triton.__version__, '| gpus:', torch.cuda.device_count(), '| gpu0:', torch.cuda.get_device_name(0))
print('timm:', timm.__version__, '| transformers:', transformers.__version__)
"
  "${PY}" -m unittest discover -s "${ROOT_DIR}/tests" -p "test_*.py" -v
  echo "=== Setup complete! Next: ./run_lambda.sh test 12 ==="
}

cmd_test() {
  detect_hw "${1:-12}"
  local PY="${VENV_DIR}/bin/python"
  if [ ! -x "${PY}" ]; then
    echo "ERROR: ${VENV_DIR} not found. Run './run_lambda.sh setup' first." >&2
    exit 1
  fi

  local TEST_OUT="${ROOT_DIR}/results/${RUN_NAME}-check-t${COMPILE_THREADS}"
  rm -rf "${TEST_OUT}"
  mkdir -p "${TEST_OUT}/logs"

  echo "=== Running ~3.5-min multi-GPU test across ${NUM_GPUS}x ${GPU_NAME} ==="
  echo "    CPUs: ${NUM_CPUS} | TORCHINDUCTOR_COMPILE_THREADS=${COMPILE_THREADS} | OMP_NUM_THREADS=4"
  echo "    Output: ${TEST_OUT}"

  local PIDS=()
  for ((i=0; i<NUM_GPUS; i++)); do
    local CACHE_ROOT="/tmp/fusion-cache-test-shard-${i}"
    rm -rf "${CACHE_ROOT}"
    mkdir -p "${CACHE_ROOT}/inductor" "${CACHE_ROOT}/triton" "${CACHE_ROOT}/tmp"
    (
      export CUDA_VISIBLE_DEVICES="${i}"
      export OMP_NUM_THREADS=4
      export TORCHINDUCTOR_COMPILE_THREADS="${COMPILE_THREADS}"
      export PYTHONHASHSEED=0
      export PYTHONUNBUFFERED=1
      export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/inductor"
      export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
      export TMPDIR="${CACHE_ROOT}/tmp"
      exec "${PY}" "${ROOT_DIR}/src/run_fusion_search.py" \
        --corpus "${CORPUS_DIR}" \
        --splits "${SPLITS_DIR}" \
        --output "${TEST_OUT}/shard-${i}" \
        --num-shards "${NUM_GPUS}" \
        --shard-index "${i}" \
        --relax-heuristics \
        --warmup 10 \
        --max-configs 15 \
        --program-seconds 45 \
        --worker-timeout 285 \
        --stall-timeout 240 \
        --total-hours 0.06 \
        --export
    ) > "${TEST_OUT}/logs/shard-${i}.log" 2>&1 &
    PIDS+=("$!")
  done

  echo "Spawned ${NUM_GPUS} test shards (PIDs: ${PIDS[*]}). Waiting ~3.5 min..."
  local FAILED=0
  for ((i=0; i<NUM_GPUS; i++)); do
    if ! wait "${PIDS[$i]}"; then
      echo "WARNING: shard-${i} exited non-zero! Check ${TEST_OUT}/logs/shard-${i}.log"
      FAILED=$((FAILED + 1))
    fi
  done

  echo ""
  echo "=== Test Summary (COMPILE_THREADS=${COMPILE_THREADS}) ==="
  "${PY}" - "${TEST_OUT}" "${NUM_GPUS}" <<'PYEOF'
import json, sys
from pathlib import Path
out_root, n = Path(sys.argv[1]), int(sys.argv[2])
tot_vis, tot_valid, tot_wall = 0, 0, 0.0
for i in range(n):
    sp = out_root / f"shard-{i}" / "summary.json"
    if not sp.exists():
        print(f"  shard-{i}: MISSING summary.json (check logs/shard-{i}.log)")
        continue
    s = json.loads(sp.read_text())
    vis = s.get("visited_programs", 0)
    val = s.get("valid_runtime_samples", 0)
    wall = s.get("invocation_wall_seconds", 0.0)
    rate = val / (wall / 60.0) if wall > 0 else 0.0
    tot_vis += vis
    tot_valid += val
    tot_wall = max(tot_wall, wall)
    print(f"  shard-{i}: visited={vis:2d}/{s.get('selected_programs',0)} valid_samples={val:3d} wall={wall:5.1f}s ({rate:4.1f} cfg/min) stops={s.get('stop_reasons')}")
print(f"TOTAL across {n} GPUs: visited={tot_vis} valid_samples={tot_valid} max_wall={tot_wall:.1f}s")
if tot_valid == 0:
    print("ERROR: 0 valid samples collected! Inspect shard logs/errors before launching full run.", file=sys.stderr)
    sys.exit(2)
PYEOF

  if [ "${FAILED}" -gt 0 ]; then
    echo "ERROR: ${FAILED} shard(s) failed. Inspect ${TEST_OUT}/logs/shard-*.log before launching full run." >&2
    exit 1
  fi
  echo "=== Test PASSED! Ready for: ./run_lambda.sh full ${COMPILE_THREADS} ==="
}

cmd_full() {
  detect_hw "${1:-12}"
  local PY="${VENV_DIR}/bin/python"
  if [ ! -x "${PY}" ]; then
    echo "ERROR: ${VENV_DIR} not found. Run './run_lambda.sh setup' first." >&2
    exit 1
  fi
  if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
    echo "ERROR: tmux session '${TMUX_SESSION}' is already running. Attach with: tmux attach -t ${TMUX_SESSION}" >&2
    exit 1
  fi

  # Target 110 GPU-hours total (Option C): 13.75h on 8 GPUs, 11.0h on 10 GPUs, etc.
  local TARGET_GPU_HOURS="${TARGET_GPU_HOURS:-110.0}"
  local TOTAL_HOURS
  TOTAL_HOURS="$("${PY}" -c "print(round(${TARGET_GPU_HOURS} / ${NUM_GPUS}, 2))")"
  local EST_COST
  EST_COST="$("${PY}" -c "print(f'{${TARGET_GPU_HOURS} * 1.99:.2f}')")"

  mkdir -p "${OUT_ROOT}/logs"
  echo "=== Launching FULL Option C Run in tmux session '${TMUX_SESSION}' ==="
  echo "    GPUs: ${NUM_GPUS}x ${GPU_NAME} | CPUs: ${NUM_CPUS} | TORCHINDUCTOR_COMPILE_THREADS=${COMPILE_THREADS}"
  echo "    Budget: ${TARGET_GPU_HOURS} GPU-hrs (${TOTAL_HOURS}h wall clock) | Est. Lambda cost: ~\$${EST_COST} (before credits)"
  echo "    Config: max_configs=500, program_seconds=900, worker_timeout=1140, stall_timeout=240"
  echo "    Output: ${OUT_ROOT}"

  local LAUNCHER="${OUT_ROOT}/_launch_all.sh"
  cat > "${LAUNCHER}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
PIDS=()
for ((i=0; i<${NUM_GPUS}; i++)); do
  CACHE_ROOT="/tmp/fusion-cache-full-shard-\${i}"
  mkdir -p "\${CACHE_ROOT}/inductor" "\${CACHE_ROOT}/triton" "\${CACHE_ROOT}/tmp"
  (
    export CUDA_VISIBLE_DEVICES="\${i}"
    export OMP_NUM_THREADS=4
    export TORCHINDUCTOR_COMPILE_THREADS="${COMPILE_THREADS}"
    export PYTHONHASHSEED=0
    export PYTHONUNBUFFERED=1
    export TORCHINDUCTOR_CACHE_DIR="\${CACHE_ROOT}/inductor"
    export TRITON_CACHE_DIR="\${CACHE_ROOT}/triton"
    export TMPDIR="\${CACHE_ROOT}/tmp"
    exec "${PY}" "${ROOT_DIR}/src/run_fusion_search.py" \\
      --corpus "${CORPUS_DIR}" \\
      --splits "${SPLITS_DIR}" \\
      --output "${OUT_ROOT}/shard-\${i}" \\
      --num-shards "${NUM_GPUS}" \\
      --shard-index "\${i}" \\
      --relax-heuristics \\
      --warmup 10 \\
      --max-configs 500 \\
      --program-seconds 900 \\
      --worker-timeout 1140 \\
      --stall-timeout 240 \\
      --total-hours "${TOTAL_HOURS}" \\
      --export
  ) >> "${OUT_ROOT}/logs/shard-\${i}.log" 2>&1 &
  PIDS+=("\$!")
  echo "[shard \${i}] started PID=\$! -> ${OUT_ROOT}/logs/shard-\${i}.log"
done

echo "All ${NUM_GPUS} shards running. Press Ctrl-B then D to detach safely."
FAIL=0
for ((i=0; i<${NUM_GPUS}; i++)); do
  if wait "\${PIDS[\$i]}"; then
    echo "[shard \${i}] DONE (rc=0)"
  else
    echo "[shard \${i}] EXITED NON-ZERO"
    FAIL=\$((FAIL + 1))
  fi
done
echo "=== ALL SHARDS FINISHED (failed=\${FAIL}) at \$(date) ==="
EOF
  chmod +x "${LAUNCHER}"

  tmux new-session -d -s "${TMUX_SESSION}" "bash '${LAUNCHER}'; echo 'Press Enter to close'; read"
  echo "Launched! Monitor with:"
  echo "  ./run_lambda.sh status"
  echo "  tmux attach -t ${TMUX_SESSION}   (detach with Ctrl-B then D)"
}

cmd_status() {
  echo "=== Active tmux / python shards ==="
  tmux ls 2>/dev/null || echo "  (no tmux sessions)"
  pgrep -af "run_fusion_search.py" | head -n 20 || echo "  (no active run_fusion_search.py processes)"
  echo ""
  echo "=== GPU Utilization ==="
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
  echo ""
  echo "=== Shard Progress (${OUT_ROOT}) ==="
  local PY="${VENV_DIR}/bin/python"
  if [ ! -x "${PY}" ]; then PY="python3"; fi
  "${PY}" - "${OUT_ROOT}" <<'PYEOF'
import json, sys
from pathlib import Path
out_root = Path(sys.argv[1])
if not out_root.exists():
    print("  No output directory yet.")
    sys.exit(0)
tot_sel = tot_vis = tot_term = tot_valid = 0
for shard_dir in sorted(out_root.glob("shard-*")):
    sp = shard_dir / "summary.json"
    if not sp.exists():
        print(f"  {shard_dir.name}: initializing / preflight...")
        continue
    s = json.loads(sp.read_text())
    sel = s.get("selected_programs", 0)
    vis = s.get("visited_programs", 0)
    term = s.get("terminal_programs", 0)
    val = s.get("valid_runtime_samples", 0)
    hrs = s.get("invocation_wall_seconds", 0.0) / 3600.0
    tot_sel += sel; tot_vis += vis; tot_term += term; tot_valid += val
    print(f"  {shard_dir.name}: visited={vis:3d}/{sel:3d} terminal={term:3d} valid_cfgs={val:5d} elapsed={hrs:4.2f}h")
print(f"  TOTAL: visited={tot_vis}/{tot_sel} terminal={tot_term} valid_cfgs={tot_valid}")
PYEOF
}

case "${1:-}" in
  setup)  cmd_setup ;;
  test)   cmd_test "${2:-12}" ;;
  full)   cmd_full "${2:-12}" ;;
  status) cmd_status ;;
  *)
    echo "Usage: $0 {setup|test [THREADS]|full [THREADS]|status}"
    exit 1
    ;;
esac
