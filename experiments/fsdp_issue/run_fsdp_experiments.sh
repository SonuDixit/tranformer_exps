#!/usr/bin/env bash
# Run the FSDP1/FSDP2 conditional-execution experiment matrix sequentially.
# Usage: bash run_fsdp_experiments.sh
# Optional overrides:
#   CUDA_VISIBLE_DEVICES=2,3 RUN_TIMEOUT_SEC=120 DIST_TIMEOUT_SEC=45 bash run_fsdp_experiments.sh

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${PY_SCRIPT:-${SCRIPT_DIR}/fsdp_conditional_repro.py}"
LOG_ROOT="${LOG_ROOT:-${SCRIPT_DIR}/fsdp_run_logs}"
RANK_LOG_DIR="${LOG_ROOT}/rank_logs"
SUMMARY_FILE="${LOG_ROOT}/summary.txt"
RUN_TIMEOUT_SEC="${RUN_TIMEOUT_SEC:-90}"
DIST_TIMEOUT_SEC="${DIST_TIMEOUT_SEC:-35}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"

mkdir -p "$LOG_ROOT" "$RANK_LOG_DIR"
: > "$SUMMARY_FILE"

if [[ ! -f "$PY_SCRIPT" ]]; then
  echo "ERROR: Python reproducer not found: $PY_SCRIPT" >&2
  exit 2
fi

if ! command -v torchrun >/dev/null 2>&1; then
  echo "ERROR: torchrun is not on PATH. Activate the PyTorch environment first." >&2
  exit 2
fi

if ! command -v timeout >/dev/null 2>&1; then
  echo "ERROR: 'timeout' command not found. Install GNU coreutils or run on Linux." >&2
  exit 2
fi

# Fail early if the requested environment does not expose two CUDA devices.
python - <<'PY'
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA build: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Visible CUDA devices: {torch.cuda.device_count()}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise SystemExit("This test matrix requires two visible CUDA GPUs.")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
PY
if [[ $? -ne 0 ]]; then
  echo "ERROR: GPU preflight failed." >&2
  exit 2
fi

printf 'FSDP experiment run started: %s\n' "$(date -Is)" | tee -a "$SUMMARY_FILE"
printf 'Python script: %s\nCUDA_VISIBLE_DEVICES=%s\n' "$PY_SCRIPT" "$CUDA_VISIBLE_DEVICES" | tee -a "$SUMMARY_FILE"
printf 'Per-run console logs: %s\nPer-rank Python logs: %s\n\n' "$LOG_ROOT" "$RANK_LOG_DIR" | tee -a "$SUMMARY_FILE"

UNEXPECTED_FAILURES=0
RUN_INDEX=0

run_case() {
  local name="$1"
  local expectation="$2"  # pass, fail, or optional
  shift 2

  RUN_INDEX=$((RUN_INDEX + 1))
  local console_log="${LOG_ROOT}/${name}.console.log"
  local rank_log_base="${name}"
  local rc
  local status

  {
    echo
    echo "===================================================================="
    echo "[$RUN_INDEX] ${name}"
    echo "Expected command result: ${expectation}"
    echo "Command: timeout ${RUN_TIMEOUT_SEC}s torchrun --standalone --nproc_per_node=${NPROC_PER_NODE} ${PY_SCRIPT} $*"
    echo "Started: $(date -Is)"
    echo "Console log: ${console_log}"
    echo "===================================================================="
  } | tee -a "$SUMMARY_FILE"

  # stdout/stderr are captured together per experiment; Python additionally
  # writes rank-specific logs under rank_logs/.
  timeout --signal=TERM --kill-after=10s "${RUN_TIMEOUT_SEC}s" \
    torchrun \
      --standalone \
      --nnodes=1 \
      --nproc_per_node="$NPROC_PER_NODE" \
      "$PY_SCRIPT" \
      --timeout-sec "$DIST_TIMEOUT_SEC" \
      --log-dir "$RANK_LOG_DIR" \
      --run-name "$rank_log_base" \
      "$@" 2>&1 | tee "$console_log"

  # Capture torchrun/timeout's status, not tee's status.
  rc=${PIPESTATUS[0]}

  if [[ "$rc" -eq 0 ]]; then
    status="PASS (inspect numerical metrics in the logs)"
    if [[ "$expectation" == "fail" ]]; then
      status="UNEXPECTED_PASS (expected an error/validator failure)"
      UNEXPECTED_FAILURES=$((UNEXPECTED_FAILURES + 1))
    fi
  elif [[ "$expectation" == "fail" ]]; then
    status="EXPECTED_NONZERO_OR_TIMEOUT (inspect log to distinguish validator error from hang)"
  elif [[ "$expectation" == "investigate" ]]; then
    status="NONZERO_OR_TIMEOUT_OBSERVED (this case is diagnostic; inspect the log)"
  elif [[ "$expectation" == "optional" ]]; then
    status="OPTIONAL_NONZERO (API may be unavailable or test may expose a failure)"
  else
    status="FAIL_OR_TIMEOUT"
    UNEXPECTED_FAILURES=$((UNEXPECTED_FAILURES + 1))
  fi

  {
    echo "Finished: $(date -Is)"
    echo "Exit code: ${rc}"
    echo "Status: ${status}"
    echo "Rank logs: ${RANK_LOG_DIR}/${rank_log_base}.rank0.log and rank1.log"
    echo
  } | tee -a "$SUMMARY_FILE"
}

# ---------------------------------------------------------------------------
# FSDP2: baseline, potentially divergent gathers, and root-only controls.
# ---------------------------------------------------------------------------
run_case "01_fsdp2_experts_same_routing" pass \
  --api fsdp2 --wrap experts --routing same --layout same

run_case "02_fsdp2_experts_different_same_layout" pass \
  --api fsdp2 --wrap experts --routing different --layout same

run_case "03_fsdp2_experts_different_same_numel_layout" pass \
  --api fsdp2 --wrap experts --routing different --layout different_same_numel

run_case "04_fsdp2_root_different_forward_only" pass \
  --api fsdp2 --wrap root --routing different --layout same

# Backward is expected to expose rank-dependent unused-gradient participation
# in builds without zero-gradient handling enabled.
run_case "05_fsdp2_root_different_backward" investigate \
  --api fsdp2 --wrap root --routing different --layout same --backward

# This is an optional control: newer FSDP2 builds expose this setting.
run_case "06_fsdp2_root_different_backward_unused_grads" optional \
  --api fsdp2 --wrap root --routing different --layout same --backward --unused-grads

# ---------------------------------------------------------------------------
# FSDP1: baseline and execution-order validator comparison.
# ---------------------------------------------------------------------------
run_case "07_fsdp1_experts_same_routing" pass \
  --api fsdp1 --wrap experts --routing same --layout same --dist-debug off

run_case "08_fsdp1_experts_different_debug_off" pass \
  --api fsdp1 --wrap experts --routing different --layout same --dist-debug off

# FSDP1 DETAIL should detect the rank-dependent handle order on the first
# iteration. A nonzero exit is expected; inspect whether the error is the
# forward-order validator rather than a timeout.
run_case "09_fsdp1_experts_different_debug_detail" fail \
  --api fsdp1 --wrap experts --routing different --layout same --dist-debug detail

{
  echo "===================================================================="
  echo "Run matrix finished: $(date -Is)"
  echo "Experiments executed: ${RUN_INDEX}"
  echo "Unexpected failures: ${UNEXPECTED_FAILURES}"
  echo "Summary: ${SUMMARY_FILE}"
  echo "===================================================================="
} | tee -a "$SUMMARY_FILE"

if [[ "$UNEXPECTED_FAILURES" -ne 0 ]]; then
  exit 1
fi
exit 0
