#!/usr/bin/env bash
# Run FSDP2 nested-expert backward/gradient comparisons on exactly 2 GPUs.
#
# Usage:
#   bash run_fsdp2_expert_gradient_test.sh
#
# Optional environment overrides:
#   CUDA_VISIBLE_DEVICES=0,1 RUN_TIMEOUT_SEC=120 DIST_TIMEOUT_SEC=45 \
#     LOG_ROOT=/workspace/fsdp_issue/gradient_test_logs \
#     bash run_fsdp2_expert_gradient_test.sh
#
# Logs written:
#   LOG_ROOT/summary_<timestamp>.txt
#   LOG_ROOT/preflight_<timestamp>.log
#   LOG_ROOT/console/<run-name>.console.log
#   LOG_ROOT/rank_logs/<run-name>.rank0.log and rank1.log

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${PY_SCRIPT:-${SCRIPT_DIR}/fsdp2_expert_gradient_test.py}"
LOG_ROOT="${LOG_ROOT:-${SCRIPT_DIR}/fsdp2_gradient_test_logs}"
RANK_LOG_DIR="${LOG_ROOT}/rank_logs"
CONSOLE_LOG_DIR="${LOG_ROOT}/console"
RUN_TIMEOUT_SEC="${RUN_TIMEOUT_SEC:-90}"
DIST_TIMEOUT_SEC="${DIST_TIMEOUT_SEC:-45}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY_FILE="${LOG_ROOT}/summary_${RUN_STAMP}.txt"
PREFLIGHT_FILE="${LOG_ROOT}/preflight_${RUN_STAMP}.log"

export CUDA_VISIBLE_DEVICES
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"

mkdir -p "$LOG_ROOT" "$RANK_LOG_DIR" "$CONSOLE_LOG_DIR"

if [[ ! -f "$PY_SCRIPT" ]]; then
  echo "ERROR: Python test script not found: $PY_SCRIPT" >&2
  exit 2
fi
if ! command -v torchrun >/dev/null 2>&1; then
  echo "ERROR: torchrun is not on PATH. Activate the PyTorch environment first." >&2
  exit 2
fi
if ! command -v timeout >/dev/null 2>&1; then
  echo "ERROR: 'timeout' command not found. Install GNU coreutils." >&2
  exit 2
fi

{
  echo "FSDP2 gradient test preflight: $(date -Is)"
  echo "Host: $(hostname)"
  echo "Python: $(command -v python)"
  echo "torchrun: $(command -v torchrun)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  python - <<'PY'
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA build: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Visible CUDA devices: {torch.cuda.device_count()}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise SystemExit("This test requires two visible CUDA GPUs.")
for index in range(torch.cuda.device_count()):
    print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
PY
} 2>&1 | tee "$PREFLIGHT_FILE"
PREFLIGHT_RC=${PIPESTATUS[0]}
if [[ "$PREFLIGHT_RC" -ne 0 ]]; then
  echo "ERROR: preflight failed. See $PREFLIGHT_FILE" >&2
  exit 2
fi

{
  echo "FSDP2 gradient test suite started: $(date -Is)"
  echo "Python test: $PY_SCRIPT"
  echo "Log root: $LOG_ROOT"
  echo "Rank logs: $RANK_LOG_DIR"
  echo "Console logs: $CONSOLE_LOG_DIR"
  echo "Summary: $SUMMARY_FILE"
  echo "Run timeout: ${RUN_TIMEOUT_SEC}s; process-group timeout: ${DIST_TIMEOUT_SEC}s"
  echo
} | tee "$SUMMARY_FILE"

RUN_INDEX=0
UNEXPECTED_FAILURES=0
DIAGNOSTIC_MISMATCHES=0

run_case() {
  local case_name="$1"
  local expectation="$2"  # match | diagnostic | optional_match
  shift 2

  RUN_INDEX=$((RUN_INDEX + 1))
  local run_name="${RUN_STAMP}_${case_name}"
  local console_log="${CONSOLE_LOG_DIR}/${run_name}.console.log"
  local rc
  local status

  {
    echo
    echo "======================================================================"
    echo "[${RUN_INDEX}] ${case_name}"
    echo "Expectation: ${expectation}"
    echo "Run name: ${run_name}"
    echo "Command: timeout ${RUN_TIMEOUT_SEC}s torchrun --standalone --nproc_per_node=${NPROC_PER_NODE} ${PY_SCRIPT} --timeout-sec ${DIST_TIMEOUT_SEC} --log-dir ${RANK_LOG_DIR} --run-name ${run_name} --fail-on-mismatch $*"
    echo "Started: $(date -Is)"
    echo "Console log: ${console_log}"
    echo "======================================================================"
  } | tee -a "$SUMMARY_FILE"

  timeout --signal=TERM --kill-after=10s "${RUN_TIMEOUT_SEC}s" \
    torchrun \
      --standalone \
      --nnodes=1 \
      --nproc_per_node="$NPROC_PER_NODE" \
      "$PY_SCRIPT" \
      --timeout-sec "$DIST_TIMEOUT_SEC" \
      --log-dir "$RANK_LOG_DIR" \
      --run-name "$run_name" \
      --fail-on-mismatch \
      "$@" 2>&1 | tee "$console_log"
  rc=${PIPESTATUS[0]}

  if [[ "$rc" -eq 0 ]]; then
    status="COMPLETED: forward-oracle backward/parameter-update comparison matched"
    if [[ "$expectation" == "match" || "$expectation" == "optional_match" ]]; then
      :
    else
      status="COMPLETED_WITHOUT_BACKWARD_MISMATCH: inspect clean-reference result for forward-only corruption"
    fi
  elif grep -q "set_reduce_scatter_unused_params()" "$console_log" && [[ "$expectation" == "optional_match" ]]; then
    status="OPTIONAL_CONTROL_SKIPPED: this PyTorch build does not expose set_reduce_scatter_unused_params()"
  elif grep -q "BACKWARD_PATH_RESULT: MISMATCH" "$console_log"; then
    status="NUMERICAL_BACKWARD_MISMATCH: test completed; inspect per-parameter gradient and update comparisons"
    DIAGNOSTIC_MISMATCHES=$((DIAGNOSTIC_MISMATCHES + 1))
    if [[ "$expectation" == "match" || "$expectation" == "optional_match" ]]; then
      UNEXPECTED_FAILURES=$((UNEXPECTED_FAILURES + 1))
    fi
  elif [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
    status="TIMEOUT_OR_KILL: inspect console and rank logs"
    UNEXPECTED_FAILURES=$((UNEXPECTED_FAILURES + 1))
  else
    status="RUNTIME_FAILURE: exit_code=${rc}; inspect console and rank logs"
    UNEXPECTED_FAILURES=$((UNEXPECTED_FAILURES + 1))
  fi

  {
    echo "Finished: $(date -Is)"
    echo "Exit code: ${rc}"
    echo "Status: ${status}"
    echo "Rank logs: ${RANK_LOG_DIR}/${run_name}.rank0.log and ${RANK_LOG_DIR}/${run_name}.rank1.log"
    echo
  } | tee -a "$SUMMARY_FILE"
}

# Same route on both ranks: sanity check for nested expert wrapping.
run_case "00_experts_same_route_baseline" match \
  --wrap experts --routing same --layout same

# Main reproductions: rank 0 executes M1, rank 1 executes M2.
run_case "01_experts_different_same_layout" diagnostic \
  --wrap experts --routing different --layout same

run_case "02_experts_different_same_numel_layout" diagnostic \
  --wrap experts --routing different --layout different_same_numel

# Single-root control. The optional unused-grad setting makes the root group
# explicitly include parameters unused by one rank on this backward pass.
run_case "03_root_different_unused_grads_control" optional_match \
  --wrap root --routing different --layout same --unused-grads

{
  echo "======================================================================"
  echo "FSDP2 gradient test suite finished: $(date -Is)"
  echo "Cases executed: ${RUN_INDEX}"
  echo "Diagnostic backward mismatches: ${DIAGNOSTIC_MISMATCHES}"
  echo "Unexpected failures: ${UNEXPECTED_FAILURES}"
  echo "Summary file: ${SUMMARY_FILE}"
  echo "======================================================================"
} | tee -a "$SUMMARY_FILE"

if [[ "$UNEXPECTED_FAILURES" -ne 0 ]]; then
  exit 1
fi
exit 0
