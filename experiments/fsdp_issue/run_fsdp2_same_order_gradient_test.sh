#!/usr/bin/env bash
# Run nested-FSDP2 execution-order controls on exactly two CUDA GPUs.
# Same order: both ranks execute M1 then M2.
# Rank-reverse: rank 0 executes M1 then M2; rank 1 executes M2 then M1.
# In both cases rank 0's loss uses M1, rank 1's loss uses M2, and
# unused-parameter reduction is enabled.
#
# Usage:
#   bash run_fsdp2_same_order_gradient_test.sh
#
# Optional overrides:
#   CUDA_VISIBLE_DEVICES=0,1 RUN_TIMEOUT_SEC=120 DIST_TIMEOUT_SEC=45 \
#     LOG_ROOT=/workspace/fsdp_issue/fsdp2_same_order_logs \
#     bash run_fsdp2_same_order_gradient_test.sh

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${PY_SCRIPT:-${SCRIPT_DIR}/fsdp2_same_order_gradient_test.py}"
LOG_ROOT="${LOG_ROOT:-${SCRIPT_DIR}/fsdp2_same_order_logs}"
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
  echo "FSDP2 execution-order control preflight: $(date -Is)"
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
  echo "FSDP2 execution-order control suite started: $(date -Is)"
  echo "Python test: $PY_SCRIPT"
  echo "Log root: $LOG_ROOT"
  echo "Rank logs: $RANK_LOG_DIR"
  echo "Console logs: $CONSOLE_LOG_DIR"
  echo "Summary: $SUMMARY_FILE"
  echo "Run timeout: ${RUN_TIMEOUT_SEC}s; process-group timeout: ${DIST_TIMEOUT_SEC}s"
  echo "Cases: same order and rank-reversed order, for both expert layouts"
  echo "Unused-gradient handling: enabled"
  echo
} | tee "$SUMMARY_FILE"

RUN_INDEX=0
FAILURES=0

run_case() {
  local layout="$1"
  local execution_order="$2"
  local case_name="${execution_order}_${layout}_unused_grads"
  local result_tag
  local expected_result
  if [[ "$execution_order" == "same" ]]; then
    result_tag="SAME_ORDER_CONTROL_RESULT"
    expected_result="MATCH"
  else
    result_tag="REVERSE_ORDER_CONTROL_RESULT"
    expected_result="MISMATCH"
  fi
  RUN_INDEX=$((RUN_INDEX + 1))
  local run_name="${RUN_STAMP}_${case_name}"
  local console_log="${CONSOLE_LOG_DIR}/${run_name}.console.log"
  local rc
  local status

  {
    echo
    echo "======================================================================"
    echo "[${RUN_INDEX}] ${case_name}"
    echo "Expected: ${result_tag}: ${expected_result}"
    echo "Run name: ${run_name}"
    echo "Command: timeout ${RUN_TIMEOUT_SEC}s torchrun --standalone --nproc_per_node=${NPROC_PER_NODE} ${PY_SCRIPT} --timeout-sec ${DIST_TIMEOUT_SEC} --log-dir ${RANK_LOG_DIR} --run-name ${run_name} --fail-on-mismatch --wrap experts --routing different --execution-order ${execution_order} --layout ${layout} --unused-grads"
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
      --wrap experts \
      --routing different \
      --execution-order "$execution_order" \
      --layout "$layout" \
      --unused-grads \
      2>&1 | tee "$console_log"
  rc=${PIPESTATUS[0]}

  if [[ "$execution_order" == "same" ]]; then
    if [[ "$rc" -eq 0 ]] && grep -q "${result_tag}: MATCH" "$console_log"; then
      status="PASS: same-order forward, gradient, and parameter-update checks matched"
    elif grep -q "${result_tag}: MISMATCH" "$console_log"; then
      status="UNEXPECTED_NUMERICAL_MISMATCH: same-order control did not match"
      FAILURES=$((FAILURES + 1))
    elif [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
      status="TIMEOUT_OR_KILL: inspect console and rank logs"
      FAILURES=$((FAILURES + 1))
    else
      status="RUNTIME_FAILURE: exit_code=${rc}; inspect console and rank logs"
      FAILURES=$((FAILURES + 1))
    fi
  else
    if grep -q "${result_tag}: MISMATCH" "$console_log"; then
      status="EXPECTED_REPRODUCTION: rank-reversed execution produced a numerical mismatch"
    elif [[ "$rc" -eq 0 ]] && grep -q "${result_tag}: MATCH" "$console_log"; then
      status="UNEXPECTED_PASS: rank-reversed execution did not reproduce a mismatch"
      FAILURES=$((FAILURES + 1))
    elif [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
      status="TIMEOUT_OR_KILL: rank-reversed execution did not complete; inspect collective logs"
      FAILURES=$((FAILURES + 1))
    else
      status="RUNTIME_FAILURE: exit_code=${rc}; inspect console and rank logs"
      FAILURES=$((FAILURES + 1))
    fi
  fi

  {
    echo "Finished: $(date -Is)"
    echo "Exit code: ${rc}"
    echo "Status: ${status}"
    echo "Rank logs: ${RANK_LOG_DIR}/${run_name}.rank0.log and ${RANK_LOG_DIR}/${run_name}.rank1.log"
    echo
  } | tee -a "$SUMMARY_FILE"
}

run_case "same" "same"
run_case "same" "rank_reverse"
run_case "different_same_numel" "same"
run_case "different_same_numel" "rank_reverse"

{
  echo "======================================================================"
  echo "FSDP2 execution-order control suite finished: $(date -Is)"
  echo "Cases executed: ${RUN_INDEX}"
  echo "Failures: ${FAILURES}"
  echo "Summary file: ${SUMMARY_FILE}"
  echo "======================================================================"
} | tee -a "$SUMMARY_FILE"

if [[ "$FAILURES" -ne 0 ]]; then
  exit 1
fi
exit 0
