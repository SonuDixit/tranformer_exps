#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/fsdp_gradient_compare.py"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
RUN_TIMEOUT_SEC="${RUN_TIMEOUT_SEC:-100}"
DIST_TIMEOUT_SEC="${DIST_TIMEOUT_SEC:-60}"
GRAD_TOL="${GRAD_TOL:-1e-5}"
LOG_ROOT="${LOG_ROOT:-${SCRIPT_DIR}/fsdp_gradient_logs}"
RANK_LOG_DIR="${LOG_ROOT}/rank_logs"
SUMMARY_FILE="${LOG_ROOT}/summary.txt"
UNEXPECTED=0

mkdir -p "$RANK_LOG_DIR"
: > "$SUMMARY_FILE"

if [[ "$NPROC_PER_NODE" != "2" ]]; then
  echo "This reproducer requires NPROC_PER_NODE=2; got ${NPROC_PER_NODE}" >&2
  exit 2
fi
if ! command -v torchrun >/dev/null 2>&1; then
  echo "torchrun not found in PATH" >&2
  exit 2
fi

run_case() {
  local name="$1"
  local expected="$2"
  shift 2
  local console_log="${LOG_ROOT}/${name}.console.log"
  local rc=0
  local result="UNKNOWN"

  echo "================================================================" | tee -a "$SUMMARY_FILE"
  echo "${name}" | tee -a "$SUMMARY_FILE"
  echo "Expected gradient comparison: ${expected}" | tee -a "$SUMMARY_FILE"
  echo "Command: torchrun --standalone --nproc_per_node=2 ${PY_SCRIPT} --timeout-sec ${DIST_TIMEOUT_SEC} --grad-tol ${GRAD_TOL} --log-dir ${RANK_LOG_DIR} --run-name ${name} $*" | tee -a "$SUMMARY_FILE"
  echo "Started: $(date -Is)" | tee -a "$SUMMARY_FILE"

  set +e
  timeout --signal=TERM --kill-after=10s "${RUN_TIMEOUT_SEC}s" \
    torchrun --standalone --nnodes=1 --nproc_per_node=2 \
      "$PY_SCRIPT" \
      --timeout-sec "$DIST_TIMEOUT_SEC" \
      --grad-tol "$GRAD_TOL" \
      --log-dir "$RANK_LOG_DIR" \
      --run-name "$name" \
      --fail-on-mismatch \
      "$@" 2>&1 | tee "$console_log"
  rc=${PIPESTATUS[0]}
  set -e

  if grep -q 'GRADIENT_COMPARISON_RESULT: MATCH' "$RANK_LOG_DIR/${name}.rank0.log" 2>/dev/null; then
    result="MATCH"
  elif grep -q 'GRADIENT_COMPARISON_RESULT: MISMATCH' "$RANK_LOG_DIR/${name}.rank0.log" 2>/dev/null; then
    result="MISMATCH"
  elif [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
    result="TIMEOUT"
  else
    result="CRASH_OR_COLLECTIVE_ERROR"
  fi

  echo "Finished: $(date -Is)" | tee -a "$SUMMARY_FILE"
  echo "Exit code: ${rc}" | tee -a "$SUMMARY_FILE"
  echo "Observed gradient comparison: ${result}" | tee -a "$SUMMARY_FILE"
  echo "Console log: ${console_log}" | tee -a "$SUMMARY_FILE"
  echo "Rank logs: ${RANK_LOG_DIR}/${name}.rank0.log and rank1.log" | tee -a "$SUMMARY_FILE"

  if [[ "$expected" == "MATCH" && "$result" != "MATCH" ]]; then
    echo "STATUS: UNEXPECTED" | tee -a "$SUMMARY_FILE"
    UNEXPECTED=$((UNEXPECTED + 1))
  elif [[ "$expected" == "MISMATCH" && "$result" == "MISMATCH" ]]; then
    echo "STATUS: EXPECTED_MISMATCH_DETECTED" | tee -a "$SUMMARY_FILE"
  elif [[ "$expected" == "MISMATCH" && "$result" != "MISMATCH" ]]; then
    echo "STATUS: UNEXPECTED (${result})" | tee -a "$SUMMARY_FILE"
    UNEXPECTED=$((UNEXPECTED + 1))
  else
    echo "STATUS: ${result}" | tee -a "$SUMMARY_FILE"
  fi
  echo | tee -a "$SUMMARY_FILE"
}

# Same route: M1 contributes on both ranks; M2's expected gradient is zero.
run_case "01_same_route_no_unused_option" MATCH \
  --routing same --layout same

# Different routes: reference expects nonzero averaged gradients for both experts.
# Without zero-fill, the selected parameter lists can have different identities.
run_case "02_different_routes_no_unused_option" MISMATCH \
  --routing different --layout same

# Zero-fill should make both ranks reduce the same ordered parameter set.
run_case "03_different_routes_with_unused_option" MATCH \
  --routing different --layout same --unused-grads

# Optional extension: same aggregate numel but different per-parameter segmentation.
run_case "04_different_routes_same_total_numel_with_unused_option" MATCH \
  --routing different --layout different_same_numel --unused-grads

{
  echo "================================================================"
  echo "Gradient comparison matrix finished: $(date -Is)"
  echo "Unexpected results: ${UNEXPECTED}"
  echo "Summary: ${SUMMARY_FILE}"
  echo "Rank logs: ${RANK_LOG_DIR}"
  echo "================================================================"
} | tee -a "$SUMMARY_FILE"

if [[ "$UNEXPECTED" -ne 0 ]]; then
  exit 1
fi
exit 0
