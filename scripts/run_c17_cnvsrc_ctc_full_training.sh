#!/usr/bin/env bash
set -euo pipefail

: "${C16_PREFLIGHT_PASSED:?Set C16_PREFLIGHT_PASSED=1 only after C16_full_training_preflight passes.}"
if [[ "$C16_PREFLIGHT_PASSED" != "1" ]]; then
  printf "C16_PREFLIGHT_PASSED must equal 1\n" >&2
  exit 2
fi
: "${GATE_BASELINE_TEST_PER:?Set GATE_BASELINE_TEST_PER from C15 gate_summary.json before launching C17.}"

export RUN_ID="${RUN_ID:-C17_full_training_launch}"
export TRAIN_SIZE="${TRAIN_SIZE:-30341}"
export VALID_SIZE="${VALID_SIZE:-1959}"
export TEST_SIZE="${TEST_SIZE:-3908}"
export EPOCHS="${EPOCHS:-30}"
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
export GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.50}"
export GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C15_cnvsrc_ctc_scale10k_gate}"
export GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.03}"

exec code/pinyin-vsr/scripts/run_cnvsrc_ctc_scale_gate.sh "$@"
