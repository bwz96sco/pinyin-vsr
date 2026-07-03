#!/usr/bin/env bash
set -euo pipefail

export RUN_ID="${RUN_ID:-C15_cnvsrc_ctc_scale10k_gate}"
export TRAIN_SIZE="${TRAIN_SIZE:-10000}"
export VALID_SIZE="${VALID_SIZE:-512}"
export TEST_SIZE="${TEST_SIZE:-512}"
export EPOCHS="${EPOCHS:-25}"
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
export GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.55}"
export GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C14_cnvsrc_ctc_scale5k_gate}"
export GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.05}"
: "${GATE_BASELINE_TEST_PER:?Set GATE_BASELINE_TEST_PER from C14 gate_summary.json before launching C15.}"

exec code/pinyin-vsr/scripts/run_cnvsrc_ctc_scale_gate.sh "$@"
