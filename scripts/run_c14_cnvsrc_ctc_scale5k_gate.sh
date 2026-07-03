#!/usr/bin/env bash
set -euo pipefail

export RUN_ID="${RUN_ID:-C14_cnvsrc_ctc_scale5k_gate}"
export TRAIN_SIZE="${TRAIN_SIZE:-5000}"
export VALID_SIZE="${VALID_SIZE:-512}"
export TEST_SIZE="${TEST_SIZE:-512}"
export EPOCHS="${EPOCHS:-20}"
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
export GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.65}"
export GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C13_cnvsrc_ctc_midscale_data_gate}"
export GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.05}"
: "${GATE_BASELINE_TEST_PER:?Set GATE_BASELINE_TEST_PER from C13 gate_summary.json before launching C14.}"

exec code/pinyin-vsr/scripts/run_cnvsrc_ctc_scale_gate.sh "$@"
