#!/usr/bin/env bash
set -euo pipefail

export RUN_ID="${RUN_ID:-C18_cnvsrc_frozen_output_head_gate}"
export TRAIN_SIZE="${TRAIN_SIZE:-2048}"
export VALID_SIZE="${VALID_SIZE:-256}"
export TEST_SIZE="${TEST_SIZE:-256}"
export EPOCHS="${EPOCHS:-25}"
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
export TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-output_layers_only}"
export FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-9999}"
export GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.75}"
export GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C12_cnvsrc_ctc_capped_generalization}"
export GATE_BASELINE_TEST_PER="${GATE_BASELINE_TEST_PER:-0.8736196319018404}"
export GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.10}"

exec code/pinyin-vsr/scripts/run_cnvsrc_ctc_scale_gate.sh "$@"
