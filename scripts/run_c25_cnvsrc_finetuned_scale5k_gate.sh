#!/usr/bin/env bash
set -euo pipefail

export RUN_ID="${RUN_ID:-C25_cnvsrc_finetuned_scale5k_gate}"
: "${CHECKPOINT:?Set CHECKPOINT to the original C21 fine-tuned CNVSRC candidate checkpoint selected by C22/C23.}"
: "${GATE_BASELINE_TEST_PER:?Set GATE_BASELINE_TEST_PER from C24 gate_summary.json before launching C25.}"
export TRAIN_SIZE="${TRAIN_SIZE:-5000}"
export VALID_SIZE="${VALID_SIZE:-512}"
export TEST_SIZE="${TEST_SIZE:-512}"
export EPOCHS="${EPOCHS:-20}"
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
export GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.50}"
export GATE_MAX_SHORT_HYPOTHESIS_RATE="${GATE_MAX_SHORT_HYPOTHESIS_RATE:-0.20}"
export GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO:-0.70}"
export GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO:-1.30}"
export GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C24_cnvsrc_finetuned_midscale_gate}"
export GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.02}"

exec code/pinyin-vsr/scripts/run_cnvsrc_ctc_scale_gate.sh "$@"
