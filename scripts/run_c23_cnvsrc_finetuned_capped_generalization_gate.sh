#!/usr/bin/env bash
set -euo pipefail

export RUN_ID="${RUN_ID:-C23_cnvsrc_finetuned_capped_generalization}"
: "${CHECKPOINT:?Set CHECKPOINT to the original C21 fine-tuned CNVSRC candidate checkpoint selected by C22.}"
export TRAIN_SIZE="${TRAIN_SIZE:-512}"
export VALID_SIZE="${VALID_SIZE:-128}"
export TEST_SIZE="${TEST_SIZE:-128}"
export SPLIT_ROOT="${SPLIT_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128}"
export EPOCHS="${EPOCHS:-40}"
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
export GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.50}"
export GATE_MAX_SHORT_HYPOTHESIS_RATE="${GATE_MAX_SHORT_HYPOTHESIS_RATE:-0.20}"
export GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO:-0.70}"
export GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO:-1.30}"
export GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C12_cnvsrc_ctc_capped_generalization}"
export GATE_BASELINE_TEST_PER="${GATE_BASELINE_TEST_PER:-0.8736196319018404}"
export GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.10}"

exec code/pinyin-vsr/scripts/run_cnvsrc_ctc_scale_gate.sh "$@"
