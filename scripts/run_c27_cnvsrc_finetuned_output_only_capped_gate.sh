#!/usr/bin/env bash
set -euo pipefail

export RUN_ID="${RUN_ID:-C27_cnvsrc_finetuned_output_only_capped_gate}"
export CHECKPOINT="${CHECKPOINT:-models/cnvsrc2023/model_avg_last5_cncvs_cnvsrc-single.pth}"
export TRAIN_SIZE="${TRAIN_SIZE:-512}"
export VALID_SIZE="${VALID_SIZE:-128}"
export TEST_SIZE="${TEST_SIZE:-128}"
export SPLIT_ROOT="${SPLIT_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128}"
export EPOCHS="${EPOCHS:-25}"
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
export TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-output_layers_only}"
export FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-9999}"
export GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.50}"
export GATE_MAX_SHORT_HYPOTHESIS_RATE="${GATE_MAX_SHORT_HYPOTHESIS_RATE:-0.20}"
export GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MIN_MEAN_HYP_REF_LENGTH_RATIO:-0.70}"
export GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO="${GATE_MAX_MEAN_HYP_REF_LENGTH_RATIO:-1.30}"
export GATE_BASELINE_NAME="${GATE_BASELINE_NAME:-C23_cnvsrc_finetuned_capped_generalization}"
export GATE_BASELINE_TEST_PER="${GATE_BASELINE_TEST_PER:-0.937211093990755}"
export GATE_MIN_ABSOLUTE_IMPROVEMENT="${GATE_MIN_ABSOLUTE_IMPROVEMENT:-0.10}"

exec code/pinyin-vsr/scripts/run_cnvsrc_ctc_scale_gate.sh "$@"
