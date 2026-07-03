#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4b_decoder_objective_route_redesign}"
SRC="${SRC:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4_cmlr_source_domain_control}"
MAN="$SRC/C00_cmlr_pinyin_manifest"
UV="${UV:-$HOME/.local/bin/uv}"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

COMMON=(
  --cnvsrc-root code/worktrees/cnvsrc2023-pinyin
  --model-json models/mpc001_cmlr/CMLR_V_WER8.0/model.json
  --units-path "$MAN/tokenizer/pinyin_units.txt"
  --data-root "$MAN/cnvsrc_data"
  --train-csv "$MAN/cnvsrc_data/cmlr_pinyin/same64.csv"
  --valid-csv "$MAN/cnvsrc_data/cmlr_pinyin/same64.csv"
  --test-csv "$MAN/cnvsrc_data/cmlr_pinyin/same64.csv"
  --refs-csv "$MAN/pinyin_refs.csv"
  --device cuda
  --seed 20260625
  --batch-size 1
  --eval-batch-size 1
  --weight-decay 0.0
  --grad-clip 5.0
  --max-train-samples 64
  --max-valid-samples 64
  --max-test-samples 64
  --max-frames 160
  --frame-size 88
  --video-reader opencv
  --num-workers 0
)

eval_variant() {
  local name="$1"
  local decode_mode="$2"
  local ctc_weight="$3"
  local checkpoint="$4"
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  "$UV" run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${COMMON[@]}" \
    --checkpoint-path "$checkpoint" \
    --eval-only \
    --mtlalpha 0.1 \
    --decode-mode "$decode_mode" \
    --beam-size 3 \
    --ctc-weight "$ctc_weight" \
    --beam-maxlenratio -80 \
    --output-dir "$dir" 2>&1 | tee "$dir/eval.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

train_variant() {
  local name="$1"
  local checkpoint="$2"
  local epochs="$3"
  local eval_every="$4"
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  "$UV" run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${COMMON[@]}" \
    --checkpoint-path "$checkpoint" \
    --epochs "$epochs" \
    --eval-every-epochs "$eval_every" \
    --lr 0.0005 \
    --mtlalpha 1.0 \
    --freeze-encoder-epochs 999 \
    --trainable-scope decoder_ctc_only \
    --decode-mode ctc_greedy \
    --beam-size 3 \
    --ctc-weight 1.0 \
    --beam-maxlenratio -80 \
    --save-best-checkpoint \
    --test-best-checkpoint \
    --output-dir "$dir" 2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

BEST="$SRC/cmlr_same64_frozen_continue20/best_valid_checkpoint.pt"
eval_variant eval_cmlr_best_ctc_greedy ctc_greedy 1.0 "$BEST"
eval_variant eval_cmlr_best_beam_ctc1 beam 1.0 "$BEST"
eval_variant eval_cmlr_best_beam_ctc03 beam 0.3 "$BEST"

train_variant cmlr_same64_ctc_only_base30 models/mpc001_cmlr/CMLR_V_WER8.0/model.pth 30 5
train_variant cmlr_same64_ctc_only_continue20 "$OUT/cmlr_same64_ctc_only_base30/best_valid_checkpoint.pt" 20 2

"$UV" run python code/pinyin-vsr/scripts/diagnose_trainfit_predictions.py \
  --input-root "$OUT" \
  --output-dir "$OUT/diagnosis" \
  --pass-per 0.20 || true

date -Iseconds > "$OUT/finished_at.txt"
