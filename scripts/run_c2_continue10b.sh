#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C2_train_subset_learnability}"
DIR="$OUT/same64_continue10b"
mkdir -p "$DIR"
printf "START same64_continue10b %s\n" "$(date -Is)" | tee -a "$OUT/runner.log"

~/.local/bin/uv run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  --cnvsrc-root code/worktrees/cnvsrc2023-pinyin \
  --model-json models/mpc001_cmlr/CMLR_V_WER8.0/model.json \
  --checkpoint-path "$OUT/same64_continue20/best_valid_checkpoint.pt" \
  --units-path runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer/pinyin_units.txt \
  --data-root runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data \
  --train-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/train2048.csv \
  --valid-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/train2048.csv \
  --test-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/train2048.csv \
  --refs-csv runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv \
  --output-dir "$DIR" \
  --device cuda \
  --seed 20260625 \
  --batch-size 1 \
  --eval-batch-size 1 \
  --epochs 10 \
  --lr 0.0005 \
  --mtlalpha 0.1 \
  --weight-decay 0.0 \
  --grad-clip 5.0 \
  --freeze-encoder-epochs 999 \
  --trainable-scope decoder_ctc_only \
  --max-train-samples 64 \
  --max-valid-samples 64 \
  --max-test-samples 64 \
  --max-frames 160 \
  --frame-size 88 \
  --video-reader opencv \
  --num-workers 0 \
  --eval-every-epochs 2 \
  --decode-mode beam \
  --beam-size 3 \
  --ctc-weight 0.3 \
  --beam-maxlenratio -80 \
  --save-best-checkpoint \
  --test-best-checkpoint 2>&1 | tee "$DIR/train.log"

printf "DONE same64_continue10b %s\n" "$(date -Is)" | tee -a "$OUT/runner.log"
date -Is > "$OUT/finished_continue10b_at.txt"
