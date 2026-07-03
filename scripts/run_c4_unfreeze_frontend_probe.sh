#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4_checkpoint_frontend_selection}"
UV="${UV:-$HOME/.local/bin/uv}"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

COMMON=(
  --cnvsrc-root code/worktrees/cnvsrc2023-pinyin
  --model-json models/mpc001_cmlr/CMLR_V_WER8.0/model.json
  --units-path runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer/pinyin_units.txt
  --data-root runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data
  --train-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/train2048.csv
  --valid-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/train2048.csv
  --test-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/train2048.csv
  --refs-csv runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv
  --device cuda
  --seed 20260625
  --batch-size 1
  --eval-batch-size 1
  --epochs 10
  --eval-every-epochs 2
  --lr 0.00005
  --mtlalpha 0.1
  --weight-decay 0.0
  --grad-clip 5.0
  --freeze-encoder-epochs 0
  --trainable-scope all
  --max-train-samples 64
  --max-valid-samples 64
  --max-test-samples 64
  --max-frames 160
  --frame-size 88
  --video-reader opencv
  --num-workers 0
  --decode-mode beam
  --beam-size 3
  --ctc-weight 0.3
  --beam-maxlenratio -80
  --save-best-checkpoint
  --test-best-checkpoint
)

RUN_DIR="$OUT/same64_unfreeze_all10_lr5e-5_from_c2_continue20"
mkdir -p "$RUN_DIR"
printf "START same64_unfreeze_all10_lr5e-5_from_c2_continue20 %s\n" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
"$UV" run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${COMMON[@]}" \
  --checkpoint-path runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C2_train_subset_learnability/same64_continue20/best_valid_checkpoint.pt \
  --output-dir "$RUN_DIR" 2>&1 | tee "$RUN_DIR/train.log"
printf "DONE same64_unfreeze_all10_lr5e-5_from_c2_continue20 %s\n" "$(date -Iseconds)" | tee -a "$OUT/runner.log"

"$UV" run python code/pinyin-vsr/scripts/diagnose_trainfit_predictions.py \
  --input-root "$OUT" \
  --output-dir "$OUT/diagnosis" \
  --pass-per 0.20 || true

date -Iseconds > "$OUT/finished_at.txt"
