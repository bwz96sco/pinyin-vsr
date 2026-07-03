#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C1_decode_scorer_sanity}"
mkdir -p "$OUT"
date -Is > "$OUT/started_at.txt"

COMMON=(
  --cnvsrc-root code/worktrees/cnvsrc2023-pinyin
  --model-json models/mpc001_cmlr/CMLR_V_WER8.0/model.json
  --checkpoint-path runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G20_midscale_from_mpc001_base/best_valid_checkpoint.pt
  --units-path runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer/pinyin_units.txt
  --data-root runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data
  --train-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/train2048.csv
  --valid-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/valid512.csv
  --test-csv runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G00_split_audit/data/valid512.csv
  --refs-csv runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv
  --device cuda
  --seed 20260625
  --batch-size 1
  --eval-batch-size 1
  --epochs 0
  --lr 0.0005
  --weight-decay 0.0
  --grad-clip 5.0
  --freeze-encoder-epochs 999
  --trainable-scope decoder_ctc_only
  --max-frames 160
  --frame-size 88
  --video-reader opencv
  --num-workers 0
  --eval-only
  --eval-progress-every 128
)

run_variant() {
  local name="$1"
  shift
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Is)" | tee -a "$OUT/runner.log"
  ~/.local/bin/uv run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${COMMON[@]}" \
    --output-dir "$dir" \
    "$@" 2>&1 | tee "$dir/eval.log"
  printf "DONE %s %s\n" "$name" "$(date -Is)" | tee -a "$OUT/runner.log"
}

run_variant ctc_greedy --decode-mode ctc_greedy
run_variant beam_ctc1p0 --decode-mode beam --beam-size 3 --ctc-weight 1.0 --beam-maxlenratio -80
run_variant beam_ctc0p9 --decode-mode beam --beam-size 3 --ctc-weight 0.9 --beam-maxlenratio -80
run_variant beam_ctc0p7 --decode-mode beam --beam-size 3 --ctc-weight 0.7 --beam-maxlenratio -80
run_variant beam_ctc0p5 --decode-mode beam --beam-size 3 --ctc-weight 0.5 --beam-maxlenratio -80
run_variant beam_ctc0p3 --decode-mode beam --beam-size 3 --ctc-weight 0.3 --beam-maxlenratio -80

date -Is > "$OUT/finished_at.txt"
