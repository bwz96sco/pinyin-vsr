#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/C73B_mpc001_controls}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/agentic_rl/vllm_qwen_env}"
UV="${UV:-$PYTHON_ENV/bin/uv}"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

COMMON=(
  --cnvsrc-root code/worktrees/cnvsrc2023-pinyin
  --model-json models/mpc001_cmlr/CMLR_V_WER8.0/model.json
  --units-path runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer/pinyin_units.txt
  --data-root runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data
  --train-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/train30341.csv
  --valid-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/train30341.csv
  --test-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/train30341.csv
  --refs-csv runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv
  --checkpoint-path models/mpc001_cmlr/CMLR_V_WER8.0/model.pth
  --device cuda
  --seed 20260630
  --batch-size 1
  --eval-batch-size 1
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
  --mtlalpha 0.1
  --weight-decay 0.0
  --grad-clip 5.0
  --eval-every-epochs 2
  --save-best-checkpoint
  --test-best-checkpoint
)

run_py() {
  source "$PYTHON_ENV/bin/activate"
  if [ ! -x "$UV" ]; then
    UV="$(command -v uv)"
  fi
  "$UV" run --active --no-sync --no-project "$@"
}

run_variant() {
  local name="$1"
  shift
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  run_py python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${COMMON[@]}" \
    "$@" \
    --output-dir "$dir" 2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

run_variant same64_frozen_decoder_ctc_control \
  --epochs 8 \
  --lr 0.0005 \
  --freeze-encoder-epochs 999 \
  --trainable-scope decoder_ctc_only

run_variant same64_unfreeze_all_lr5e5_control \
  --epochs 10 \
  --lr 0.00005 \
  --freeze-encoder-epochs 0 \
  --trainable-scope all

date -Iseconds > "$OUT/finished_at.txt"
echo '{"status":"completed_controls","next_action":"summarize C73B and decide C73C"}' > "$OUT/gate_summary.json"
