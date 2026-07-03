#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/C73C_mpc001_scope_sweep}"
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
  --valid-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/valid1959.csv
  --test-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/valid1959.csv
  --refs-csv runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv
  --checkpoint-path models/mpc001_cmlr/CMLR_V_WER8.0/model.pth
  --device cuda
  --seed 20260630
  --batch-size 1
  --eval-batch-size 1
  --max-train-samples 2048
  --max-valid-samples 512
  --max-test-samples 512
  --max-frames 200
  --frame-size 88
  --video-reader opencv
  --num-workers 0
  --decode-mode ctc_greedy
  --mtlalpha 0.3
  --weight-decay 0.03
  --grad-clip 5.0
  --eval-every-epochs 1
  --save-best-checkpoint
  --test-best-checkpoint
  --freeze-batchnorm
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
  local gpu="$2"
  shift 2
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s gpu=%s %s\n" "$name" "$gpu" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  CUDA_VISIBLE_DEVICES="$gpu" run_py python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    "${COMMON[@]}" \
    "$@" \
    --output-dir "$dir" 2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

run_variant valid512_top2_ctc_only 0 \
  --epochs 6 \
  --optimizer-profile c69_layerwise \
  --lr 0.0001 \
  --frontend-lr 0.00001 \
  --encoder-bottom-lr 0.00002 \
  --encoder-middle-lr 0.00005 \
  --encoder-top-lr 0.0001 \
  --head-lr 0.0002 \
  --trainable-scope top2_ctc_only \
  --freeze-encoder-epochs 0

run_variant valid512_full_low_lr 1 \
  --epochs 6 \
  --optimizer-profile c69_layerwise \
  --lr 0.00005 \
  --frontend-lr 0.000005 \
  --encoder-bottom-lr 0.00001 \
  --encoder-middle-lr 0.000025 \
  --encoder-top-lr 0.00005 \
  --head-lr 0.0001 \
  --trainable-scope all \
  --freeze-encoder-epochs 0

run_variant valid512_full_recipe_aug 2 \
  --epochs 6 \
  --optimizer-profile c69_layerwise \
  --lr 0.0001 \
  --frontend-lr 0.00001 \
  --encoder-bottom-lr 0.00002 \
  --encoder-middle-lr 0.00005 \
  --encoder-top-lr 0.0001 \
  --head-lr 0.0002 \
  --trainable-scope all \
  --freeze-encoder-epochs 0 \
  --lr-scheduler warmup_cosine \
  --warmup-ratio 0.10 \
  --min-lr-scale 0.01 \
  --augment-speed-perturb \
  --augment-spatial-jitter 3 \
  --augment-horizontal-flip \
  --augment-photometric 0.10 \
  --augment-temporal-mask 8 \
  --augment-debug-dir "$OUT/valid512_full_recipe_aug/augment_debug_frames" \
  --augment-debug-samples 16

date -Iseconds > "$OUT/finished_at.txt"
echo '{"status":"completed_scope_sweep","next_action":"summarize C73C and run C73D only if valid512 gate passes"}' > "$OUT/gate_summary.json"
