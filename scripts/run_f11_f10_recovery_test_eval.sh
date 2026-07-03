#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
cd "$ROOT"

RUN="runs/experiments/packs/pinyin-vsr-decoder-preserving-readiness/F11_f10_recovery_test_eval"
FULL="runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest"
F10="runs/experiments/packs/pinyin-vsr-decoder-preserving-readiness/F10_full_route_b_epoch1_from_S22"

mkdir -p "$RUN"

/home/luopeng/.local/bin/uv run --python .venv-avhubert/bin/python \
  python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root code/worktrees/cnvsrc2023-pinyin \
    --config-path code/worktrees/cnvsrc2023-pinyin/conf/train_cncvs_4s_30s.yaml \
    --checkpoint-path "$F10/best_valid_checkpoint.pt" \
    --units-path "$FULL/tokenizer/pinyin_units.txt" \
    --data-root "$FULL/cnvsrc_data" \
    --train-csv "$FULL/cnvsrc_data/chinese_lips_pinyin/train.csv" \
    --valid-csv "$FULL/cnvsrc_data/chinese_lips_pinyin/valid.csv" \
    --test-csv "$FULL/cnvsrc_data/chinese_lips_pinyin/test.csv" \
    --route-b-sample-csv "$FULL/cnvsrc_data/chinese_lips_pinyin/train.csv" \
    --route-b-sample-csv "$FULL/cnvsrc_data/chinese_lips_pinyin/valid.csv" \
    --route-b-sample-csv "$FULL/cnvsrc_data/chinese_lips_pinyin/test.csv" \
    --output-dir "$RUN" \
    --refs-csv "$FULL/pinyin_refs.csv" \
    --device cuda \
    --seed 20260625 \
    --batch-size 1 \
    --eval-batch-size 1 \
    --freeze-encoder-epochs 999 \
    --route-separation two_tower \
    --trainable-scope route_b_only \
    --video-reader torchvision \
    --num-workers 0 \
    --decode-mode beam \
    --beam-size 10 \
    --ctc-weight 0.3 \
    --beam-maxlenratio -90 \
    --eval-progress-every 256 \
    --eval-only
