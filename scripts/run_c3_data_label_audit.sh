#!/usr/bin/env bash
set -euo pipefail

OUT="runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C3_dataset_label_audit"
MANIFEST="runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest"
CHINESE_LIPS_ROOT="data/chinese-lips/hf"
CMLR_ROOT="data/raw/CMLRdataset"
UV="${UV:-$HOME/.local/bin/uv}"
SCRIPT_DIR="${SCRIPT_DIR:-code/pinyin-vsr/scripts}"

mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

"$UV" run python "$SCRIPT_DIR/audit_pinyin_training_manifest.py" \
  --manifest-root "$MANIFEST" \
  --output-dir "$OUT/manifest_training"

"$UV" run python "$SCRIPT_DIR/audit_ctc_label_contract.py" \
  --units-path "$MANIFEST/tokenizer/pinyin_units.txt" \
  --refs-csv "$MANIFEST/pinyin_refs.csv" \
  --csv "$MANIFEST/cnvsrc_data/chinese_lips_pinyin/train.csv" \
  --csv "$MANIFEST/cnvsrc_data/chinese_lips_pinyin/valid.csv" \
  --csv "$MANIFEST/cnvsrc_data/chinese_lips_pinyin/test.csv" \
  --checkpoint-load-audit "runs/experiments/packs/pinyin-vsr-mpc001-disjoint-generalization/G20_midscale_from_mpc001_base/checkpoint_load_audit.json" \
  --checkpoint-load-audit "$OUT/../C2_train_subset_learnability/same64_continue20/checkpoint_load_audit.json" \
  --output-dir "$OUT/ctc_label_contract"

"$UV" run --with pypinyin python "$SCRIPT_DIR/chinese_lips_preflight.py" all \
  --dataset-root "$CHINESE_LIPS_ROOT" \
  --output-root "$OUT/chinese_lips_preflight" \
  --pinyin-sample-limit 2000

"$UV" run python "$SCRIPT_DIR/audit_chinese_lips_samples.py" \
  --manifest-csv "$MANIFEST/manifest.csv" \
  --dataset-root "$CHINESE_LIPS_ROOT" \
  --output-dir "$OUT/chinese_lips_sample_audit" \
  --samples-per-split 5 \
  --frames-per-sample 5

"$UV" run python "$SCRIPT_DIR/audit_cmlr_inventory.py" \
  --dataset-root "$CMLR_ROOT" \
  --output-dir "$OUT/cmlr_inventory"

date -Iseconds > "$OUT/finished_at.txt"
