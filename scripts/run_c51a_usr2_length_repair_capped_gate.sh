#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-C51A_usr2_length_repair_capped_gate}"
MAX_FRAMES="${MAX_FRAMES:-264}"
VARIANT_NAME="${VARIANT_NAME:-train512_valid128_test128_usr2_huge_ssl_frozen_bigru_len${MAX_FRAMES}}"
FEATURE_CACHE_NAME="${FEATURE_CACHE_NAME:-feature_cache_train512_valid128_test128_len${MAX_FRAMES}}"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/$RUN_ID}"

export RUN_ID MAX_FRAMES VARIANT_NAME FEATURE_CACHE_NAME

exec "$(dirname "$0")/run_c51_usr2_pinyin_capped_generalization_gate.sh" "$OUT"
