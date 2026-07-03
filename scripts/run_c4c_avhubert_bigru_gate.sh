#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4c_stronger_frontend_or_architecture}"
UV="${UV:-$HOME/.local/bin/uv}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
SAME64_CACHE="${SAME64_CACHE:-runs/experiments/packs/pinyin-vsr-avhubert-trainability-debug/R20_feature_cache/cache/feature_cache_manifest.csv}"
CAPPED_CACHE="${CAPPED_CACHE:-runs/experiments/packs/pinyin-vsr-avhubert-trainability-debug/R40_capped_feature_cache/cache/feature_cache_manifest.csv}"

mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$MANIFEST_ROOT" "$SAME64_CACHE" "$CAPPED_CACHE"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

normalize_feature_manifest() {
  local src="$1"
  local dst="$2"
  "$UV" run python - "$src" "$dst" "$PWD" <<'PY'
import csv
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
repo = Path(sys.argv[3]).resolve()
old_prefixes = (
    "/home/luopeng/pinyin-vsr-research/",
    "/home/luopeng/project/pinyin-vsr-research/",
)
dst.parent.mkdir(parents=True, exist_ok=True)
missing = []
rows = []
with src.open("r", encoding="utf-8", newline="") as handle:
    reader = csv.DictReader(handle)
    fieldnames = reader.fieldnames or []
    for row in reader:
        feature_path = row["feature_path"]
        path = Path(feature_path)
        if not path.exists():
            for prefix in old_prefixes:
                if feature_path.startswith(prefix):
                    path = repo / feature_path[len(prefix):]
                    break
        row["feature_path"] = str(path)
        if not path.exists():
            missing.append(str(path))
        rows.append(row)
if missing:
    print(f"missing_feature_files={len(missing)}", file=sys.stderr)
    for item in missing[:20]:
        print(item, file=sys.stderr)
    raise SystemExit(2)
with dst.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print(f"normalized_manifest={dst} rows={len(rows)}")
PY
}

CACHE_DIR="$OUT/cache_manifests"
NORMALIZED_SAME64_CACHE="$CACHE_DIR/same64_feature_cache_manifest.csv"
NORMALIZED_CAPPED_CACHE="$CACHE_DIR/capped512_feature_cache_manifest.csv"
normalize_feature_manifest "$SAME64_CACHE" "$NORMALIZED_SAME64_CACHE" | tee -a "$OUT/preflight.log"
normalize_feature_manifest "$CAPPED_CACHE" "$NORMALIZED_CAPPED_CACHE" | tee -a "$OUT/preflight.log"

COMMON=(
  --manifest-root "$MANIFEST_ROOT"
  --device cuda
  --seed 20260625
  --num-workers 0
  --use-feature-cache
  --head-type bigru
  --head-hidden-dim 768
  --head-dropout 0.2
  --lr 0.0007
  --head-lr 0.0007
  --weight-decay 0.00001
  --grad-clip 5.0
  --save-best-checkpoint
  --test-best-checkpoint
  --disable-collapse-stop
  --success-short-hyp-rate 0.50
)

run_variant() {
  local name="$1"
  local cache="$2"
  local train_n="$3"
  local valid_n="$4"
  local test_n="$5"
  local batch="$6"
  local epochs="$7"
  local success_per="$8"
  local dir="$OUT/$name"
  mkdir -p "$dir"
  printf "START %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
  "$UV" run python code/pinyin-vsr/scripts/train_avhubert_trainability.py \
    "${COMMON[@]}" \
    --feature-cache-manifest "$cache" \
    --max-train-samples "$train_n" \
    --max-valid-samples "$valid_n" \
    --max-test-samples "$test_n" \
    --batch-size "$batch" \
    --eval-batch-size "$batch" \
    --epochs "$epochs" \
    --success-per "$success_per" \
    --output-dir "$dir" 2>&1 | tee "$dir/train.log"
  printf "DONE %s %s\n" "$name" "$(date -Iseconds)" | tee -a "$OUT/runner.log"
}

metric_field() {
  local metrics="$1"
  local field="$2"
  "$UV" run python - "$metrics" "$field" <<'PY'
import json
import sys
payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
value = payload.get(sys.argv[2])
print("" if value is None else value)
PY
}

run_variant same64_bigru "$NORMALIZED_SAME64_CACHE" 64 64 64 8 60 0.05

same64_verdict="$(metric_field "$OUT/same64_bigru/metrics.json" verdict)"
same64_per="$(metric_field "$OUT/same64_bigru/metrics.json" per)"
if [[ "$same64_verdict" != "pass" ]]; then
  printf "STOP after same64: verdict=%s per=%s\n" "$same64_verdict" "$same64_per" | tee -a "$OUT/runner.log"
  date -Iseconds > "$OUT/finished_at.txt"
  exit 0
fi

run_variant capped512_bigru "$NORMALIZED_CAPPED_CACHE" 512 256 256 16 60 0.50

date -Iseconds > "$OUT/finished_at.txt"
