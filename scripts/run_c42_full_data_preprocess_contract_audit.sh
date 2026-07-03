#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C42_full_data_preprocess_contract_audit}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CHINESE_LIPS_ROOT="${CHINESE_LIPS_ROOT:-data/chinese-lips/hf}"
FULL_MANIFEST_ROOT="${FULL_MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
FULL_MANIFEST_CSV="${FULL_MANIFEST_CSV:-$FULL_MANIFEST_ROOT/manifest.csv}"
NORMALIZED_MANIFEST_CSV="${NORMALIZED_MANIFEST_CSV:-$OUT/full_manifest_current_paths.csv}"
DATASET_NAME="${DATASET_NAME:-chinese_lips_pinyin}"
CMLR_ROOT="${CMLR_ROOT:-data/raw/CMLRdataset}"
PINYIN_SAMPLE_LIMIT="${PINYIN_SAMPLE_LIMIT:-1000000}"
PREPROCESS_LIMIT_PER_SPLIT="${PREPROCESS_LIMIT_PER_SPLIT:-128}"
VIDEO_READER="${VIDEO_READER:-opencv}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in \
  "$UV" \
  "$PYTHON_BIN" \
  "$CHINESE_LIPS_ROOT" \
  "$FULL_MANIFEST_ROOT" \
  "$FULL_MANIFEST_CSV" \
  "$FULL_MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/train.csv" \
  "$FULL_MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/valid.csv" \
  "$FULL_MANIFEST_ROOT/cnvsrc_data/$DATASET_NAME/test.csv" \
  "$FULL_MANIFEST_ROOT/tokenizer/pinyin_units.txt" \
  "$FULL_MANIFEST_ROOT/pinyin_refs.csv" \
  code/pinyin-vsr/scripts/chinese_lips_preflight.py \
  code/pinyin-vsr/scripts/audit_pinyin_training_manifest.py \
  code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with pypinyin --with opencv-python-headless --with numpy --with torch --with torchvision)

{
  printf "run_id=C42_full_data_preprocess_contract_audit\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "root=%s\n" "$ROOT"
  printf "chinese_lips_root=%s\n" "$CHINESE_LIPS_ROOT"
  printf "full_manifest_root=%s\n" "$FULL_MANIFEST_ROOT"
  printf "full_manifest_csv=%s\n" "$FULL_MANIFEST_CSV"
  printf "normalized_manifest_csv=%s\n" "$NORMALIZED_MANIFEST_CSV"
  printf "dataset_name=%s\n" "$DATASET_NAME"
  printf "cmlr_root=%s\n" "$CMLR_ROOT"
  printf "pinyin_sample_limit=%s\n" "$PINYIN_SAMPLE_LIMIT"
  printf "preprocess_limit_per_split=%s\n" "$PREPROCESS_LIMIT_PER_SPLIT"
  printf "video_reader=%s\n" "$VIDEO_READER"
  git rev-parse HEAD || true
  git -C code/pinyin-vsr status --short || true
} | tee "$OUT/preflight.log"

"${UV_RUN[@]}" python - "$FULL_MANIFEST_CSV" "$NORMALIZED_MANIFEST_CSV" "$ROOT" <<'PY' \
  2>&1 | tee "$OUT/normalize_manifest_paths.log"
import csv
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
root = Path(sys.argv[3]).resolve()
old_prefixes = [
    "/home/luopeng/pinyin-vsr-research",
    "/Users/zhangbowen/Projects/pinyin-vsr-research",
]
target.parent.mkdir(parents=True, exist_ok=True)
rewritten = 0
missing_video = []
rows = 0
with source.open("r", encoding="utf-8-sig", newline="") as src, target.open("w", encoding="utf-8", newline="") as dst:
    reader = csv.DictReader(src)
    fieldnames = list(reader.fieldnames or [])
    writer = csv.DictWriter(dst, fieldnames=fieldnames)
    writer.writeheader()
    for row in reader:
        rows += 1
        path_text = row.get("extracted_video_path") or row.get("video_path") or ""
        new_path = path_text
        for old_prefix in old_prefixes:
            if new_path.startswith(old_prefix):
                new_path = str(root) + new_path[len(old_prefix):]
        if new_path != path_text:
            rewritten += 1
            if "extracted_video_path" in row:
                row["extracted_video_path"] = new_path
            elif "video_path" in row:
                row["video_path"] = new_path
        if new_path and not Path(new_path).exists() and len(missing_video) < 40:
            missing_video.append(row.get("sample_id") or new_path)
        writer.writerow(row)

summary = {
    "source": str(source),
    "target": str(target),
    "rows": rows,
    "rewritten_paths": rewritten,
    "missing_video_examples": missing_video,
    "missing_video_example_count_capped": len(missing_video),
    "pass": not missing_video,
}
(target.parent / "normalize_manifest_paths.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
if missing_video:
    raise SystemExit(2)
PY

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/chinese_lips_preflight.py all \
  --dataset-root "$CHINESE_LIPS_ROOT" \
  --output-root "$OUT/chinese_lips_preflight" \
  --pinyin-sample-limit "$PINYIN_SAMPLE_LIMIT" \
  2>&1 | tee "$OUT/chinese_lips_preflight.log"

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/audit_pinyin_training_manifest.py \
  --manifest-root "$FULL_MANIFEST_ROOT" \
  --dataset-name "$DATASET_NAME" \
  --output-dir "$OUT/full_training_manifest_audit" \
  2>&1 | tee "$OUT/full_training_manifest_audit.log"

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  label \
  --manifest-csv "$NORMALIZED_MANIFEST_CSV" \
  --output-dir "$OUT/full_label_sanity" \
  --splits train valid test \
  --label-per-gate 0.001 \
  2>&1 | tee "$OUT/full_label_sanity.log"

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  preprocess \
  --manifest-csv "$NORMALIZED_MANIFEST_CSV" \
  --output-dir "$OUT/full_preprocess_probe" \
  --splits train valid test \
  --limit-per-split "$PREPROCESS_LIMIT_PER_SPLIT" \
  --video-reader "$VIDEO_READER" \
  2>&1 | tee "$OUT/full_preprocess_probe.log"

if [[ -d "$CMLR_ROOT" ]]; then
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/audit_cmlr_inventory.py \
    --dataset-root "$CMLR_ROOT" \
    --output-dir "$OUT/cmlr_inventory" \
    2>&1 | tee "$OUT/cmlr_inventory.log" || true
else
  printf '{"inventory_verdict":"missing","training_status":"not_available","dataset_root":"%s"}\n' "$CMLR_ROOT" > "$OUT/cmlr_inventory_missing.json"
fi

"${UV_RUN[@]}" python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


data_manifest = read_json(out / "chinese_lips_preflight" / "R00_data_manifest" / "data_manifest.json")
pinyin_label = read_json(out / "chinese_lips_preflight" / "R01_pinyin_label_sanity" / "pinyin_label_audit.json")
metric_sanity = read_json(out / "chinese_lips_preflight" / "R02_metric_sanity" / "evaluator_sanity.json")
training_manifest = read_json(out / "full_training_manifest_audit" / "manifest_training_audit.json")
label_sanity = read_json(out / "full_label_sanity" / "label_sanity.json")
preprocess = read_json(out / "full_preprocess_probe" / "preprocess_audit.json")
normalize = read_json(out / "normalize_manifest_paths.json")

cmlr_path = out / "cmlr_inventory" / "cmlr_inventory.json"
if cmlr_path.exists():
    cmlr = read_json(cmlr_path)
else:
    missing_path = out / "cmlr_inventory_missing.json"
    cmlr = read_json(missing_path) if missing_path.exists() else {"inventory_verdict": "missing"}

checks = {
    "official_chinese_lips_manifest": data_manifest.get("verdict") == "pass",
    "official_pinyin_label_policy": pinyin_label.get("verdict") == "pass",
    "metric_sanity": metric_sanity.get("verdict") == "pass",
    "cnvsrc_training_manifest": training_manifest.get("verdict") == "pass",
    "manifest_path_normalization": normalize.get("pass") is True,
    "full_manifest_label_roundtrip": label_sanity.get("verdict") == "pass",
    "full_manifest_preprocess_probe": preprocess.get("verdict") == "pass",
}

summary = {
    "run_id": "C42_full_data_preprocess_contract_audit",
    "status": "passed" if all(checks.values()) else "failed",
    "pass": all(checks.values()),
    "checks": checks,
    "official_split_rows": {
        split["split"]: split["rows"]
        for split in data_manifest.get("splits", [])
    },
    "training_manifest_rows": {
        split: training_manifest.get("splits", {}).get(split, {}).get("rows")
        for split in ("train", "valid", "test")
    },
    "training_manifest_speakers": {
        split: training_manifest.get("splits", {}).get(split, {}).get("speakers")
        for split in ("train", "valid", "test")
    },
    "label_per": label_sanity.get("label_per"),
    "normalized_manifest_rows": normalize.get("rows"),
    "normalized_manifest_rewritten_paths": normalize.get("rewritten_paths"),
    "label_unknown_token_count": label_sanity.get("unknown_token_count"),
    "preprocess_sample_count": preprocess.get("sample_count"),
    "preprocess_error_count": preprocess.get("error_count"),
    "preprocess_frames_per_pinyin_token": preprocess.get("frames_per_pinyin_token"),
    "preprocess_dark_frame_rate": preprocess.get("dark_frame_rate"),
    "cmlr_inventory_verdict": cmlr.get("inventory_verdict"),
    "cmlr_training_status": cmlr.get("training_status"),
    "decision": (
        "data/preprocess contract is not the current blocker; model route still needs PER gate"
        if all(checks.values())
        else "fix data/preprocess contract before any training"
    ),
    "evidence": {
        "data_manifest": str(out / "chinese_lips_preflight" / "R00_data_manifest" / "data_manifest.json"),
        "pinyin_label_audit": str(out / "chinese_lips_preflight" / "R01_pinyin_label_sanity" / "pinyin_label_audit.json"),
        "metric_sanity": str(out / "chinese_lips_preflight" / "R02_metric_sanity" / "evaluator_sanity.json"),
        "training_manifest_audit": str(out / "full_training_manifest_audit" / "manifest_training_audit.json"),
        "normalize_manifest_paths": str(out / "normalize_manifest_paths.json"),
        "full_label_sanity": str(out / "full_label_sanity" / "label_sanity.json"),
        "full_preprocess_probe": str(out / "full_preprocess_probe" / "preprocess_audit.json"),
        "cmlr_inventory": str(cmlr_path) if cmlr_path.exists() else str(out / "cmlr_inventory_missing.json"),
    },
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
