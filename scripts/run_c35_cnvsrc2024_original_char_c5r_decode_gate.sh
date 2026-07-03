#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C35_cnvsrc2024_original_char_c5r_decode_gate}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
FULL_MANIFEST="${FULL_MANIFEST:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/manifest.csv}"
C5R_SPLIT_ROOT="${C5R_SPLIT_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128/data}"
DECODE_LIMIT_PER_SPLIT="${DECODE_LIMIT_PER_SPLIT:-128}"
PREPROCESS_LIMIT_PER_SPLIT="${PREPROCESS_LIMIT_PER_SPLIT:-16}"
DECODE_MODE="${DECODE_MODE:-ctc_greedy}"
BEAM_SIZE="${BEAM_SIZE:-10}"
CTC_WEIGHT="${CTC_WEIGHT:-1.0}"
VIDEO_READER="${VIDEO_READER:-opencv}"
BASELINE_NAME="${BASELINE_NAME:-C33_cnvsrc2024_ctc_capped_generalization}"
BASELINE_TEST_PER="${BASELINE_TEST_PER:-0.8548057259713702}"
GATE_MAX_PINYIN_PER="${GATE_MAX_PINYIN_PER:-0.90}"
GATE_MAX_SHORT_RATE="${GATE_MAX_SHORT_RATE:-0.20}"
GATE_MIN_LENGTH_RATIO="${GATE_MIN_LENGTH_RATIO:-0.70}"
GATE_MAX_LENGTH_RATIO="${GATE_MAX_LENGTH_RATIO:-1.30}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$FULL_MANIFEST" "$C5R_SPLIT_ROOT/valid128.csv" "$C5R_SPLIT_ROOT/test128.csv"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with pypinyin --with opencv-python-headless --with numpy --with torch --with torchvision)
DERIVED="$OUT/c5r_valid_test_fixed_manifest.csv"

"${UV_RUN[@]}" python - "$FULL_MANIFEST" "$C5R_SPLIT_ROOT" "$DERIVED" <<'PY'
import csv
import json
import sys
from pathlib import Path

full_manifest = Path(sys.argv[1])
split_root = Path(sys.argv[2])
derived = Path(sys.argv[3])

def sample_ids(path):
    out = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if row:
                out.append(Path(row[1]).stem)
    return out

targets = {
    "valid": sample_ids(split_root / "valid128.csv"),
    "test": sample_ids(split_root / "test128.csv"),
}
target_set = {sid for ids in targets.values() for sid in ids}
rows_by_id = {}
with full_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    fieldnames = list(reader.fieldnames or [])
    if "split" not in fieldnames:
        fieldnames.append("split")
    for row in reader:
        if row.get("sample_id") in target_set:
            fixed = (row.get("extracted_video_path") or "").replace(
                "/home/luopeng/pinyin-vsr-research",
                "/home/luopeng/project/pinyin-vsr-research",
            )
            row["extracted_video_path"] = fixed
            rows_by_id[row["sample_id"]] = row

out_rows = []
missing = []
missing_files = []
for split, ids in targets.items():
    for sid in ids:
        row = rows_by_id.get(sid)
        if row is None:
            missing.append(sid)
            continue
        row = dict(row)
        row["split"] = split
        if not Path(row["extracted_video_path"]).exists():
            missing_files.append(sid)
        out_rows.append(row)

derived.parent.mkdir(parents=True, exist_ok=True)
with derived.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(out_rows)

summary = {
    "run_id": "C35_cnvsrc2024_original_char_c5r_decode_gate",
    "full_manifest": str(full_manifest),
    "split_root": str(split_root),
    "derived_manifest": str(derived),
    "target_counts": {key: len(value) for key, value in targets.items()},
    "written_rows": len(out_rows),
    "missing_manifest_rows": missing[:40],
    "missing_video_files": missing_files[:40],
    "pass": len(out_rows) == sum(len(value) for value in targets.values()) and not missing and not missing_files,
}
(derived.parent / "derived_manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
if not summary["pass"]:
    raise SystemExit(2)
PY

{
  printf "run_id=C35_cnvsrc2024_original_char_c5r_decode_gate\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "config=%s\n" "$CONFIG"
  printf "full_manifest=%s\n" "$FULL_MANIFEST"
  printf "c5r_split_root=%s\n" "$C5R_SPLIT_ROOT"
  printf "derived_manifest=%s\n" "$DERIVED"
  printf "decode_limit_per_split=%s\n" "$DECODE_LIMIT_PER_SPLIT"
  printf "decode_mode=%s\n" "$DECODE_MODE"
  printf "beam_size=%s\n" "$BEAM_SIZE"
  printf "ctc_weight=%s\n" "$CTC_WEIGHT"
  printf "video_reader=%s\n" "$VIDEO_READER"
  printf "baseline_name=%s\n" "$BASELINE_NAME"
  printf "baseline_test_per=%s\n" "$BASELINE_TEST_PER"
  sha256sum "$CHECKPOINT"
  git -C "$CNVSRC_ROOT" rev-parse HEAD
  wc -l "$DERIVED"
  cat "$OUT/derived_manifest_summary.json"
} | tee "$OUT/preflight.log"

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  label \
  --manifest-csv "$DERIVED" \
  --output-dir "$OUT/label_sanity" \
  --splits valid test \
  --label-per-gate 0.001

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  preprocess \
  --manifest-csv "$DERIVED" \
  --output-dir "$OUT/preprocess_probe" \
  --splits valid test \
  --limit-per-split "$PREPROCESS_LIMIT_PER_SPLIT" \
  --video-reader "$VIDEO_READER"

DECODE_OUT="$OUT/decode_${DECODE_MODE}_valid${DECODE_LIMIT_PER_SPLIT}_test${DECODE_LIMIT_PER_SPLIT}"
"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  decode \
  --manifest-csv "$DERIVED" \
  --output-dir "$DECODE_OUT" \
  --splits valid test \
  --limit-per-split "$DECODE_LIMIT_PER_SPLIT" \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$CHECKPOINT" \
  --device cuda \
  --decode-mode "$DECODE_MODE" \
  --beam-size "$BEAM_SIZE" \
  --ctc-weight "$CTC_WEIGHT" \
  --video-reader "$VIDEO_READER" \
  --progress-every 16

"${UV_RUN[@]}" python - "$OUT" "$DECODE_OUT" "$GATE_MAX_PINYIN_PER" "$GATE_MAX_SHORT_RATE" "$GATE_MIN_LENGTH_RATIO" "$GATE_MAX_LENGTH_RATIO" "$BASELINE_NAME" "$BASELINE_TEST_PER" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
decode_out = Path(sys.argv[2])
max_per = float(sys.argv[3])
max_short = float(sys.argv[4])
min_ratio = float(sys.argv[5])
max_ratio = float(sys.argv[6])
baseline_name = sys.argv[7]
baseline_test_per = float(sys.argv[8])
label = json.loads((out / "label_sanity" / "label_sanity.json").read_text(encoding="utf-8"))
pre = json.loads((out / "preprocess_probe" / "preprocess_audit.json").read_text(encoding="utf-8"))
metrics = json.loads((decode_out / "metrics.json").read_text(encoding="utf-8"))
per = metrics.get("pinyin_per")
short = metrics.get("short_pinyin_hypothesis_rate")
ratio = metrics.get("avg_hyp_ref_pinyin_length_ratio")
split_metrics = metrics.get("split_metrics", {})
test_per = (split_metrics.get("test") or {}).get("pinyin_per")
summary = {
    "run_id": "C35_cnvsrc2024_original_char_c5r_decode_gate",
    "variant": decode_out.name,
    "label_verdict": label.get("verdict"),
    "preprocess_verdict": pre.get("verdict"),
    "sample_count": metrics.get("sample_count"),
    "pinyin_per": per,
    "test_pinyin_per": test_per,
    "char_cer": metrics.get("char_cer"),
    "short_pinyin_hypothesis_rate": short,
    "avg_hyp_ref_pinyin_length_ratio": ratio,
    "pinyin_sequence_exact_rate": metrics.get("pinyin_sequence_exact_rate"),
    "char_sequence_exact_rate": metrics.get("char_sequence_exact_rate"),
    "baseline_name": baseline_name,
    "baseline_test_per": baseline_test_per,
    "test_delta_vs_baseline": None if test_per is None else float(test_per) - baseline_test_per,
    "gate_max_pinyin_per": max_per,
    "gate_max_short_rate": max_short,
    "gate_min_length_ratio": min_ratio,
    "gate_max_length_ratio": max_ratio,
    "pass": (
        label.get("verdict") == "pass"
        and pre.get("verdict") == "pass"
        and per is not None
        and short is not None
        and ratio is not None
        and float(per) <= max_per
        and float(short) <= max_short
        and min_ratio <= float(ratio) <= max_ratio
    ),
}
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
