#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C41_cnvsrc2024_original_char_decode_sweep}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
FULL_MANIFEST="${FULL_MANIFEST:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/manifest.csv}"
C5R_SPLIT_ROOT="${C5R_SPLIT_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128/data}"
LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:-128}"
PREPROCESS_LIMIT_PER_SPLIT="${PREPROCESS_LIMIT_PER_SPLIT:-16}"
VIDEO_READER="${VIDEO_READER:-opencv}"
VARIANTS="${VARIANTS:-ctc_greedy:1.0:10 beam:0.9:10 beam:0.7:10 beam:0.5:10 beam:0.3:10}"
BASELINE_NAME="${BASELINE_NAME:-C35_cnvsrc2024_original_char_c5r_decode_gate}"
BASELINE_TEST_PER="${BASELINE_TEST_PER:-0.8190184049079755}"
GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.75}"
GATE_MIN_IMPROVEMENT="${GATE_MIN_IMPROVEMENT:-0.05}"
GATE_MAX_SHORT="${GATE_MAX_SHORT:-0.20}"
GATE_MIN_LEN_RATIO="${GATE_MIN_LEN_RATIO:-0.70}"
GATE_MAX_LEN_RATIO="${GATE_MAX_LEN_RATIO:-1.30}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$FULL_MANIFEST" "$C5R_SPLIT_ROOT/valid128.csv" "$C5R_SPLIT_ROOT/test128.csv" code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py; do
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
        sid = row.get("sample_id")
        if sid in target_set:
            row["extracted_video_path"] = (row.get("extracted_video_path") or "").replace(
                "/home/luopeng/pinyin-vsr-research",
                "/home/luopeng/project/pinyin-vsr-research",
            )
            rows_by_id[sid] = row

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
    "run_id": "C41_cnvsrc2024_original_char_decode_sweep",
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
  printf "run_id=C41_cnvsrc2024_original_char_decode_sweep\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "config=%s\n" "$CONFIG"
  printf "full_manifest=%s\n" "$FULL_MANIFEST"
  printf "c5r_split_root=%s\n" "$C5R_SPLIT_ROOT"
  printf "derived_manifest=%s\n" "$DERIVED"
  printf "limit_per_split=%s\n" "$LIMIT_PER_SPLIT"
  printf "video_reader=%s\n" "$VIDEO_READER"
  printf "variants=%s\n" "$VARIANTS"
  printf "baseline_name=%s\n" "$BASELINE_NAME"
  printf "baseline_test_per=%s\n" "$BASELINE_TEST_PER"
  printf "gate_max_test_per=%s\n" "$GATE_MAX_TEST_PER"
  printf "gate_min_improvement=%s\n" "$GATE_MIN_IMPROVEMENT"
  printf "gate_max_short=%s\n" "$GATE_MAX_SHORT"
  printf "gate_len_ratio_range=%s..%s\n" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO"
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

for spec in $VARIANTS; do
  IFS=: read -r mode ctc_weight beam_size <<<"$spec"
  ctc_slug="${ctc_weight//./p}"
  dir="$OUT/valid_${mode}_ctc${ctc_slug}_beam${beam_size}"
  mkdir -p "$dir"
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
    decode \
    --manifest-csv "$DERIVED" \
    --output-dir "$dir" \
    --splits valid \
    --limit-per-split "$LIMIT_PER_SPLIT" \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$CHECKPOINT" \
    --device cuda \
    --decode-mode "$mode" \
    --beam-size "$beam_size" \
    --ctc-weight "$ctc_weight" \
    --video-reader "$VIDEO_READER" \
    --progress-every 32 \
    2>&1 | tee "$dir/eval.log"
done

BEST_SPEC="$("${UV_RUN[@]}" python - "$OUT" "$VARIANTS" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
variants = sys.argv[2].split()
items = []
for spec in variants:
    mode, ctc_weight, beam_size = spec.split(":")
    ctc_slug = ctc_weight.replace(".", "p")
    metrics_path = out / f"valid_{mode}_ctc{ctc_slug}_beam{beam_size}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    items.append(
        {
            "spec": spec,
            "mode": mode,
            "ctc_weight": float(ctc_weight),
            "beam_size": int(beam_size),
            "valid_pinyin_per": metrics.get("pinyin_per"),
            "valid_short_rate": metrics.get("short_pinyin_hypothesis_rate"),
            "valid_length_ratio": metrics.get("avg_hyp_ref_pinyin_length_ratio"),
            "valid_sample_count": metrics.get("sample_count"),
            "metrics_path": str(metrics_path),
        }
    )
items.sort(key=lambda item: (float("inf") if item["valid_pinyin_per"] is None else float(item["valid_pinyin_per"])))
(out / "valid_sweep_summary.json").write_text(json.dumps({"variants": items, "best": items[0]}, indent=2), encoding="utf-8")
print(items[0]["spec"])
PY
)"
IFS=: read -r best_mode best_ctc best_beam <<<"$BEST_SPEC"
best_ctc_slug="${best_ctc//./p}"
TEST_DIR="$OUT/test_best_${best_mode}_ctc${best_ctc_slug}_beam${best_beam}"
mkdir -p "$TEST_DIR"
"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  decode \
  --manifest-csv "$DERIVED" \
  --output-dir "$TEST_DIR" \
  --splits test \
  --limit-per-split "$LIMIT_PER_SPLIT" \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$CHECKPOINT" \
  --device cuda \
  --decode-mode "$best_mode" \
  --beam-size "$best_beam" \
  --ctc-weight "$best_ctc" \
  --video-reader "$VIDEO_READER" \
  --progress-every 32 \
  2>&1 | tee "$TEST_DIR/eval.log"

"${UV_RUN[@]}" python - "$OUT" "$TEST_DIR" "$BASELINE_NAME" "$BASELINE_TEST_PER" "$GATE_MAX_TEST_PER" "$GATE_MIN_IMPROVEMENT" "$GATE_MAX_SHORT" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
test_dir = Path(sys.argv[2])
baseline_name = sys.argv[3]
baseline_per = float(sys.argv[4])
max_per = float(sys.argv[5])
min_improvement = float(sys.argv[6])
max_short = float(sys.argv[7])
min_ratio = float(sys.argv[8])
max_ratio = float(sys.argv[9])
label = json.loads((out / "label_sanity" / "label_sanity.json").read_text(encoding="utf-8"))
pre = json.loads((out / "preprocess_probe" / "preprocess_audit.json").read_text(encoding="utf-8"))
valid_sweep = json.loads((out / "valid_sweep_summary.json").read_text(encoding="utf-8"))
metrics = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
per = metrics.get("pinyin_per")
short = metrics.get("short_pinyin_hypothesis_rate")
ratio = metrics.get("avg_hyp_ref_pinyin_length_ratio")
improvement = None if per is None else baseline_per - float(per)
pass_core = (
    label.get("verdict") == "pass"
    and pre.get("verdict") == "pass"
    and per is not None
    and short is not None
    and ratio is not None
    and float(per) <= max_per
    and float(short) <= max_short
    and min_ratio <= float(ratio) <= max_ratio
)
pass_improvement = improvement is not None and improvement >= min_improvement
summary = {
    "run_id": "C41_cnvsrc2024_original_char_decode_sweep",
    "status": "passed" if pass_core and pass_improvement else "failed",
    "pass": pass_core and pass_improvement,
    "pass_core": pass_core,
    "pass_improvement": pass_improvement,
    "label_verdict": label.get("verdict"),
    "preprocess_verdict": pre.get("verdict"),
    "valid_sweep": valid_sweep,
    "best_valid_spec": valid_sweep.get("best", {}).get("spec"),
    "test_metrics_path": str(test_dir / "metrics.json"),
    "test_pinyin_per": per,
    "test_short_rate": short,
    "test_length_ratio": ratio,
    "test_sequence_exact_rate": metrics.get("pinyin_sequence_exact_rate"),
    "test_char_cer": metrics.get("char_cer"),
    "baseline_name": baseline_name,
    "baseline_test_per": baseline_per,
    "absolute_improvement": improvement,
    "gate_max_test_per": max_per,
    "gate_min_improvement": min_improvement,
    "gate_max_short": max_short,
    "gate_min_length_ratio": min_ratio,
    "gate_max_length_ratio": max_ratio,
    "decision": "decode config candidate only; still needs training/scale gate" if pass_core and pass_improvement else "do not scale original-character decode route from this sweep",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
