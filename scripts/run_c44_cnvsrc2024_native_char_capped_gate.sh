#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-C44_cnvsrc2024_native_char_capped_gate}"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
FULL_MANIFEST="${FULL_MANIFEST:-$MANIFEST_ROOT/manifest.csv}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$CNVSRC_ROOT/datamodule/char_units.txt}"
C5R_SPLIT_ROOT="${C5R_SPLIT_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128/data}"
TRAIN_SIZE="${TRAIN_SIZE:-512}"
VALID_SIZE="${VALID_SIZE:-128}"
TEST_SIZE="${TEST_SIZE:-128}"
EPOCHS="${EPOCHS:-20}"
MAX_FRAMES="${MAX_FRAMES:-220}"
LR="${LR:-0.00005}"
SEED="${SEED:-20260626}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-1}"
TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-all}"
VIDEO_READER="${VIDEO_READER:-opencv}"
MTLALPHA="${MTLALPHA:-0.1}"
DECODE_MODE="${DECODE_MODE:-beam}"
BEAM_SIZE="${BEAM_SIZE:-10}"
CTC_WEIGHT="${CTC_WEIGHT:-0.3}"
BASELINE_NAME="${BASELINE_NAME:-C41_cnvsrc2024_original_char_decode_sweep}"
BASELINE_TEST_PINYIN_PER="${BASELINE_TEST_PINYIN_PER:-0.8190184049079755}"
GATE_MAX_TEST_PINYIN_PER="${GATE_MAX_TEST_PINYIN_PER:-0.75}"
GATE_MIN_ABSOLUTE_TEST_PINYIN_IMPROVEMENT="${GATE_MIN_ABSOLUTE_TEST_PINYIN_IMPROVEMENT:-0.05}"
GATE_MAX_SHORT_RATE="${GATE_MAX_SHORT_RATE:-0.20}"
GATE_MIN_LENGTH_RATIO="${GATE_MIN_LENGTH_RATIO:-0.70}"
GATE_MAX_LENGTH_RATIO="${GATE_MAX_LENGTH_RATIO:-1.30}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$FULL_MANIFEST" "$DATA_ROOT" "$UNITS" "$C5R_SPLIT_ROOT/train${TRAIN_SIZE}.csv" "$C5R_SPLIT_ROOT/valid${VALID_SIZE}.csv" "$C5R_SPLIT_ROOT/test${TEST_SIZE}.csv" code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with pypinyin --with opencv-python-headless --with numpy --with torch --with torchvision)
CHAR_DATA="$OUT/native_char_c5r_data"
DERIVED="$OUT/c5r_valid_test_fixed_manifest.csv"

"${UV_RUN[@]}" python - "$CNVSRC_ROOT" "$FULL_MANIFEST" "$C5R_SPLIT_ROOT" "$CHAR_DATA" "$DERIVED" "$TRAIN_SIZE" "$VALID_SIZE" "$TEST_SIZE" <<'PY'
import csv
import json
import sys
from pathlib import Path

cnvsrc_root = Path(sys.argv[1]).resolve()
full_manifest = Path(sys.argv[2])
split_root = Path(sys.argv[3])
char_data = Path(sys.argv[4])
derived = Path(sys.argv[5])
train_size = sys.argv[6]
valid_size = sys.argv[7]
test_size = sys.argv[8]

sys.path.insert(0, str(cnvsrc_root))
from datamodule.transforms import TextTransform  # type: ignore

text_transform = TextTransform()

def read_split(path):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            rows.append(
                {
                    "dataset_name": row[0],
                    "rel_path": row[1],
                    "frame_count": row[2],
                    "sample_id": Path(row[1]).stem,
                }
            )
    return rows

split_rows = {
    "train": read_split(split_root / f"train{train_size}.csv"),
    "valid": read_split(split_root / f"valid{valid_size}.csv"),
    "test": read_split(split_root / f"test{test_size}.csv"),
}
target_set = {row["sample_id"] for rows in split_rows.values() for row in rows}

manifest_by_id = {}
with full_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    fieldnames = list(reader.fieldnames or [])
    if "split" not in fieldnames:
        fieldnames.append("split")
    for row in reader:
        sid = row.get("sample_id")
        if sid in target_set:
            fixed = (row.get("extracted_video_path") or "").replace(
                "/home/luopeng/pinyin-vsr-research",
                "/home/luopeng/project/pinyin-vsr-research",
            )
            row["extracted_video_path"] = fixed
            manifest_by_id[sid] = row

summary = {
    "run_id": "C44_cnvsrc2024_native_char_capped_gate",
    "full_manifest": str(full_manifest),
    "split_root": str(split_root),
    "char_data": str(char_data),
    "derived_manifest": str(derived),
    "token_count": len(text_transform.token_list),
    "split_counts": {},
    "missing_manifest_rows": [],
    "missing_video_files": [],
    "empty_token_rows": [],
    "token_length": {},
}
char_data.mkdir(parents=True, exist_ok=True)
derived_rows = []

for split, rows in split_rows.items():
    out_path = char_data / f"{split}{len(rows)}.csv"
    lengths = []
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        for split_row in rows:
            sid = split_row["sample_id"]
            manifest_row = manifest_by_id.get(sid)
            if manifest_row is None:
                summary["missing_manifest_rows"].append(sid)
                continue
            if not Path(manifest_row.get("extracted_video_path") or "").exists():
                summary["missing_video_files"].append(sid)
            token_ids = [int(item) for item in text_transform.tokenize(manifest_row.get("hanzi_text") or "").tolist()]
            if not token_ids:
                summary["empty_token_rows"].append(sid)
            lengths.append(len(token_ids))
            handle.write(
                f"{split_row['dataset_name']},{split_row['rel_path']},{split_row['frame_count']},{' '.join(map(str, token_ids))}\n"
            )
            if split in {"valid", "test"}:
                row = dict(manifest_row)
                row["split"] = split
                derived_rows.append(row)
    summary["split_counts"][split] = len(rows)
    summary["token_length"][split] = {
        "min": min(lengths) if lengths else None,
        "max": max(lengths) if lengths else None,
        "mean": sum(lengths) / len(lengths) if lengths else None,
    }

with derived.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(derived_rows)

expected = sum(len(rows) for rows in split_rows.values())
summary["derived_rows"] = len(derived_rows)
summary["pass"] = (
    not summary["missing_manifest_rows"]
    and not summary["missing_video_files"]
    and not summary["empty_token_rows"]
    and sum(summary["split_counts"].values()) == expected
    and len(derived_rows) == len(split_rows["valid"]) + len(split_rows["test"])
)
(char_data / "native_char_data_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
if not summary["pass"]:
    raise SystemExit(2)
PY

TRAIN_CSV="$CHAR_DATA/train${TRAIN_SIZE}.csv"
VALID_CSV="$CHAR_DATA/valid${VALID_SIZE}.csv"
TEST_CSV="$CHAR_DATA/test${TEST_SIZE}.csv"
MTLALPHA_SLUG="${MTLALPHA/./p}"
CTC_WEIGHT_SLUG="${CTC_WEIGHT/./p}"
PROBE_DIR="$OUT/probe_native_char_mixed_decoder"
RUN_DIR="$OUT/train${TRAIN_SIZE}_valid${VALID_SIZE}_test${TEST_SIZE}_nativechar_mtlalpha${MTLALPHA_SLUG}_e${EPOCHS}_${TRAINABLE_SCOPE}_freeze${FREEZE_ENCODER_EPOCHS}_${DECODE_MODE}_ctc${CTC_WEIGHT_SLUG}"
PINYIN_DECODE_OUT="$OUT/char_to_pinyin_eval_best_${DECODE_MODE}_ctc${CTC_WEIGHT_SLUG}_valid${VALID_SIZE}_test${TEST_SIZE}"
mkdir -p "$PROBE_DIR" "$RUN_DIR" "$PINYIN_DECODE_OUT"

{
  printf "run_id=%s\n" "$RUN_ID"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "char_units=%s\n" "$UNITS"
  printf "train_size=%s\n" "$TRAIN_SIZE"
  printf "valid_size=%s\n" "$VALID_SIZE"
  printf "test_size=%s\n" "$TEST_SIZE"
  printf "epochs=%s\n" "$EPOCHS"
  printf "eval_every_epochs=%s\n" "$EVAL_EVERY_EPOCHS"
  printf "max_frames=%s\n" "$MAX_FRAMES"
  printf "lr=%s\n" "$LR"
  printf "mtlalpha=%s\n" "$MTLALPHA"
  printf "freeze_encoder_epochs=%s\n" "$FREEZE_ENCODER_EPOCHS"
  printf "trainable_scope=%s\n" "$TRAINABLE_SCOPE"
  printf "decode_mode=%s\n" "$DECODE_MODE"
  printf "ctc_weight=%s\n" "$CTC_WEIGHT"
  printf "baseline_name=%s\n" "$BASELINE_NAME"
  printf "baseline_test_pinyin_per=%s\n" "$BASELINE_TEST_PINYIN_PER"
  sha256sum "$CHECKPOINT"
  git -C "$CNVSRC_ROOT" rev-parse HEAD
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$DERIVED"
  cat "$CHAR_DATA/native_char_data_summary.json"
} | tee "$OUT/preflight.log"

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  date -Iseconds > "$OUT/preflight_only_finished_at.txt"
  printf "preflight_only_passed=1\n" | tee -a "$OUT/preflight.log"
  exit 0
fi

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" \
  python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$CHECKPOINT" \
  --units-path "$UNITS" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAIN_CSV" \
  --valid-csv "$VALID_CSV" \
  --test-csv "$TEST_CSV" \
  --output-dir "$PROBE_DIR" \
  --device cuda \
  --seed "$SEED" \
  --batch-size 1 \
  --eval-batch-size 1 \
  --epochs 1 \
  --lr "$LR" \
  --weight-decay 0.03 \
  --freeze-encoder-epochs "$FREEZE_ENCODER_EPOCHS" \
  --trainable-scope "$TRAINABLE_SCOPE" \
  --max-frames "$MAX_FRAMES" \
  --frame-size 88 \
  --video-reader "$VIDEO_READER" \
  --cache-videos \
  --decode-mode "$DECODE_MODE" \
  --beam-size "$BEAM_SIZE" \
  --ctc-weight "$CTC_WEIGHT" \
  --mtlalpha "$MTLALPHA" \
  --probe-only \
  2>&1 | tee "$PROBE_DIR/probe.log"

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" \
  python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$CHECKPOINT" \
  --units-path "$UNITS" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAIN_CSV" \
  --valid-csv "$VALID_CSV" \
  --test-csv "$TEST_CSV" \
  --output-dir "$RUN_DIR" \
  --device cuda \
  --seed "$SEED" \
  --batch-size 1 \
  --eval-batch-size 1 \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --weight-decay 0.03 \
  --freeze-encoder-epochs "$FREEZE_ENCODER_EPOCHS" \
  --trainable-scope "$TRAINABLE_SCOPE" \
  --max-frames "$MAX_FRAMES" \
  --frame-size 88 \
  --video-reader "$VIDEO_READER" \
  --cache-videos \
  --decode-mode "$DECODE_MODE" \
  --beam-size "$BEAM_SIZE" \
  --ctc-weight "$CTC_WEIGHT" \
  --mtlalpha "$MTLALPHA" \
  --eval-every-epochs "$EVAL_EVERY_EPOCHS" \
  --eval-progress-every 128 \
  --save-best-checkpoint \
  --test-best-checkpoint \
  2>&1 | tee "$RUN_DIR/train.log"

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  label \
  --manifest-csv "$DERIVED" \
  --output-dir "$OUT/label_sanity" \
  --splits valid test \
  --label-per-gate 0.001

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  decode \
  --manifest-csv "$DERIVED" \
  --output-dir "$PINYIN_DECODE_OUT" \
  --splits valid test \
  --limit-per-split 0 \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$RUN_DIR/best_valid_checkpoint.pt" \
  --device cuda \
  --decode-mode "$DECODE_MODE" \
  --beam-size "$BEAM_SIZE" \
  --ctc-weight "$CTC_WEIGHT" \
  --video-reader "$VIDEO_READER" \
  --progress-every 32

"${UV_RUN[@]}" python - "$OUT" "$RUN_DIR" "$PINYIN_DECODE_OUT" "$BASELINE_NAME" "$BASELINE_TEST_PINYIN_PER" "$GATE_MAX_TEST_PINYIN_PER" "$GATE_MIN_ABSOLUTE_TEST_PINYIN_IMPROVEMENT" "$GATE_MAX_SHORT_RATE" "$GATE_MIN_LENGTH_RATIO" "$GATE_MAX_LENGTH_RATIO" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
decode_out = Path(sys.argv[3])
baseline_name = sys.argv[4]
baseline_test_per = float(sys.argv[5])
max_test_per = float(sys.argv[6])
min_improvement = float(sys.argv[7])
max_short = float(sys.argv[8])
min_ratio = float(sys.argv[9])
max_ratio = float(sys.argv[10])

train_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
pinyin_metrics = json.loads((decode_out / "metrics.json").read_text(encoding="utf-8"))
test_metrics = pinyin_metrics.get("split_metrics", {}).get("test", {})
valid_metrics = pinyin_metrics.get("split_metrics", {}).get("valid", {})
test_per = test_metrics.get("pinyin_per")
test_short = test_metrics.get("short_pinyin_hypothesis_rate")
test_ratio = test_metrics.get("avg_hyp_ref_pinyin_length_ratio")
improvement = None if test_per is None else baseline_test_per - float(test_per)
summary = {
    "run_id": "C44_cnvsrc2024_native_char_capped_gate",
    "variant": run_dir.name,
    "train_metrics_path": str(run_dir / "metrics.json"),
    "pinyin_metrics_path": str(decode_out / "metrics.json"),
    "baseline_name": baseline_name,
    "baseline_test_pinyin_per": baseline_test_per,
    "max_test_pinyin_per": max_test_per,
    "min_absolute_test_pinyin_improvement": min_improvement,
    "gate_max_short_rate": max_short,
    "gate_min_length_ratio": min_ratio,
    "gate_max_length_ratio": max_ratio,
    "char_token_test_error_rate": train_metrics.get("per"),
    "char_token_best_valid_error_rate": train_metrics.get("best_valid_per"),
    "char_token_best_valid_epoch": train_metrics.get("best_valid_epoch"),
    "aggregate_pinyin_per": pinyin_metrics.get("pinyin_per"),
    "aggregate_char_cer": pinyin_metrics.get("char_cer"),
    "aggregate_short_pinyin_hypothesis_rate": pinyin_metrics.get("short_pinyin_hypothesis_rate"),
    "aggregate_avg_hyp_ref_pinyin_length_ratio": pinyin_metrics.get("avg_hyp_ref_pinyin_length_ratio"),
    "valid_pinyin_per": valid_metrics.get("pinyin_per"),
    "test_pinyin_per": test_per,
    "test_short_pinyin_hypothesis_rate": test_short,
    "test_avg_hyp_ref_pinyin_length_ratio": test_ratio,
    "test_pinyin_sequence_exact_rate": test_metrics.get("pinyin_sequence_exact_rate"),
    "absolute_test_pinyin_improvement": improvement,
}
summary["pass"] = (
    test_per is not None
    and test_short is not None
    and test_ratio is not None
    and float(test_per) <= max_test_per
    and improvement is not None
    and improvement >= min_improvement
    and float(test_short) <= max_short
    and min_ratio <= float(test_ratio) <= max_ratio
)
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
