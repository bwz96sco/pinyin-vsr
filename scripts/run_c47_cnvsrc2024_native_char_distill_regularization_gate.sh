#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-C47_cnvsrc2024_native_char_distill_regularization_gate}"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
DISTILL_CHECKPOINT="${DISTILL_CHECKPOINT:-$CHECKPOINT}"
UNITS="${UNITS:-$CNVSRC_ROOT/datamodule/char_units.txt}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
C44_ROOT="${C44_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C44_cnvsrc2024_native_char_capped_gate}"
CHAR_DATA="${CHAR_DATA:-$C44_ROOT/native_char_c5r_data}"
DERIVED_MANIFEST="${DERIVED_MANIFEST:-$C44_ROOT/c5r_valid_test_fixed_manifest.csv}"
TRAIN_CSV="${TRAIN_CSV:-$CHAR_DATA/train512.csv}"
VALID_CSV="${VALID_CSV:-$CHAR_DATA/valid128.csv}"
TEST_CSV="${TEST_CSV:-$CHAR_DATA/test128.csv}"
TRAIN_SIZE="${TRAIN_SIZE:-512}"
VALID_SIZE="${VALID_SIZE:-128}"
TEST_SIZE="${TEST_SIZE:-128}"
EPOCHS="${EPOCHS:-10}"
MAX_FRAMES="${MAX_FRAMES:-220}"
LR="${LR:-0.00005}"
SEED="${SEED:-20260626}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-1}"
FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-1}"
TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-all}"
VIDEO_READER="${VIDEO_READER:-opencv}"
MTLALPHA="${MTLALPHA:-0.1}"
DECODE_MODE="${DECODE_MODE:-ctc_greedy}"
BEAM_SIZE="${BEAM_SIZE:-10}"
CTC_WEIGHT="${CTC_WEIGHT:-1.0}"
DISTILL_WEIGHT="${DISTILL_WEIGHT:-0.05}"
DISTILL_TEMPERATURE="${DISTILL_TEMPERATURE:-2.0}"
DISTILL_CTC_WEIGHT="${DISTILL_CTC_WEIGHT:-1.0}"
DISTILL_DECODER_WEIGHT="${DISTILL_DECODER_WEIGHT:-0.25}"
BASELINE_NAME="${BASELINE_NAME:-C41_cnvsrc2024_original_char_decode_sweep}"
BASELINE_TEST_PINYIN_PER="${BASELINE_TEST_PINYIN_PER:-0.8190184049079755}"
C45_TEST_PINYIN_PER="${C45_TEST_PINYIN_PER:-0.7683026584867075}"
C46_TEST_PINYIN_PER="${C46_TEST_PINYIN_PER:-0.7977505112474438}"
GATE_MAX_TEST_PINYIN_PER="${GATE_MAX_TEST_PINYIN_PER:-0.75}"
GATE_MIN_ABSOLUTE_TEST_PINYIN_IMPROVEMENT="${GATE_MIN_ABSOLUTE_TEST_PINYIN_IMPROVEMENT:-0.05}"
GATE_MAX_SHORT_RATE="${GATE_MAX_SHORT_RATE:-0.20}"
GATE_MIN_LENGTH_RATIO="${GATE_MIN_LENGTH_RATIO:-0.70}"
GATE_MAX_LENGTH_RATIO="${GATE_MAX_LENGTH_RATIO:-1.30}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in \
  "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DISTILL_CHECKPOINT" "$UNITS" "$DATA_ROOT" \
  "$CHAR_DATA" "$DERIVED_MANIFEST" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py
do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with pypinyin --with opencv-python-headless --with numpy --with torch --with torchvision)
MTLALPHA_SLUG="${MTLALPHA/./p}"
CTC_WEIGHT_SLUG="${CTC_WEIGHT/./p}"
DISTILL_WEIGHT_SLUG="${DISTILL_WEIGHT/./p}"
PROBE_DIR="$OUT/probe_native_char_distill"
RUN_DIR="$OUT/train${TRAIN_SIZE}_valid${VALID_SIZE}_test${TEST_SIZE}_nativechar_mtlalpha${MTLALPHA_SLUG}_distill${DISTILL_WEIGHT_SLUG}_e${EPOCHS}_${TRAINABLE_SCOPE}_freeze${FREEZE_ENCODER_EPOCHS}_${DECODE_MODE}_ctc${CTC_WEIGHT_SLUG}_eval${EVAL_EVERY_EPOCHS}"
PINYIN_DECODE_OUT="$OUT/char_to_pinyin_eval_best_${DECODE_MODE}_ctc${CTC_WEIGHT_SLUG}_valid${VALID_SIZE}_test${TEST_SIZE}"
mkdir -p "$PROBE_DIR" "$RUN_DIR" "$PINYIN_DECODE_OUT"

{
  printf "run_id=%s\n" "$RUN_ID"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "delta=native_character_adaptation_with_public_checkpoint_functional_distillation\n"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "distill_checkpoint=%s\n" "$DISTILL_CHECKPOINT"
  printf "distill_weight=%s\n" "$DISTILL_WEIGHT"
  printf "distill_temperature=%s\n" "$DISTILL_TEMPERATURE"
  printf "distill_ctc_weight=%s\n" "$DISTILL_CTC_WEIGHT"
  printf "distill_decoder_weight=%s\n" "$DISTILL_DECODER_WEIGHT"
  printf "char_units=%s\n" "$UNITS"
  printf "char_data=%s\n" "$CHAR_DATA"
  printf "derived_manifest=%s\n" "$DERIVED_MANIFEST"
  printf "train_csv=%s\n" "$TRAIN_CSV"
  printf "valid_csv=%s\n" "$VALID_CSV"
  printf "test_csv=%s\n" "$TEST_CSV"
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
  printf "c45_test_pinyin_per=%s\n" "$C45_TEST_PINYIN_PER"
  printf "c46_test_pinyin_per=%s\n" "$C46_TEST_PINYIN_PER"
  sha256sum "$CHECKPOINT"
  sha256sum "$DISTILL_CHECKPOINT"
  git -C "$CNVSRC_ROOT" rev-parse HEAD
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$DERIVED_MANIFEST"
  if [[ -f "$CHAR_DATA/native_char_data_summary.json" ]]; then
    cat "$CHAR_DATA/native_char_data_summary.json"
  fi
} | tee "$OUT/preflight.log"

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  date -Iseconds > "$OUT/preflight_only_finished_at.txt"
  printf "preflight_only_passed=1\n" | tee -a "$OUT/preflight.log"
  exit 0
fi

COMMON_TRAIN_ARGS=(
  --cnvsrc-root "$CNVSRC_ROOT"
  --config-path "$CONFIG"
  --checkpoint-path "$CHECKPOINT"
  --units-path "$UNITS"
  --data-root "$DATA_ROOT"
  --train-csv "$TRAIN_CSV"
  --valid-csv "$VALID_CSV"
  --test-csv "$TEST_CSV"
  --device cuda
  --seed "$SEED"
  --batch-size 1
  --eval-batch-size 1
  --lr "$LR"
  --weight-decay 0.03
  --freeze-encoder-epochs "$FREEZE_ENCODER_EPOCHS"
  --trainable-scope "$TRAINABLE_SCOPE"
  --max-frames "$MAX_FRAMES"
  --frame-size 88
  --video-reader "$VIDEO_READER"
  --cache-videos
  --decode-mode "$DECODE_MODE"
  --beam-size "$BEAM_SIZE"
  --ctc-weight "$CTC_WEIGHT"
  --mtlalpha "$MTLALPHA"
  --distill-checkpoint-path "$DISTILL_CHECKPOINT"
  --distill-weight "$DISTILL_WEIGHT"
  --distill-temperature "$DISTILL_TEMPERATURE"
  --distill-ctc-weight "$DISTILL_CTC_WEIGHT"
  --distill-decoder-weight "$DISTILL_DECODER_WEIGHT"
)

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" \
  python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${COMMON_TRAIN_ARGS[@]}" \
  --output-dir "$PROBE_DIR" \
  --epochs 1 \
  --probe-only \
  2>&1 | tee "$PROBE_DIR/probe.log"

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" \
  python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${COMMON_TRAIN_ARGS[@]}" \
  --output-dir "$RUN_DIR" \
  --epochs "$EPOCHS" \
  --eval-every-epochs "$EVAL_EVERY_EPOCHS" \
  --eval-progress-every 128 \
  --save-best-checkpoint \
  --test-best-checkpoint \
  2>&1 | tee "$RUN_DIR/train.log"

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  label \
  --manifest-csv "$DERIVED_MANIFEST" \
  --output-dir "$OUT/label_sanity" \
  --splits valid test \
  --label-per-gate 0.001

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  decode \
  --manifest-csv "$DERIVED_MANIFEST" \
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

"${UV_RUN[@]}" python - "$OUT" "$RUN_DIR" "$PINYIN_DECODE_OUT" "$BASELINE_NAME" "$BASELINE_TEST_PINYIN_PER" "$C45_TEST_PINYIN_PER" "$C46_TEST_PINYIN_PER" "$GATE_MAX_TEST_PINYIN_PER" "$GATE_MIN_ABSOLUTE_TEST_PINYIN_IMPROVEMENT" "$GATE_MAX_SHORT_RATE" "$GATE_MIN_LENGTH_RATIO" "$GATE_MAX_LENGTH_RATIO" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
decode_out = Path(sys.argv[3])
baseline_name = sys.argv[4]
baseline_test_per = float(sys.argv[5])
c45_test_per = float(sys.argv[6])
c46_test_per = float(sys.argv[7])
max_test_per = float(sys.argv[8])
min_improvement = float(sys.argv[9])
max_short = float(sys.argv[10])
min_ratio = float(sys.argv[11])
max_ratio = float(sys.argv[12])

train_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
pinyin_metrics = json.loads((decode_out / "metrics.json").read_text(encoding="utf-8"))
label_sanity = json.loads((out / "label_sanity" / "label_sanity.json").read_text(encoding="utf-8"))
test_metrics = pinyin_metrics.get("split_metrics", {}).get("test", {})
valid_metrics = pinyin_metrics.get("split_metrics", {}).get("valid", {})
test_per = test_metrics.get("pinyin_per")
test_short = test_metrics.get("short_pinyin_hypothesis_rate")
test_ratio = test_metrics.get("avg_hyp_ref_pinyin_length_ratio")
improvement = None if test_per is None else baseline_test_per - float(test_per)
improvement_over_c45 = None if test_per is None else c45_test_per - float(test_per)
improvement_over_c46 = None if test_per is None else c46_test_per - float(test_per)
summary = {
    "run_id": "C47_cnvsrc2024_native_char_distill_regularization_gate",
    "variant": run_dir.name,
    "delta": "native-character adaptation with public-checkpoint functional distillation",
    "train_metrics_path": str(run_dir / "metrics.json"),
    "pinyin_metrics_path": str(decode_out / "metrics.json"),
    "label_verdict": label_sanity.get("verdict"),
    "baseline_name": baseline_name,
    "baseline_test_pinyin_per": baseline_test_per,
    "c45_test_pinyin_per": c45_test_per,
    "c46_test_pinyin_per": c46_test_per,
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
    "absolute_test_pinyin_improvement_vs_baseline": improvement,
    "absolute_test_pinyin_improvement_vs_c45": improvement_over_c45,
    "absolute_test_pinyin_improvement_vs_c46": improvement_over_c46,
}
summary["pass"] = (
    label_sanity.get("verdict") == "pass"
    and test_per is not None
    and test_short is not None
    and test_ratio is not None
    and float(test_per) <= max_test_per
    and improvement is not None
    and improvement >= min_improvement
    and float(test_short) <= max_short
    and min_ratio <= float(test_ratio) <= max_ratio
)
summary["status"] = "passed" if summary["pass"] else "failed"
summary["decision"] = (
    "allow midscale gate only; full training still locked until midscale, recipe-lock, and dry-run pass"
    if summary["pass"]
    else "do not run midscale/full training from C47; move to stronger model or different architecture route"
)
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
