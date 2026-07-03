#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C39_cnvsrc2024_mixed_decoder_capped_generalization}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2024/model_avg_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="$MANIFEST_ROOT/cnvsrc_data"
UNITS="$MANIFEST_ROOT/tokenizer/pinyin_units.txt"
SEED="${SEED:-20260626}"
TRAIN_SIZE="${TRAIN_SIZE:-512}"
VALID_SIZE="${VALID_SIZE:-128}"
TEST_SIZE="${TEST_SIZE:-128}"
DEFAULT_SPLIT_ROOT="runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128"
SPLIT_ROOT="${SPLIT_ROOT:-$DEFAULT_SPLIT_ROOT}"
EPOCHS="${EPOCHS:-40}"
MAX_FRAMES="${MAX_FRAMES:-220}"
LR="${LR:-0.0001}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-5}"
FREEZE_ENCODER_EPOCHS="${FREEZE_ENCODER_EPOCHS:-1}"
TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-all}"
DECODE_MODE="${DECODE_MODE:-beam}"
BEAM_SIZE="${BEAM_SIZE:-10}"
CTC_WEIGHT="${CTC_WEIGHT:-0.3}"
BASELINE_NAME="${BASELINE_NAME:-C35_cnvsrc2024_original_char_c5r_decode_gate}"
BASELINE_TEST_PER="${BASELINE_TEST_PER:-0.8190184049079755}"
SECONDARY_BASELINE_NAME="${SECONDARY_BASELINE_NAME:-C30_cnvsrc_char_spm_mixed_decoder_gate}"
SECONDARY_BASELINE_TEST_PER="${SECONDARY_BASELINE_TEST_PER:-0.8177914110429448}"
MIN_ABSOLUTE_IMPROVEMENT="${MIN_ABSOLUTE_IMPROVEMENT:-0.08}"
GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.75}"
GATE_PREFERRED_TEST_PER="${GATE_PREFERRED_TEST_PER:-0.65}"
GATE_MAX_SHORT="${GATE_MAX_SHORT:-0.20}"
GATE_MIN_LEN_RATIO="${GATE_MIN_LEN_RATIO:-0.75}"
GATE_MAX_LEN_RATIO="${GATE_MAX_LEN_RATIO:-1.25}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DATA_ROOT" "$UNITS" code/pinyin-vsr/scripts/make_cnvsrc_disjoint_subset.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with pypinyin --with opencv-python-headless --with numpy --with torch --with torchvision)

if [[ ! -f "$SPLIT_ROOT/split_audit.json" ]]; then
  if [[ "$SPLIT_ROOT" == "$DEFAULT_SPLIT_ROOT" ]]; then
    SPLIT_ROOT="$OUT/random_split_${TRAIN_SIZE}_${VALID_SIZE}_${TEST_SIZE}_seed${SEED}"
  fi
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/make_cnvsrc_disjoint_subset.py \
    --manifest-root "$MANIFEST_ROOT" \
    --output-dir "$SPLIT_ROOT" \
    --train-size "$TRAIN_SIZE" \
    --valid-size "$VALID_SIZE" \
    --test-size "$TEST_SIZE" \
    --seed "$SEED"
fi

SPLIT_DATA="$SPLIT_ROOT/data"
TRAIN_CSV="$SPLIT_DATA/train${TRAIN_SIZE}.csv"
VALID_CSV="$SPLIT_DATA/valid${VALID_SIZE}.csv"
TEST_CSV="$SPLIT_DATA/test${TEST_SIZE}.csv"
REFS="$SPLIT_DATA/pinyin_refs_subset.csv"

for path in "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS" "$SPLIT_ROOT/split_audit.json"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=C39_cnvsrc2024_mixed_decoder_capped_generalization\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "config=%s\n" "$CONFIG"
  printf "split_root=%s\n" "$SPLIT_ROOT"
  printf "train_size=%s\n" "$TRAIN_SIZE"
  printf "valid_size=%s\n" "$VALID_SIZE"
  printf "test_size=%s\n" "$TEST_SIZE"
  printf "epochs=%s\n" "$EPOCHS"
  printf "eval_every_epochs=%s\n" "$EVAL_EVERY_EPOCHS"
  printf "max_frames=%s\n" "$MAX_FRAMES"
  printf "lr=%s\n" "$LR"
  printf "freeze_encoder_epochs=%s\n" "$FREEZE_ENCODER_EPOCHS"
  printf "trainable_scope=%s\n" "$TRAINABLE_SCOPE"
  printf "decode_mode=%s\n" "$DECODE_MODE"
  printf "beam_size=%s\n" "$BEAM_SIZE"
  printf "ctc_weight=%s\n" "$CTC_WEIGHT"
  printf "baseline_name=%s\n" "$BASELINE_NAME"
  printf "baseline_test_per=%s\n" "$BASELINE_TEST_PER"
  printf "secondary_baseline_name=%s\n" "$SECONDARY_BASELINE_NAME"
  printf "secondary_baseline_test_per=%s\n" "$SECONDARY_BASELINE_TEST_PER"
  printf "min_absolute_improvement=%s\n" "$MIN_ABSOLUTE_IMPROVEMENT"
  printf "gate_max_test_per=%s\n" "$GATE_MAX_TEST_PER"
  printf "gate_preferred_test_per=%s\n" "$GATE_PREFERRED_TEST_PER"
  printf "gate_max_short=%s\n" "$GATE_MAX_SHORT"
  printf "gate_len_ratio_range=%s..%s\n" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO"
  sha256sum "$CHECKPOINT"
  git -C "$CNVSRC_ROOT" rev-parse HEAD
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS"
  cat "$SPLIT_ROOT/split_audit.json"
} | tee "$OUT/preflight.log"

RUN_DIR="$OUT/train${TRAIN_SIZE}_valid${VALID_SIZE}_test${TEST_SIZE}_mixed_e${EPOCHS}_${TRAINABLE_SCOPE}_freeze${FREEZE_ENCODER_EPOCHS}_${DECODE_MODE}_ctc${CTC_WEIGHT//./p}"
mkdir -p "$RUN_DIR"

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" python \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$CHECKPOINT" \
  --units-path "$UNITS" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAIN_CSV" \
  --valid-csv "$VALID_CSV" \
  --test-csv "$TEST_CSV" \
  --refs-csv "$REFS" \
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
  --video-reader opencv \
  --cache-videos \
  --decode-mode "$DECODE_MODE" \
  --beam-size "$BEAM_SIZE" \
  --ctc-weight "$CTC_WEIGHT" \
  --eval-every-epochs "$EVAL_EVERY_EPOCHS" \
  --eval-progress-every 32 \
  --save-best-checkpoint \
  --test-best-checkpoint \
  2>&1 | tee "$RUN_DIR/train.log"

"${UV_RUN[@]}" python - "$OUT" "$RUN_DIR" "$BASELINE_NAME" "$BASELINE_TEST_PER" "$SECONDARY_BASELINE_NAME" "$SECONDARY_BASELINE_TEST_PER" "$MIN_ABSOLUTE_IMPROVEMENT" "$GATE_MAX_TEST_PER" "$GATE_PREFERRED_TEST_PER" "$GATE_MAX_SHORT" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
baseline_name = sys.argv[3]
baseline_per = float(sys.argv[4])
secondary_baseline_name = sys.argv[5]
secondary_baseline_per = float(sys.argv[6])
min_improvement = float(sys.argv[7])
max_per = float(sys.argv[8])
preferred_per = float(sys.argv[9])
max_short = float(sys.argv[10])
min_ratio = float(sys.argv[11])
max_ratio = float(sys.argv[12])
metrics_path = run_dir / "metrics.json"
summary = {
    "run_id": "C39_cnvsrc2024_mixed_decoder_capped_generalization",
    "variant": run_dir.name,
    "metrics_path": str(metrics_path),
    "exists": metrics_path.exists(),
    "baseline_name": baseline_name,
    "baseline_test_per": baseline_per,
    "secondary_baseline_name": secondary_baseline_name,
    "secondary_baseline_test_per": secondary_baseline_per,
    "min_absolute_improvement": min_improvement,
    "max_test_per": max_per,
    "preferred_test_per": preferred_per,
    "max_short_hypothesis_rate": max_short,
    "min_mean_hyp_ref_length_ratio": min_ratio,
    "max_mean_hyp_ref_length_ratio": max_ratio,
}
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    per = metrics.get("per")
    short = metrics.get("short_hypothesis_rate")
    ratio = metrics.get("mean_hyp_ref_length_ratio")
    primary_improvement = None if per is None else baseline_per - float(per)
    secondary_improvement = None if per is None else secondary_baseline_per - float(per)
    summary.update(
        {
            "per": per,
            "short_hypothesis_rate": short,
            "mean_hyp_ref_length_ratio": ratio,
            "sequence_exact_rate": metrics.get("sequence_exact_rate"),
            "best_valid_per": metrics.get("best_valid_per"),
            "best_valid_epoch": metrics.get("best_valid_epoch"),
            "best_checkpoint_score": metrics.get("best_checkpoint_score"),
            "sample_count": metrics.get("sample_count"),
            "absolute_improvement": primary_improvement,
            "secondary_absolute_improvement": secondary_improvement,
            "preferred_pass": per is not None and float(per) <= preferred_per,
        }
    )
    pass_core = (
        per is not None
        and short is not None
        and ratio is not None
        and float(per) <= max_per
        and float(short) <= max_short
        and min_ratio <= float(ratio) <= max_ratio
    )
    pass_improvement = primary_improvement is not None and primary_improvement >= min_improvement
    summary["pass_core"] = pass_core
    summary["pass_improvement"] = pass_improvement
    summary["pass"] = pass_core and pass_improvement
else:
    summary["pass"] = False
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
