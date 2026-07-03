#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-C51B_usr2_lastblock_adaptation_gate}"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/$RUN_ID}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
UV_RUN=("$UV" run --python .venv-avhubert/bin/python)
USR2_ROOT="${USR2_ROOT:-code/worktrees/usr2}"
CHECKPOINT="${CHECKPOINT:-models/usr2/usr2_huge_ssl.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
SPLIT_ROOT="${SPLIT_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128}"
SPLIT_DATA="$SPLIT_ROOT/data"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_DATA/train512.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_DATA/valid128.csv}"
TEST_CSV="${TEST_CSV:-$SPLIT_DATA/test128.csv}"
REFS="${REFS:-$SPLIT_DATA/pinyin_refs_subset.csv}"
BASELINE_C45_TEST_PER="${BASELINE_C45_TEST_PER:-0.7683026584867075}"
BASELINE_C51A_TEST_PER="${BASELINE_C51A_TEST_PER:-0.8494887525562372}"
GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.75}"
GATE_MAX_SHORT="${GATE_MAX_SHORT:-0.20}"
GATE_MIN_LEN_RATIO="${GATE_MIN_LEN_RATIO:-0.70}"
GATE_MAX_LEN_RATIO="${GATE_MAX_LEN_RATIO:-1.30}"
MAX_FRAMES="${MAX_FRAMES:-264}"
TRAINABLE_ENCODER_LAYERS="${TRAINABLE_ENCODER_LAYERS:-1}"
TRAIN_ENCODER_AFTER_NORM="${TRAIN_ENCODER_AFTER_NORM:-1}"
EPOCHS="${EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
LR="${LR:-0.001}"
ENCODER_LR="${ENCODER_LR:-0.00001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.00001}"
ENCODER_WEIGHT_DECAY="${ENCODER_WEIGHT_DECAY:-0.00001}"
VARIANT_NAME="${VARIANT_NAME:-train512_valid128_test128_usr2_huge_ssl_last${TRAINABLE_ENCODER_LAYERS}_len${MAX_FRAMES}}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$USR2_ROOT" "$CHECKPOINT" "$MANIFEST_ROOT" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS" "$SPLIT_ROOT/split_audit.json"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

{
  printf "run_id=%s\n" "$RUN_ID"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "usr2_root=%s\n" "$USR2_ROOT"
  git -C "$USR2_ROOT" rev-parse HEAD
  printf "checkpoint=%s\n" "$CHECKPOINT"
  sha256sum "$CHECKPOINT"
  printf "split_root=%s\n" "$SPLIT_ROOT"
  printf "baseline_c45_test_per=%s\n" "$BASELINE_C45_TEST_PER"
  printf "baseline_c51a_test_per=%s\n" "$BASELINE_C51A_TEST_PER"
  printf "gate_max_test_per=%s\n" "$GATE_MAX_TEST_PER"
  printf "gate_max_short=%s\n" "$GATE_MAX_SHORT"
  printf "gate_len_ratio_range=%s..%s\n" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO"
  printf "max_frames=%s\n" "$MAX_FRAMES"
  printf "trainable_encoder_layers=%s\n" "$TRAINABLE_ENCODER_LAYERS"
  printf "train_encoder_after_norm=%s\n" "$TRAIN_ENCODER_AFTER_NORM"
  printf "epochs=%s\n" "$EPOCHS"
  printf "batch_size=%s\n" "$BATCH_SIZE"
  printf "encoder_lr=%s\n" "$ENCODER_LR"
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$REFS"
  cat "$SPLIT_ROOT/split_audit.json"
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true
} | tee "$OUT/preflight.log"

PROBE_DIR="$OUT/probe_online_lastblock"
mkdir -p "$PROBE_DIR"

TRAIN_ENCODER_AFTER_NORM_FLAG=()
if [[ "$TRAIN_ENCODER_AFTER_NORM" == "1" || "$TRAIN_ENCODER_AFTER_NORM" == "true" ]]; then
  TRAIN_ENCODER_AFTER_NORM_FLAG=(--train-encoder-after-norm)
fi

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_usr2_pinyin_ctc.py \
  --usr2-root "$USR2_ROOT" \
  --checkpoint-path "$CHECKPOINT" \
  --backbone huge \
  --manifest-root "$MANIFEST_ROOT" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAIN_CSV" \
  --valid-csv "$VALID_CSV" \
  --test-csv "$TEST_CSV" \
  --refs-csv "$REFS" \
  --output-dir "$PROBE_DIR" \
  --device cuda \
  --seed 20260626 \
  --batch-size 1 \
  --eval-batch-size 1 \
  --epochs 1 \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --online-encoder \
  --trainable-encoder-layers "$TRAINABLE_ENCODER_LAYERS" \
  "${TRAIN_ENCODER_AFTER_NORM_FLAG[@]}" \
  --encoder-lr "$ENCODER_LR" \
  --encoder-weight-decay "$ENCODER_WEIGHT_DECAY" \
  --max-train-samples 2 \
  --max-valid-samples 2 \
  --max-test-samples 2 \
  --max-frames "$MAX_FRAMES" \
  --num-workers 0 \
  --head-type bigru \
  --head-hidden-dim 768 \
  --head-dropout 0.2 \
  --blank-bias -2.0 \
  --probe-only 2>&1 | tee "$PROBE_DIR/probe.log"

RUN_DIR="$OUT/$VARIANT_NAME"
mkdir -p "$RUN_DIR"

PYTHONUNBUFFERED=1 "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_usr2_pinyin_ctc.py \
  --usr2-root "$USR2_ROOT" \
  --checkpoint-path "$CHECKPOINT" \
  --backbone huge \
  --manifest-root "$MANIFEST_ROOT" \
  --data-root "$DATA_ROOT" \
  --train-csv "$TRAIN_CSV" \
  --valid-csv "$VALID_CSV" \
  --test-csv "$TEST_CSV" \
  --refs-csv "$REFS" \
  --output-dir "$RUN_DIR" \
  --device cuda \
  --seed 20260626 \
  --batch-size "$BATCH_SIZE" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --online-encoder \
  --trainable-encoder-layers "$TRAINABLE_ENCODER_LAYERS" \
  "${TRAIN_ENCODER_AFTER_NORM_FLAG[@]}" \
  --encoder-lr "$ENCODER_LR" \
  --encoder-weight-decay "$ENCODER_WEIGHT_DECAY" \
  --max-frames "$MAX_FRAMES" \
  --num-workers 0 \
  --head-type bigru \
  --head-hidden-dim 768 \
  --head-dropout 0.2 \
  --blank-bias -2.0 \
  --save-best-checkpoint \
  --test-best-checkpoint \
  --success-per "$GATE_MAX_TEST_PER" \
  --success-short-hyp-rate "$GATE_MAX_SHORT" \
  --min-length-ratio "$GATE_MIN_LEN_RATIO" \
  --max-length-ratio "$GATE_MAX_LEN_RATIO" \
  --disable-collapse-stop 2>&1 | tee "$RUN_DIR/train.log"

"${UV_RUN[@]}" python - "$OUT" "$RUN_DIR" "$BASELINE_C45_TEST_PER" "$BASELINE_C51A_TEST_PER" "$GATE_MAX_TEST_PER" "$GATE_MAX_SHORT" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
c45 = float(sys.argv[3])
c51a = float(sys.argv[4])
max_per = float(sys.argv[5])
max_short = float(sys.argv[6])
min_ratio = float(sys.argv[7])
max_ratio = float(sys.argv[8])
metrics_path = run_dir / "metrics.json"
manifest_path = run_dir / "run_manifest.json"
summary = {
    "run_id": "C51B_usr2_lastblock_adaptation_gate",
    "variant": run_dir.name,
    "metrics_path": str(metrics_path),
    "baseline_c45_test_per": c45,
    "baseline_c51a_test_per": c51a,
    "max_test_per": max_per,
    "max_short_hypothesis_rate": max_short,
    "min_mean_hyp_ref_length_ratio": min_ratio,
    "max_mean_hyp_ref_length_ratio": max_ratio,
    "exists": metrics_path.exists(),
}
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary["trainable_parameter_count"] = manifest.get("trainable_parameter_count")
    summary["encoder_trainability"] = manifest.get("encoder_trainability")
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    per = metrics.get("per")
    short = metrics.get("short_hypothesis_rate")
    ratio = metrics.get("mean_hyp_ref_length_ratio")
    improvement_c45 = None if per is None else c45 - float(per)
    improvement_c51a = None if per is None else c51a - float(per)
    passed = (
        per is not None
        and short is not None
        and ratio is not None
        and float(per) <= max_per
        and float(per) < c45
        and float(short) <= max_short
        and min_ratio <= float(ratio) <= max_ratio
    )
    summary.update({
        "per": per,
        "absolute_improvement_over_c45": improvement_c45,
        "absolute_improvement_over_c51a": improvement_c51a,
        "short_hypothesis_rate": short,
        "mean_hyp_ref_length_ratio": ratio,
        "sequence_exact_rate": metrics.get("sequence_exact_rate"),
        "best_valid_per": metrics.get("best_valid_per"),
        "best_valid_epoch": metrics.get("best_valid_epoch"),
        "sample_count": metrics.get("sample_count"),
        "epochs_completed": metrics.get("epochs_completed"),
        "early_stop_reason": metrics.get("early_stop_reason"),
        "pass": passed,
    })
else:
    summary["pass"] = False
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
