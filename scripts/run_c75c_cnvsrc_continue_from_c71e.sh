#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

RUN_ID="${RUN_ID:-C75C_cnvsrc_continue_from_c71e_best_low_lr}"
OUT="${1:-runs/experiments/pinyin-vsr-full-training-readiness-2026/C75_cnvsrc_road_improvement/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-runs/experiments/pinyin-vsr-full-training-readiness-2026}"
SPLIT_ROOT="${SPLIT_ROOT:-$CAMPAIGN_ROOT/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="${DATA_ROOT:-$MANIFEST_ROOT/cnvsrc_data}"
UNITS="${UNITS:-$MANIFEST_ROOT/tokenizer/pinyin_units.txt}"
C71E_ROOT="${C71E_ROOT:-$CAMPAIGN_ROOT/C71E_lower_lr_recipe_retry}"
C71E_CHECKPOINT="${C71E_CHECKPOINT:-$C71E_ROOT/c71d_full_recipe_train/best_valid_checkpoint.pt}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_ROOT/train30341.csv}"
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-20260703}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
EPOCHS="${EPOCHS:-8}"
LR="${LR:-0.00003}"
FRONTEND_LR="${FRONTEND_LR:-0.000002}"
ENCODER_BOTTOM_LR="${ENCODER_BOTTOM_LR:-0.000005}"
ENCODER_MIDDLE_LR="${ENCODER_MIDDLE_LR:-0.00001}"
ENCODER_TOP_LR="${ENCODER_TOP_LR:-0.00003}"
HEAD_LR="${HEAD_LR:-0.00006}"
MTLALPHA="${MTLALPHA:-0.3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
MIN_LR_SCALE="${MIN_LR_SCALE:-0.01}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
EVAL_PROGRESS_EVERY="${EVAL_PROGRESS_EVERY:-250}"
C71E_BASELINE_PER="${C71E_BASELINE_PER:-0.6161457475516591}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\ncheckpoint=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$C71E_CHECKPOINT"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$DATA_ROOT" "$C71E_CHECKPOINT" "$TRAIN_CSV" "$VALID_CSV" "$REFS_CSV" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

TRAIN_DIR="$OUT/c75c_train"
mkdir -p "$TRAIN_DIR"
if [[ ! -f "$TRAIN_DIR/metrics.json" ]]; then
  PYTHONUNBUFFERED=1 "$UV" run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$C71E_CHECKPOINT" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$VALID_CSV" \
    --refs-csv "$REFS_CSV" \
    --output-dir "$TRAIN_DIR" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --optimizer-profile c69_layerwise \
    --frontend-lr "$FRONTEND_LR" \
    --encoder-bottom-lr "$ENCODER_BOTTOM_LR" \
    --encoder-middle-lr "$ENCODER_MIDDLE_LR" \
    --encoder-top-lr "$ENCODER_TOP_LR" \
    --head-lr "$HEAD_LR" \
    --weight-decay "$WEIGHT_DECAY" \
    --grad-clip "$GRAD_CLIP" \
    --freeze-encoder-epochs 0 \
    --trainable-scope all \
    --freeze-batchnorm \
    --max-frames "$MAX_FRAMES" \
    --frame-size "$FRAME_SIZE" \
    --video-reader opencv \
    --num-workers "$NUM_WORKERS" \
    --augment-speed-perturb \
    --augment-spatial-jitter 3 \
    --augment-horizontal-flip \
    --augment-photometric 0.10 \
    --augment-temporal-mask 8 \
    --augment-debug-dir "$TRAIN_DIR/augment_debug_frames" \
    --augment-debug-samples 16 \
    --decode-mode ctc_greedy \
    --beam-size 5 \
    --ctc-weight 0.3 \
    --length-bonus 0.0 \
    --mtlalpha "$MTLALPHA" \
    --eval-every-epochs 1 \
    --eval-progress-every "$EVAL_PROGRESS_EVERY" \
    --lr-scheduler warmup_cosine \
    --warmup-ratio "$WARMUP_RATIO" \
    --min-lr-scale "$MIN_LR_SCALE" \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    --save-best-checkpoint \
    --save-eval-checkpoints \
    --test-best-checkpoint
else
  echo "skip_existing_training $TRAIN_DIR/metrics.json"
fi

"$UV" run python - "$OUT" "$TRAIN_DIR" "$C71E_BASELINE_PER" <<'PY'
import csv
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
train_dir = Path(sys.argv[2])
baseline = float(sys.argv[3])
metrics_path = train_dir / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
best = metrics.get("best_valid_per") or metrics.get("per")
best = float(best) if best is not None else None
epoch = metrics.get("best_valid_epoch")
evals = []
log_path = train_dir / "training_log.csv"
if log_path.exists():
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("valid_per"):
                evals.append(
                    {
                        "epoch": int(row["epoch"]),
                        "valid_per": float(row["valid_per"]),
                        "loss": float(row["loss"]) if row.get("loss") else None,
                        "loss_ctc": float(row["loss_ctc"]) if row.get("loss_ctc") else None,
                        "loss_att": float(row["loss_att"]) if row.get("loss_att") else None,
                    }
                )
improvement = baseline - best if best is not None else None
if best is None:
    verdict = "incomplete"
    decision = "C75C missing metrics; inspect training failure."
elif best <= 0.60:
    verdict = "strong_valid_improvement"
    decision = "C75C beats the 0.60 valid target; prepare official-test gate."
elif best < baseline:
    verdict = "valid_improvement"
    decision = "C75C improves over C71E; compare diagnostics before official test."
else:
    verdict = "no_valid_improvement"
    decision = "C75C does not beat C71E; keep C71E as incumbent and avoid longer continuation."
gate = {
    "campaign_id": "C75C",
    "verdict": verdict,
    "baseline_valid_per": baseline,
    "best_valid_per": best,
    "improvement": improvement,
    "best_valid_epoch": epoch,
    "evals": evals,
    "official_test_locked": True,
    "decision": decision,
}
(out / "gate_summary.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(gate, indent=2, ensure_ascii=False))
PY

date -Iseconds > "$OUT/finished_at.txt"
