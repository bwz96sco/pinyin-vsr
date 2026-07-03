#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

RUN_ID="${RUN_ID:-C75F_ctc_heavy_probe_mtlalpha07}"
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
CHECKPOINT="${CHECKPOINT:-$CAMPAIGN_ROOT/C71E_lower_lr_recipe_retry/c71d_full_recipe_train/best_valid_checkpoint.pt}"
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
EPOCHS="${EPOCHS:-4}"
MTLALPHA="${MTLALPHA:-0.7}"
LR="${LR:-0.00003}"
FRONTEND_LR="${FRONTEND_LR:-0.000002}"
ENCODER_BOTTOM_LR="${ENCODER_BOTTOM_LR:-0.000005}"
ENCODER_MIDDLE_LR="${ENCODER_MIDDLE_LR:-0.00001}"
ENCODER_TOP_LR="${ENCODER_TOP_LR:-0.00003}"
HEAD_LR="${HEAD_LR:-0.00006}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-2}"
BASELINE_VALID_PER="${BASELINE_VALID_PER:-0.6161457475516591}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\ncheckpoint=%s\nmtlalpha=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$CHECKPOINT" "$MTLALPHA"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$DATA_ROOT" "$CHECKPOINT" "$TRAIN_CSV" "$VALID_CSV" "$REFS_CSV" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

TRAIN_DIR="$OUT/c75f_train"
mkdir -p "$TRAIN_DIR"
if [[ ! -f "$TRAIN_DIR/metrics.json" ]]; then
  PYTHONUNBUFFERED=1 "$UV" run python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$CHECKPOINT" \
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
    --decode-mode ctc_greedy \
    --beam-size 5 \
    --ctc-weight "$MTLALPHA" \
    --length-bonus 0.0 \
    --mtlalpha "$MTLALPHA" \
    --eval-every-epochs 1 \
    --eval-progress-every 250 \
    --lr-scheduler warmup_cosine \
    --warmup-ratio 0.05 \
    --min-lr-scale 0.01 \
    --early-stop-patience "$EARLY_STOP_PATIENCE" \
    --save-best-checkpoint \
    --save-eval-checkpoints \
    --test-best-checkpoint
else
  echo "skip_existing_training $TRAIN_DIR/metrics.json"
fi

"$UV" run python - "$OUT" "$TRAIN_DIR" "$BASELINE_VALID_PER" <<'PY'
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
evals = []
log_path = train_dir / "training_log.csv"
if log_path.exists():
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("valid_per"):
                evals.append({"epoch": int(row["epoch"]), "valid_per": float(row["valid_per"])})
improvement = baseline - best if best is not None else None
if best is None:
    verdict = "incomplete"
    decision = "C75F missing metrics."
elif best <= 0.606:
    verdict = "official_unlock_candidate"
    decision = "C75F reaches valid <= 0.606; run confirmation valid decode before official test."
elif best <= 0.610:
    verdict = "near_unlock_robustness_required"
    decision = "C75F reaches <= 0.610 but not <= 0.606; keep official locked and run robustness check."
elif best <= baseline + 0.003:
    verdict = "near_incumbent_movement"
    decision = "C75F is within +0.003 of incumbent; a CTC-only mtlalpha=1.0 fallback is allowed."
elif best < baseline:
    verdict = "small_valid_improvement"
    decision = "C75F improves over C71E but misses the <= 0.610 campaign gate."
else:
    verdict = "no_valid_improvement"
    decision = "C75F does not improve; do not run mtlalpha=1.0 fallback unless separately approved."
gate = {
    "campaign_id": "C75F",
    "verdict": verdict,
    "baseline_valid_per": baseline,
    "best_valid_per": best,
    "improvement": improvement,
    "evals": evals,
    "official_test_locked": not (best is not None and best <= 0.606),
    "decision": decision,
}
(out / "gate_summary.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(gate, indent=2, ensure_ascii=False))
PY

date -Iseconds > "$OUT/finished_at.txt"
