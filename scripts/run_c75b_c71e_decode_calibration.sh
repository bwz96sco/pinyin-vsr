#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

RUN_ID="${RUN_ID:-C75B_c71e_decode_calibration}"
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
VALID_CSV="${VALID_CSV:-$SPLIT_ROOT/valid1959.csv}"
REFS_CSV="${REFS_CSV:-$SPLIT_ROOT/pinyin_refs_c68c.csv}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-20260703}"
MAX_FRAMES="${MAX_FRAMES:-520}"
FRAME_SIZE="${FRAME_SIZE:-88}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
EXPECTED_IDENTITY_PER="${EXPECTED_IDENTITY_PER:-0.6161457475516591}"
BLANK_PENALTIES="${BLANK_PENALTIES:-0,0.25,0.5,0.75,1.0,1.5,2.0}"
TEMPERATURES="${TEMPERATURES:-0.8,1.0,1.2}"
PINYIN_BONUSES="${PINYIN_BONUSES:-0,0.1,0.2,0.3,0.5}"
EOS_PENALTIES="${EOS_PENALTIES:-0}"

cd "$ROOT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/runner.log") 2>&1

date -Iseconds > "$OUT/started_at.txt"
printf "run_id=%s\nroot=%s\nout=%s\ncheckpoint=%s\n" "$RUN_ID" "$ROOT" "$OUT" "$C71E_CHECKPOINT"

for path in "$UV" "$CNVSRC_ROOT" "$CONFIG" "$UNITS" "$DATA_ROOT" "$C71E_CHECKPOINT" "$VALID_CSV" "$REFS_CSV" \
  code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  code/pinyin-vsr/scripts/sweep_ctc_decode_calibration.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path"
    exit 2
  fi
done

PYTHONUNBUFFERED=1 "$UV" run python code/pinyin-vsr/scripts/sweep_ctc_decode_calibration.py \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint "c71e_best=$C71E_CHECKPOINT" \
  --units-path "$UNITS" \
  --data-root "$DATA_ROOT" \
  --eval-csv "$VALID_CSV" \
  --refs-csv "$REFS_CSV" \
  --output-dir "$OUT" \
  --device "$DEVICE" \
  --seed "$SEED" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --max-frames "$MAX_FRAMES" \
  --frame-size "$FRAME_SIZE" \
  --video-reader opencv \
  --num-workers "$NUM_WORKERS" \
  --mtlalpha 0.3 \
  --blank-penalties "$BLANK_PENALTIES" \
  --temperatures "$TEMPERATURES" \
  --pinyin-bonuses "$PINYIN_BONUSES" \
  --eos-penalties "$EOS_PENALTIES" \
  --expected-identity-per "$EXPECTED_IDENTITY_PER" \
  --reuse-cache

"$UV" run python - "$OUT" "$EXPECTED_IDENTITY_PER" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
baseline = float(sys.argv[2])
summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
best = summary.get("global_best") or {}
best_per = float(best["per"]) if best.get("per") is not None else None
identity_path = out / "c71e_best" / "identity_check.json"
identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else {}
improvement = baseline - best_per if best_per is not None else None
if best_per is None:
    verdict = "incomplete"
    decision = "C75B missing decode sweep result."
elif identity.get("status") == "fail":
    verdict = "identity_mismatch"
    decision = "C75B identity row does not reproduce C71E baseline; do not use sweep."
elif improvement is not None and improvement >= 0.005:
    verdict = "use_calibrated_decode"
    decision = "C75B found a useful no-training calibration improvement."
elif improvement is not None and improvement > 0:
    verdict = "tiny_calibration_gain"
    decision = "C75B found only tiny calibration gain; training improvement remains priority."
else:
    verdict = "no_calibration_gain"
    decision = "C75B did not improve over C71E greedy; continue with CNVSRC training changes."
gate = {
    "campaign_id": "C75B",
    "verdict": verdict,
    "baseline_valid_per": baseline,
    "best_valid_per": best_per,
    "improvement": improvement,
    "best": best,
    "identity": identity,
    "decision": decision,
}
(out / "gate_summary.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(gate, indent=2, ensure_ascii=False))
PY

date -Iseconds > "$OUT/finished_at.txt"
