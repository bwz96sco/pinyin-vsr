#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/C73A_xmyf22_preflight}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/agentic_rl/vllm_qwen_env}"
UV="${UV:-$PYTHON_ENV/bin/uv}"
PYTHON="$PYTHON_ENV/bin/python"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

COMMON=(
  --cnvsrc-root code/worktrees/cnvsrc2023-pinyin
  --model-json models/mpc001_cmlr/CMLR_V_WER8.0/model.json
  --checkpoint-path models/mpc001_cmlr/CMLR_V_WER8.0/model.pth
  --units-path runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer/pinyin_units.txt
  --data-root runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data
  --train-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/train30341.csv
  --valid-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/valid1959.csv
  --test-csv runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/valid1959.csv
  --refs-csv runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv
  --device cuda
  --seed 20260630
  --batch-size 1
  --eval-batch-size 1
  --max-train-samples 4
  --max-valid-samples 4
  --max-test-samples 4
  --max-frames 160
  --frame-size 88
  --video-reader opencv
  --num-workers 0
  --mtlalpha 0.3
  --decode-mode ctc_greedy
  --max-eval-batches 1
)

run_py() {
  # Prefer uv per project rules, while reusing the vLLM env that already has torch/cv2.
  source "$PYTHON_ENV/bin/activate"
  if [ ! -x "$UV" ]; then
    UV="$(command -v uv)"
  fi
  "$UV" run --active --no-sync --no-project "$@"
}

{
  echo "timestamp=$(date -Iseconds)"
  hostname
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
  "$PYTHON" - <<'PY'
import importlib, json
mods = ["torch", "cv2", "numpy", "yaml"]
print(json.dumps({m: getattr(importlib.import_module(m), "__version__", "ok") for m in mods}, indent=2))
PY
} | tee "$OUT/environment_snapshot.txt"

run_py python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${COMMON[@]}" \
  --loader-audit-only \
  --output-dir "$OUT/loader_audit" 2>&1 | tee "$OUT/loader_audit.log"

run_py python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
  "${COMMON[@]}" \
  --probe-only \
  --freeze-encoder-epochs 0 \
  --trainable-scope all \
  --freeze-batchnorm \
  --output-dir "$OUT/probe_all" 2>&1 | tee "$OUT/probe_all.log"

date -Iseconds > "$OUT/finished_at.txt"
echo '{"status":"pass","next_action":"run C73B controls"}' > "$OUT/gate_summary.json"
