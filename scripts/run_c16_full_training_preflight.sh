#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C16_full_training_preflight}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2023-pinyin}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
CHECKPOINT="${CHECKPOINT:-models/cnvsrc2023/model_avg_last10_cncvs_4s_30s.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
C15_GATE_SUMMARY="${C15_GATE_SUMMARY:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C15_cnvsrc_ctc_scale10k_gate/gate_summary.json}"
MIN_FREE_GB="${MIN_FREE_GB:-200}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

STATUS="pass"
{
  printf "run_id=C16_full_training_preflight\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "root=%s\n" "$ROOT"
  printf "manifest_root=%s\n" "$MANIFEST_ROOT"
  printf "c15_gate_summary=%s\n" "$C15_GATE_SUMMARY"
  printf "min_free_gb=%s\n" "$MIN_FREE_GB"
} | tee "$OUT/preflight.log"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$MANIFEST_ROOT" "$MANIFEST_ROOT/cnvsrc_data" "$MANIFEST_ROOT/tokenizer/pinyin_units.txt" "$MANIFEST_ROOT/pinyin_refs.csv" code/pinyin-vsr/scripts/run_c17_cnvsrc_ctc_full_training.sh; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    STATUS="fail"
  fi
done

for split in train valid test; do
  path="$MANIFEST_ROOT/cnvsrc_data/chinese_lips_pinyin/${split}.csv"
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    STATUS="fail"
  else
    wc -l "$path" | tee -a "$OUT/preflight.log"
  fi
done

if [[ ! -e "$C15_GATE_SUMMARY" ]]; then
  printf "MISSING %s\n" "$C15_GATE_SUMMARY" | tee -a "$OUT/preflight.log"
  STATUS="blocked"
else
  set +e
  python - "$C15_GATE_SUMMARY" "$OUT/c15_gate_check.json" <<'PY' | tee -a "$OUT/preflight.log"
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
data = json.loads(source.read_text(encoding="utf-8"))
result = {
    "source": str(source),
    "pass": bool(data.get("pass")),
    "status": data.get("status"),
    "per": data.get("per"),
}
target.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2), flush=True)
raise SystemExit(0 if result["pass"] else 3)
PY
  code=$?
  set -e
  if [[ "$code" -ne 0 ]]; then
    STATUS="blocked"
  fi
fi

free_kb="$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')"
free_gb=$((free_kb / 1024 / 1024))
printf "free_gb=%s\n" "$free_gb" | tee -a "$OUT/preflight.log"
if (( free_gb < MIN_FREE_GB )); then
  STATUS="fail"
fi

if ! nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits > "$OUT/gpu_status.csv"; then
  STATUS="fail"
fi

if ! bash -n code/pinyin-vsr/scripts/run_c17_cnvsrc_ctc_full_training.sh; then
  STATUS="fail"
fi

python - "$OUT" "$STATUS" "$free_gb" "$MIN_FREE_GB" "$C15_GATE_SUMMARY" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
status = sys.argv[2]
free_gb = int(sys.argv[3])
min_free_gb = int(sys.argv[4])
c15_summary = Path(sys.argv[5])
c15_per = None
if c15_summary.exists():
    data = json.loads(c15_summary.read_text(encoding="utf-8"))
    c15_per = data.get("per")
summary = {
    "run_id": "C16_full_training_preflight",
    "status": status,
    "pass": status == "pass",
    "free_gb": free_gb,
    "min_free_gb": min_free_gb,
    "c15_gate_summary": str(c15_summary),
    "c15_test_per": c15_per,
}
(out / "preflight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
if c15_per is not None:
    launch = (
        "tmux new-session -d -s pinyin_c17_full "
        "\"cd /home/luopeng/project/pinyin-vsr-research && "
        f"C16_PREFLIGHT_PASSED=1 GATE_BASELINE_TEST_PER={c15_per} "
        "code/pinyin-vsr/scripts/run_c17_cnvsrc_ctc_full_training.sh "
        "runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C17_full_training_launch "
        "2>&1 | tee runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C17_full_training_launch/tmux.log\""
    )
    (out / "launch_command.txt").write_text(launch + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
[[ "$STATUS" == "pass" ]]
