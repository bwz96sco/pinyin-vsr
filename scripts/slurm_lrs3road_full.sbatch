#!/usr/bin/env bash
#SBATCH --job-name=lrs3road_full
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --output=runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/LRS3_road_full_slurm/logs/%j.out
#SBATCH --error=runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/LRS3_road_full_slurm/logs/%j.err
#SBATCH --time=3-00:00:00

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export PATH="$HOME/.local/bin:$PATH"
export UV="$HOME/.local/bin/uv"
export RUN_ID="LRS3_road_full_slurm"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export REQUIRE_TRAINFIT_PASS=1
export RUN_SHUFFLED_EVAL=1
export PREFLIGHT_ONLY=0
export PYTHONUNBUFFERED=1

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
  conda activate transformers
fi

echo "job_id=${SLURM_JOB_ID:-unknown}"
echo "host=$(hostname)"
echo "submit_dir=$SLURM_SUBMIT_DIR"
date -Iseconds
nvidia-smi

"$UV" run --active --no-sync --no-project python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable inside Slurm allocation")
PY

code/pinyin-vsr/scripts/run_lrs3road_full.sh \
  runs/experiments/pinyin-vsr-mpc001-lrs3-adaptation-2026/LRS3_road_full_slurm
