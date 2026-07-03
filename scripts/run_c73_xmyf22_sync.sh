#!/usr/bin/env bash
set -euo pipefail

XHOST="${XHOST:-xmyf22}"
LHOST="${LHOST:-luopeng}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/xmyf/project/pinyin-vsr-research}"
LUOPENG_ROOT="${LUOPENG_ROOT:-/home/luopeng/project/pinyin-vsr-research}"

echo "== create remote root =="
ssh "$XHOST" "mkdir -p \
  '$REMOTE_ROOT/code/pinyin-vsr' \
  '$REMOTE_ROOT/code/worktrees/cnvsrc2023-pinyin' \
  '$REMOTE_ROOT/note/pinyin-vsr-vault/experiments' \
  '$REMOTE_ROOT/models' \
  '$REMOTE_ROOT/runs/experiments'"

echo "== sync local code and notes =="
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  code/pinyin-vsr/ "$XHOST:$REMOTE_ROOT/code/pinyin-vsr/"
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  code/worktrees/cnvsrc2023-pinyin/ "$XHOST:$REMOTE_ROOT/code/worktrees/cnvsrc2023-pinyin/"
rsync -az \
  research-quest.yaml research-events.jsonl "$XHOST:$REMOTE_ROOT/"
rsync -az \
  note/pinyin-vsr-vault/experiments/ "$XHOST:$REMOTE_ROOT/note/pinyin-vsr-vault/experiments/"

echo "== stream model/data from luopeng to xmyf22 =="
if ssh "$XHOST" "cd '$REMOTE_ROOT' && \
  test -f models/mpc001_cmlr/CMLR_V_WER8.0/model.pth && \
  test -d runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data && \
  test -f runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/train30341.csv"; then
  echo "large artifacts already present; skip tar stream"
else
  ssh "$LHOST" "cd '$LUOPENG_ROOT' && tar -cf - \
    models/mpc001_cmlr \
    runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/tokenizer \
    runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data \
    runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv \
    runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data" \
    | ssh "$XHOST" "cd '$REMOTE_ROOT' && tar -xf -"
fi

echo "== ensure uv =="
ssh "$XHOST" "if command -v uv >/dev/null 2>&1; then \
    echo uv_system_ok; \
  elif [ -x \"\$HOME/agentic_rl/vllm_qwen_env/bin/uv\" ]; then \
    echo uv_env_ok; \
  elif [ -x \"\$HOME/agentic_rl/vllm_qwen_env/bin/python\" ]; then \
    \"\$HOME/agentic_rl/vllm_qwen_env/bin/python\" -m pip install uv; \
  else \
    echo 'uv missing and vLLM env python missing' >&2; exit 1; \
  fi"

echo "== xmyf22 ready snapshot =="
ssh "$XHOST" "cd '$REMOTE_ROOT' && \
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader && \
  test -f models/mpc001_cmlr/CMLR_V_WER8.0/model.pth && \
  test -d runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data && \
  test -f runs/experiments/pinyin-vsr-full-training-readiness-2026/C68C_ctc_first_8k_to_full_scaling_run/official_scale_splits_seed20260626/data/train30341.csv && \
  echo synced"
