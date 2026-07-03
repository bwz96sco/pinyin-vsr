#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
CAMPAIGN="${CAMPAIGN:-pinyin-vsr-xmyf22-checkpoint-scout-2026}"
SCRIPT="code/pinyin-vsr/scripts/run_xmyf22_checkpoint_scout_route.sh"

cd "$ROOT"

check_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" >&2
    return 1
  fi
}

launch_route() {
  local gpu="$1"
  local session="$2"
  local route_id="$3"
  local run_id="$4"
  local checkpoint="$5"
  local cnvsrc_root="$6"
  local model_impl="$7"
  local config_path="$8"
  local source="$9"
  local training_data="${10}"

  check_path "$checkpoint"
  check_path "$cnvsrc_root"
  if [[ -n "$config_path" ]]; then
    check_path "$config_path"
  fi
  if tmux has-session -t "$session" 2>/dev/null; then
    printf "SKIP existing tmux session %s\n" "$session"
    return 0
  fi

  local out="runs/experiments/${CAMPAIGN}/${run_id}"
  local cmd
  printf -v cmd \
    'cd %q && CUDA_VISIBLE_DEVICES=%q ROUTE_ID=%q RUN_ID=%q CHECKPOINT=%q CNVSRC_ROOT=%q MODEL_IMPL=%q CONFIG_PATH=%q CHECKPOINT_SOURCE=%q CHECKPOINT_TRAINING_DATA=%q CAMPAIGN=%q bash %q %q' \
    "$ROOT" "$gpu" "$route_id" "$run_id" "$checkpoint" "$cnvsrc_root" "$model_impl" "$config_path" "$source" "$training_data" "$CAMPAIGN" "$SCRIPT" "$out"
  tmux new-session -d -s "$session" "$cmd"
  printf "LAUNCHED %s gpu=%s run_id=%s out=%s\n" "$session" "$gpu" "$run_id" "$out"
}

launch_route 0 pinyin_scout_cnvsrc2025 \
  CNVSRC2025-road \
  CNVSRC2025_model_avg_cncvs_2_3_cnvsrc_same64 \
  models/cnvsrc2025/model_avg_cncvs_2_3_cnvsrc.pth \
  code/worktrees/cnvsrc2024-baseline \
  cnvsrc_transformer \
  code/worktrees/cnvsrc2024-baseline/conf/train_cncvs_4s_30s.yaml \
  "ReflectionL/CNVSRC2025Baseline" \
  "CN-CVS + CN-CVS2/3 + CNVSRC VSR finetune"

launch_route 1 pinyin_scout_avsp \
  AVSP-road \
  AVSP_vsr_trlrs2lrs3vox2avsp_same64 \
  models/autoavsr/vsr_trlrs2lrs3vox2avsp_base.pth \
  code/worktrees/auto_avsr-pinyin \
  autoavsr_conformer \
  "" \
  "mpc001/auto_avsr model zoo" \
  "LRS2 + LRS3 + VoxCeleb2 + AVSpeech multi-source pretraining"

launch_route 2 pinyin_scout_cnvsrc2024_single \
  CNVSRC2024-finetuned-road \
  CNVSRC2024_model_avg_cncvs_cnvsrc_single_same64 \
  models/cnvsrc2024/model_avg_cncvs_cnvsrc-single.pth \
  code/worktrees/cnvsrc2024-baseline \
  cnvsrc_transformer \
  code/worktrees/cnvsrc2024-baseline/conf/train_cncvs_4s_30s.yaml \
  "chenchen2121/CNVSRC2024Baseline" \
  "CN-CVS + CNVSRC-Single.Dev finetune"

launch_route 3 pinyin_scout_cnvsrc2024_multi \
  CNVSRC2024-finetuned-road \
  CNVSRC2024_model_avg_cncvs_cnvsrc_multi_same64 \
  models/cnvsrc2024/model_avg_cncvs_cnvsrc-multi.pth \
  code/worktrees/cnvsrc2024-baseline \
  cnvsrc_transformer \
  code/worktrees/cnvsrc2024-baseline/conf/train_cncvs_4s_30s.yaml \
  "chenchen2121/CNVSRC2024Baseline" \
  "CN-CVS + CNVSRC-Multi.Dev finetune"

launch_route 4 pinyin_scout_cnvsrc2024_current \
  CNVSRC2024-current-control \
  CNVSRC2024_model_avg_cncvs_4s_30s_same64 \
  models/cnvsrc2024/model_avg_cncvs_4s_30s.pth \
  code/worktrees/cnvsrc2024-baseline \
  cnvsrc_transformer \
  code/worktrees/cnvsrc2024-baseline/conf/train_cncvs_4s_30s.yaml \
  "chenchen2121/CNVSRC2024Baseline" \
  "CN-CVS full pretrain"
