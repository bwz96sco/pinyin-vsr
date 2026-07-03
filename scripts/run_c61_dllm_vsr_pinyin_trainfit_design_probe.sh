#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C61_dllm_vsr_pinyin_trainfit_design_probe}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
SPLIT_DIR="${SPLIT_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128/data}"
CHINESE_LIPS_ROOT="${CHINESE_LIPS_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data/chinese_lips_pinyin}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
DLLM_HF_DIR="${DLLM_HF_DIR:-models/dllm-vsr}"
USR2_CKPT="${USR2_CKPT:-models/usr2/usr2_huge_ssl.pth}"
UV_BIN="${UV_BIN:-}"

if [[ -z "$UV_BIN" ]]; then
  if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    UV_BIN="$HOME/.local/bin/uv"
  else
    UV_BIN=""
  fi
fi

mkdir -p "$OUT_DIR"

{
  echo "run_id: C61_dllm_vsr_pinyin_trainfit_design_probe"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "split_dir: $SPLIT_DIR"
  echo "chinese_lips_root: $CHINESE_LIPS_ROOT"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "dllm_hf_dir: $DLLM_HF_DIR"
  echo "usr2_ckpt: $USR2_CKPT"
  echo "uv_bin: ${UV_BIN:-missing}"
} > "$OUT_DIR/run_env.txt"

PY_SCRIPT="$OUT_DIR/c61_design_probe.py"
cat > "$PY_SCRIPT" <<'PY'
from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean

root_dir = Path(os.environ["ROOT_DIR"]).resolve()
out_dir = Path(os.environ["OUT_DIR"]).resolve()
split_dir = (root_dir / os.environ["SPLIT_DIR"]).resolve()
chinese_lips_root = (root_dir / os.environ["CHINESE_LIPS_ROOT"]).resolve()
dllm_repo_dir = (root_dir / os.environ["DLLM_REPO_DIR"]).resolve()
dllm_hf_dir = (root_dir / os.environ["DLLM_HF_DIR"]).resolve()
usr2_ckpt = (root_dir / os.environ["USR2_CKPT"]).resolve()

train_csv = split_dir / "train512.csv"
refs_csv = split_dir / "pinyin_refs_subset.csv"


def read_refs(path: Path) -> dict[str, str]:
    refs: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            refs[row["sample_id"]] = row["reference_pinyin"].strip()
    return refs


def read_train_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 4:
                continue
            dataset, rel_path, frames, token_ids = row[:4]
            sample_id = Path(rel_path).stem
            rows.append({
                "dataset": dataset,
                "rel_path": rel_path,
                "frames": int(frames),
                "token_ids": token_ids,
                "sample_id": sample_id,
            })
    return rows


def write_manifest(name: str, rows: list[dict], refs: dict[str, str]) -> dict:
    manifest_dir = out_dir / "manifests" / name
    manifest_dir.mkdir(parents=True, exist_ok=True)
    missing_refs = []
    missing_videos = []
    frame_counts = []
    label_lengths = []

    def write_split(prefix: str):
        with (manifest_dir / f"{prefix}.tsv").open("w", encoding="utf-8") as tsv, (
            manifest_dir / f"{prefix}.wrd"
        ).open("w", encoding="utf-8") as wrd:
            tsv.write(str(chinese_lips_root) + "\n")
            for r in rows:
                sample_id = r["sample_id"]
                label = refs.get(sample_id, "")
                if not label:
                    missing_refs.append(sample_id)
                video_path = chinese_lips_root / r["rel_path"]
                if not video_path.exists():
                    missing_videos.append(str(video_path))
                frame_count = int(r["frames"])
                duration = frame_count / 25.0
                tsv.write(f"{sample_id}\t{r['rel_path']}\t\t{frame_count}\t0\t{duration:.3f}\n")
                wrd.write(label + "\n")
                frame_counts.append(frame_count)
                label_lengths.append(len(label.split()))

    write_split("train")
    write_split("test")

    config_path = out_dir / "configs" / f"{name}_usr2_pinyin_v2.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        f"""wandb:
  resume: auto
  mode: offline
experiment:
  project: dllm-vsr-pinyin
  name: {name}_usr2_pinyin_v2
  output_dir: {out_dir / 'train_runs' / name}
  save_every: 50
  eval_every: 50
  generate_every: 50
  log_every: 10
  log_grad_norm_every: 25
  resume_from_checkpoint: false
  finetune_from: {dllm_hf_dir / 'usr2' / 'dream_stage2'}
model:
  use_oracle_length: true
  force_first_eos_mask: false
  train_batch_pad_loss: true
  visual_encoder:
    type: usr2
    backbone: huge
    ckpt_path: {usr2_ckpt}
    enc_dim: 1280
  adapter:
    kernel: 2
    stride: 2
    num_fc_layers: 2
    hidden_dim: 3584
  dllm:
    type: dream
    pretrained_model_path: Dream-org/Dream-v0-Instruct-7B
    tokenizer_path: Dream-org/Dream-v0-Instruct-7B
    hidden_size: 3584
  lora:
    enable: true
    r: 16
    alpha: 32
    dropout: 0.05
    target_modules: all-linear
  torch_dtype: bfloat16
  gradient_checkpointing: true
dataset:
  task_type: vsr
  backend: raw
  vsr:
    manifest_root: {manifest_dir}
    max_video_frames: 360
    modalities:
    - video
  raw_video:
    crop_size: 88
    normalize_mean: 0.421
    normalize_std: 0.165
    time_mask_window: 10
    time_mask_stride: 25
    train_crop: center
    enable_time_mask: false
  dataloader:
    num_workers: 0
    pin_memory: true
    persistent_workers: false
optimizer:
  name: adamw
  params:
    learning_rate: 5.0e-5
    scale_lr: false
    beta1: 0.9
    beta2: 0.999
    weight_decay: 0.01
    epsilon: 1.0e-08
lr_scheduler:
  scheduler: cosine
  params:
    learning_rate: ${{optimizer.params.learning_rate}}
    warmup_steps: 10
    min_lr_scale: 0.1
training:
  gradient_accumulation_steps: 1
  noise_type: mask
  max_tokens: 1200
  max_batch_size: 1
  mixed_precision: bf16
  enable_tf32: true
  seed: 20260626
  max_train_steps: 100
  overfit_one_batch: false
  cond_dropout_prob: 0.1
  min_masking_rate: 0.0
  label_smoothing: 0.0
  max_grad_norm: 1
  guidance_scale: 1.5
  generation_timesteps: 12
eval:
  block_size: 1
  threshold: 0.9
  answer_len: 160
""",
        encoding="utf-8",
    )

    return {
        "name": name,
        "rows": len(rows),
        "manifest_dir": str(manifest_dir),
        "config_path": str(config_path),
        "missing_refs_count": len(set(missing_refs)),
        "missing_videos_count": len(set(missing_videos)),
        "missing_videos_sample": sorted(set(missing_videos))[:5],
        "max_frames": max(frame_counts) if frame_counts else None,
        "mean_frames": mean(frame_counts) if frame_counts else None,
        "max_label_syllables": max(label_lengths) if label_lengths else None,
        "mean_label_syllables": mean(label_lengths) if label_lengths else None,
    }


refs = read_refs(refs_csv)
all_rows = read_train_rows(train_csv)
same16 = all_rows[:16]
same64 = all_rows[:64]

manifests = [
    write_manifest("same16", same16, refs),
    write_manifest("same64", same64, refs),
]

module_status = {}
for name in ["torch", "torchvision", "transformers", "omegaconf", "accelerate", "wandb", "safetensors"]:
    module_status[name] = importlib.util.find_spec(name) is not None

tokenizer_probe = {"ok": False, "error": "", "label_token_counts": {}}
try:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Dream-org/Dream-v0-Instruct-7B", trust_remote_code=True)
    for manifest in manifests:
        wrd = Path(manifest["manifest_dir"]) / "train.wrd"
        counts = []
        for line in wrd.read_text(encoding="utf-8").splitlines():
            counts.append(len(tok(line, add_special_tokens=False).input_ids))
        tokenizer_probe["label_token_counts"][manifest["name"]] = {
            "min": min(counts) if counts else None,
            "max": max(counts) if counts else None,
            "mean": mean(counts) if counts else None,
        }
    tokenizer_probe["ok"] = True
except Exception as exc:
    tokenizer_probe["error"] = repr(exc)

summary = {
    "run_id": "C61_dllm_vsr_pinyin_trainfit_design_probe",
    "status": "passed_design_probe" if (
        all(m["missing_refs_count"] == 0 and m["missing_videos_count"] == 0 for m in manifests)
        and tokenizer_probe["ok"]
        and usr2_ckpt.exists()
        and (dllm_hf_dir / "usr2" / "dream_stage2").exists()
    ) else "completed_with_gaps",
    "split_dir": str(split_dir),
    "chinese_lips_root": str(chinese_lips_root),
    "dllm_repo_dir": str(dllm_repo_dir),
    "dllm_hf_dir": str(dllm_hf_dir),
    "usr2_ckpt": str(usr2_ckpt),
    "usr2_ckpt_exists": usr2_ckpt.exists(),
    "manifests": manifests,
    "module_status": module_status,
    "tokenizer_probe": tokenizer_probe,
    "full_training_permission": False,
    "next_gate": "C62 tiny actual trainfit only after isolated DLLM-VSR env is created with torchvision/omegaconf/wandb and a one-batch forward passes.",
}

(out_dir / "design_probe.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

export ROOT_DIR OUT_DIR SPLIT_DIR CHINESE_LIPS_ROOT DLLM_REPO_DIR DLLM_HF_DIR USR2_CKPT
if [[ -n "$UV_BIN" ]]; then
  "$UV_BIN" run --with transformers==4.46.0 --with tokenizers==0.20.3 --with huggingface-hub==0.36.0 python "$PY_SCRIPT" | tee "$OUT_DIR/design_probe_stdout.json"
else
  python3 "$PY_SCRIPT" | tee "$OUT_DIR/design_probe_stdout.json"
fi

date -Is > "$OUT_DIR/finished_at.txt"
