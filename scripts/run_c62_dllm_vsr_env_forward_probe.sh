#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C62_dllm_vsr_env_forward_probe}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
C62_CLEAN_VENV="${C62_CLEAN_VENV:-0}"
CONFIG_PATH="${CONFIG_PATH:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C61_dllm_vsr_pinyin_trainfit_design_probe/configs/same16_usr2_pinyin_v2.yaml}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
DLLM_STAGE2="${DLLM_STAGE2:-models/dllm-vsr/usr2/dream_stage2}"
UV_BIN="${UV_BIN:-}"

if [[ -z "$UV_BIN" ]]; then
  if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    UV_BIN="$HOME/.local/bin/uv"
  else
    echo "uv not found" >&2
    exit 2
  fi
fi

mkdir -p "$OUT_DIR"

{
  echo "run_id: C62_dllm_vsr_env_forward_probe"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "c62_clean_venv: $C62_CLEAN_VENV"
  echo "config_path: $CONFIG_PATH"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "dllm_stage2: $DLLM_STAGE2"
  echo "uv_bin: $UV_BIN"
} > "$OUT_DIR/run_env.txt"

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader > "$OUT_DIR/gpu_before.csv" || true

if [[ "$C62_CLEAN_VENV" == "1" && -d "$VENV_DIR" ]]; then
  rm -rf "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$UV_BIN" venv --python 3.11 "$VENV_DIR" 2>&1 | tee "$OUT_DIR/uv_venv.log"
else
  echo "reuse existing venv: $VENV_DIR" | tee "$OUT_DIR/uv_venv.log"
fi

PY="$VENV_DIR/bin/python"

set +e
"$PY" - <<'PY' > "$OUT_DIR/module_check_before.json"
import importlib.util, json
mods = ["torch", "torchvision", "transformers", "omegaconf", "accelerate", "wandb", "safetensors", "peft", "av"]
print(json.dumps({m: importlib.util.find_spec(m) is not None for m in mods}, indent=2))
PY
set -e

"$UV_BIN" pip install --python "$PY" \
  torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --torch-backend=cu121 \
  2>&1 | tee "$OUT_DIR/uv_pip_torch.log"

"$UV_BIN" pip install --python "$PY" \
  numpy==1.26.4 scipy==1.13.1 \
  transformers==4.46.0 tokenizers==0.20.3 huggingface-hub==0.36.0 \
  accelerate==1.10.1 peft==0.17.1 safetensors==0.7.0 sentencepiece==0.2.1 \
  opencv-python==4.11.0.86 soundfile==0.13.1 python-speech-features==0.6 einops==0.8.1 \
  omegaconf==2.3.0 hydra-core==1.3.2 wandb==0.17.9 editdistance==0.8.1 torchmetrics==1.6.2 tqdm==4.67.1 \
  2>&1 | tee "$OUT_DIR/uv_pip_python_deps.log"

"$UV_BIN" pip install --python "$PY" --only-binary=:all: \
  av==13.1.0 \
  2>&1 | tee "$OUT_DIR/uv_pip_av.log"

cat > "$OUT_DIR/c62_forward_probe.py" <<'PY'
from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

root = Path(os.environ["ROOT_DIR"]).resolve()
out_dir = Path(os.environ["OUT_DIR"]).resolve()
config_path = (root / os.environ["CONFIG_PATH"]).resolve()
dllm_repo_dir = (root / os.environ["DLLM_REPO_DIR"]).resolve()
usr2_repo = (root / os.environ["USR2_REPO"]).resolve()
dllm_stage2 = (root / os.environ["DLLM_STAGE2"]).resolve()

sys.path.insert(0, str(dllm_repo_dir))
os.environ["USR2_REPO"] = str(usr2_repo)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "offline")

module_status = {}
for m in ["torch", "torchvision", "transformers", "omegaconf", "accelerate", "wandb", "safetensors", "peft", "av"]:
    module_status[m] = importlib.util.find_spec(m) is not None

summary = {
    "run_id": "C62_dllm_vsr_env_forward_probe",
    "status": "started",
    "module_status": module_status,
    "config_path": str(config_path),
    "dllm_repo_dir": str(dllm_repo_dir),
    "usr2_repo": str(usr2_repo),
    "dllm_stage2": str(dllm_stage2),
    "full_training_permission": False,
}

try:
    from torch.utils.data import DataLoader
    from training.data import VSRDataset
    from models.model import build_model_and_tokenizer

    cfg = OmegaConf.load(str(config_path))
    # RTX 8000/Turing: use fp16, not bf16. Also keep same64 max frame coverage.
    cfg.model.torch_dtype = "float16"
    cfg.training.mixed_precision = "fp16"
    cfg.dataset.vsr.max_video_frames = 400
    cfg.dataset.raw_video.train_crop = "center"
    cfg.dataset.raw_video.enable_time_mask = False
    cfg.dataset.dataloader.num_workers = 0
    cfg.dataset.dataloader.persistent_workers = False

    manifest_root = Path(str(cfg.dataset.vsr.manifest_root))
    dataset = VSRDataset(
        manifest_path=str(manifest_root / "train.tsv"),
        label_paths=[str(manifest_root / "train.wrd")],
        dllm_tokenizer_path=str(cfg.model.dllm.tokenizer_path),
        subset="test",
        max_video_frames=int(cfg.dataset.vsr.max_video_frames),
        modalities=list(cfg.dataset.vsr.modalities),
        video_root=cfg.dataset.vsr.get("video_root", None),
        crop_size=int(cfg.dataset.raw_video.crop_size),
        normalize_mean=float(cfg.dataset.raw_video.normalize_mean),
        normalize_std=float(cfg.dataset.raw_video.normalize_std),
        train_crop="center",
        enable_time_mask=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=dataset.collate_fn, num_workers=0)
    batch = next(iter(loader))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA unavailable; forward probe requires GPU")
    torch.cuda.reset_peak_memory_stats(device)

    model, tokenizer, mask_id, _ = build_model_and_tokenizer(cfg)
    trainable_path = dllm_stage2 / "trainable_model.safetensors"
    if not trainable_path.exists():
        raise FileNotFoundError(f"missing DLLM stage2 adapter: {trainable_path}")
    sd = load_file(str(trainable_path))
    missing, unexpected = model.load_state_dict(sd, strict=False)

    model.to(device)
    # Reduce adapter/input path to fp16 to match Dream fp16. Keep frozen USR2 as loaded.
    model.video_downsampler.to(device=device, dtype=torch.float16)
    model.fc_v.to(device=device, dtype=torch.float16)
    model.eval()

    video_feats = batch["video_features"].to(device=device, dtype=model.video_input_dtype())
    video_pad = batch["video_padding_mask"].to(device=device)
    labels_list = [x.to(device) for x in batch["labels"]]
    instructions = [x.to(device) for x in batch["input_ids"]]
    post_user = batch["post_user_ids"].to(device)

    with torch.no_grad():
        v_enc, len_v, _ = model.encode_video(video_feats=video_feats, video_pad=video_pad, apply_fc=True)
        dllm_inputs, attention_mask, prompt_mask, dllm_labels = model.prepare_dllm_inputs_labels(
            tokenizer=tokenizer,
            instructions=instructions,
            v_feats=v_enc,
            len_v=len_v,
            labels=labels_list,
            post_user_prefix=post_user,
        )
        noisy_inputs, labels_m, p_mask, answer_lengths, masked_indices = model.corrupt_answer_region(
            dllm_inputs=dllm_inputs,
            prompt_mask=prompt_mask,
            labels=dllm_labels,
            mask_id=mask_id,
            force_mask_prob=0.5,
            eos_token_id=tokenizer.eos_token_id,
        )
        logits, loss = model(
            inputs_embeds=noisy_inputs,
            labels=labels_m,
            masked_indices=masked_indices,
            p_mask=p_mask,
            attention_mask=attention_mask,
            prompt_mask=prompt_mask,
        )

    torch.cuda.synchronize(device)
    summary.update({
        "status": "passed_forward_probe",
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "dataset_len": len(dataset),
        "utt_id": batch["utt_id"][0],
        "video_shape": list(video_feats.shape),
        "v_enc_shape": list(v_enc.shape),
        "len_v": len_v,
        "dllm_input_shape": list(dllm_inputs.shape),
        "attention_tokens": int(attention_mask.sum().item()),
        "label_tokens": int((dllm_labels != -100).sum().item()),
        "masked_tokens": int(masked_indices.sum().item()),
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu().item()),
        "loss_is_finite": bool(torch.isfinite(loss).item()),
        "missing_keys_count": len(missing),
        "unexpected_keys_count": len(unexpected),
        "missing_keys_sample": list(missing)[:30],
        "unexpected_keys_sample": list(unexpected)[:30],
        "max_memory_allocated_mib": int(torch.cuda.max_memory_allocated(device) / 1024 / 1024),
        "max_memory_reserved_mib": int(torch.cuda.max_memory_reserved(device) / 1024 / 1024),
        "next_gate": "C63 same16 tiny trainfit only if this forward result stays reproducible.",
    })
except Exception as exc:
    summary.update({
        "status": "failed_forward_probe",
        "error": repr(exc),
        "traceback": traceback.format_exc(),
        "next_gate": "Fix env/model forward failure before any trainfit.",
    })

(out_dir / "forward_probe.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if summary["status"] != "passed_forward_probe":
    raise SystemExit(1)
PY

export ROOT_DIR OUT_DIR CONFIG_PATH DLLM_REPO_DIR USR2_REPO DLLM_STAGE2
PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
  USR2_REPO="$ROOT_DIR/$USR2_REPO" \
  "$PY" "$OUT_DIR/c62_forward_probe.py" 2>&1 | tee "$OUT_DIR/forward_stdout.log"

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader > "$OUT_DIR/gpu_after.csv" || true
date -Is > "$OUT_DIR/finished_at.txt"
