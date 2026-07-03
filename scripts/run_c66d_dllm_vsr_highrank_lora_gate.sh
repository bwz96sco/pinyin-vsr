#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66D_dllm_vsr_highrank_lora_gate}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
C61_DIR="${C61_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C61_dllm_vsr_pinyin_trainfit_design_probe}"
C66B_DIR="${C66B_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66B_dllm_vsr_decode_policy_sweep_gate}"
C66C_DIR="${C66C_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66C_dllm_vsr_allmask_objective_gate}"
C66D_SOURCE_CKPT="${C66D_SOURCE_CKPT:-models/dllm-vsr/usr2/dream_stage2}"
C66D_LORA_R="${C66D_LORA_R:-64}"
C66D_LORA_ALPHA="${C66D_LORA_ALPHA:-128}"
C66D_LR="${C66D_LR:-3.0e-5}"
C66D_STEPS="${C66D_STEPS:-700}"
C66D_FORCE_MASK_PROB="${C66D_FORCE_MASK_PROB:-0.95}"
C66D_SAVE_EVERY="${C66D_SAVE_EVERY:-100}"
C66D_CLEAN_RUNS="${C66D_CLEAN_RUNS:-0}"

mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/logs"
if [[ "$C66D_CLEAN_RUNS" == "1" ]]; then
  rm -rf "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/logs" \
    "$OUT_DIR/patched_train_highrank.py" "$OUT_DIR/gate_summary.json" \
    "$OUT_DIR/same16_highrank_summary.json" "$OUT_DIR/run_env.txt" "$OUT_DIR/tmux.log"
  mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/logs"
fi

PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing DLLM-VSR venv python: $PY" >&2
  exit 2
fi

{
  echo "run_id: C66D_dllm_vsr_highrank_lora_gate"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "c61_dir: $C61_DIR"
  echo "c66b_dir: $C66B_DIR"
  echo "c66c_dir: $C66C_DIR"
  echo "source_ckpt: $C66D_SOURCE_CKPT"
  echo "lora_r: $C66D_LORA_R"
  echo "lora_alpha: $C66D_LORA_ALPHA"
  echo "lr: $C66D_LR"
  echo "steps: $C66D_STEPS"
  echo "force_mask_prob: $C66D_FORCE_MASK_PROB"
  echo "save_every: $C66D_SAVE_EVERY"
  echo "clean_runs: $C66D_CLEAN_RUNS"
} > "$OUT_DIR/run_env.txt"

export ROOT_DIR OUT_DIR C61_DIR C66B_DIR C66C_DIR C66D_SOURCE_CKPT
export C66D_LORA_R C66D_LORA_ALPHA C66D_LR C66D_STEPS C66D_FORCE_MASK_PROB C66D_SAVE_EVERY

"$PY" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["ROOT_DIR"]).resolve()
out = (root / os.environ["OUT_DIR"]).resolve()
c61 = (root / os.environ["C61_DIR"]).resolve()
c66b = (root / os.environ["C66B_DIR"]).resolve()
c66c = (root / os.environ["C66C_DIR"]).resolve()
source_ckpt = (root / os.environ["C66D_SOURCE_CKPT"]).resolve()

for path in [
    c61 / "configs" / "same16_usr2_pinyin_v2.yaml",
    c61 / "manifests" / "same16" / "train.tsv",
    c61 / "manifests" / "same16" / "train.wrd",
    c61 / "manifests" / "same16" / "test.tsv",
    c61 / "manifests" / "same16" / "test.wrd",
    c66b / "gate_summary.json",
    c66c / "gate_summary.json",
    source_ckpt / "trainable_model.safetensors",
]:
    if not path.exists():
        raise SystemExit(f"required input missing: {path}")

c66b_gate = json.loads((c66b / "gate_summary.json").read_text())
c66c_gate = json.loads((c66c / "gate_summary.json").read_text())
if c66b_gate.get("status") != "failed_same16_decode_gate":
    raise SystemExit(f"C66B unexpected status: {c66b_gate.get('status')}")
if c66c_gate.get("status") != "failed_same16_allmask_gate":
    raise SystemExit(f"C66C unexpected status: {c66c_gate.get('status')}")

cfg = OmegaConf.load(c61 / "configs" / "same16_usr2_pinyin_v2.yaml")
cfg.experiment.name = "c66d_same16_highrank_lora"
cfg.experiment.output_dir = str(out / "train_runs" / "same16_highrank")
cfg.experiment.save_every = int(os.environ["C66D_SAVE_EVERY"])
cfg.experiment.eval_every = int(os.environ["C66D_SAVE_EVERY"])
cfg.experiment.generate_every = int(os.environ["C66D_SAVE_EVERY"])
cfg.experiment.log_every = 5
cfg.experiment.log_grad_norm_every = 10
cfg.experiment.resume_from_checkpoint = False
cfg.experiment.finetune_from = str(source_ckpt)
cfg.wandb.mode = "offline"
cfg.model.lora.r = int(os.environ["C66D_LORA_R"])
cfg.model.lora.alpha = int(os.environ["C66D_LORA_ALPHA"])
cfg.model.torch_dtype = "float32"
cfg.model.gradient_checkpointing = True
cfg.model.force_first_eos_mask = False
cfg.model.train_batch_pad_loss = True
cfg.dataset.vsr.manifest_root = str(c61 / "manifests" / "same16")
cfg.dataset.vsr.max_video_frames = 400
cfg.dataset.raw_video.train_crop = "center"
cfg.dataset.raw_video.enable_time_mask = False
cfg.dataset.dataloader.num_workers = 0
cfg.dataset.dataloader.persistent_workers = False
cfg.optimizer.params.learning_rate = float(os.environ["C66D_LR"])
cfg.lr_scheduler.scheduler = "constant_with_warmup"
cfg.lr_scheduler.params.learning_rate = "${optimizer.params.learning_rate}"
cfg.lr_scheduler.params.warmup_steps = 10
cfg.lr_scheduler.params.min_lr_scale = 1.0
cfg.training.mixed_precision = "no"
cfg.training.max_train_steps = int(os.environ["C66D_STEPS"])
cfg.training.cond_dropout_prob = 0.0
cfg.training.min_masking_rate = float(os.environ["C66D_FORCE_MASK_PROB"])
cfg.training.force_mask_prob = float(os.environ["C66D_FORCE_MASK_PROB"])
cfg.training.seed = 20260626
cfg.training.max_batch_size = 1
cfg.training.max_tokens = 1200
cfg.eval.alg = "dynamic"
cfg.eval.block_size = 8
cfg.eval.steps = 64
cfg.eval.factor = 1.0
cfg.eval.threshold = 0.9
cfg.eval.tail_token = "pad"
cfg.eval.eos_tail_mode = "fill"
cfg.eval.answer_len = 160

path = out / "configs" / "same16_highrank.yaml"
OmegaConf.save(cfg, path)
print(f"wrote {path}")
PY

"$PY" - <<'PY' "$ROOT_DIR/$DLLM_REPO_DIR/training/train.py" "$ROOT_DIR/$OUT_DIR/patched_train_highrank.py"
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
text = src.read_text()

needle = "                eps=1e-3,\n                eos_token_id=tokenizer.eos_token_id,"
replacement = "                eps=1e-3,\n                force_mask_prob=config.training.get(\"force_mask_prob\", None),\n                eos_token_id=tokenizer.eos_token_id,"
count = text.count(needle)
if count != 1:
    raise SystemExit(f"corrupt_answer_region call pattern count={count}; refuse unverified highrank run")
text = text.replace(needle, replacement, 1)

old = """        if trainable_path.exists():
            sd = safe_load_file(str(trainable_path))
            missing, unexpected = model.load_state_dict(sd, strict=False)
            logger.info(f\"Loaded trainable checkpoint: {trainable_path}\")
            logger.info(f\"Missing keys (ok): {len(missing)} | Unexpected keys: {len(unexpected)}\")"""
new = """        if trainable_path.exists():
            sd_raw = safe_load_file(str(trainable_path))
            model_sd = model.state_dict()
            sd = {}
            skipped_shape = []
            skipped_missing = []
            for key, value in sd_raw.items():
                if key not in model_sd:
                    skipped_missing.append(key)
                    continue
                if tuple(model_sd[key].shape) != tuple(value.shape):
                    skipped_shape.append({\"key\": key, \"source\": tuple(value.shape), \"target\": tuple(model_sd[key].shape)})
                    continue
                sd[key] = value
            missing, unexpected = model.load_state_dict(sd, strict=False)
            logger.info(f\"Loaded filtered trainable checkpoint: {trainable_path}\")
            logger.info(f\"Loaded tensors: {len(sd)} | skipped_shape: {len(skipped_shape)} | skipped_missing: {len(skipped_missing)}\")
            if skipped_shape:
                logger.info(f\"First skipped shape rows: {skipped_shape[:5]}\")
            logger.info(f\"Missing keys (ok): {len(missing)} | Unexpected keys: {len(unexpected)}\")"""
if text.count(old) != 1:
    raise SystemExit("trainable checkpoint load block pattern count != 1")
text = text.replace(old, new, 1)

dst.write_text(text)
print(f"wrote {dst}")
PY

run_train() {
  local cfg="$OUT_DIR/configs/same16_highrank.yaml"
  echo "TRAIN same16_highrank $(date -Is)" | tee "$OUT_DIR/logs/same16_highrank_train.status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$OUT_DIR/patched_train_highrank.py" config="$ROOT_DIR/$cfg" \
    2>&1 | tee "$OUT_DIR/logs/same16_highrank_train.log"
}

latest_ckpt() {
  "$PY" - <<'PY' "$1"
import sys
from pathlib import Path
out = Path(sys.argv[1])
ckpts = [p for p in out.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")]
if not ckpts:
    raise SystemExit(f"no checkpoint in {out}")
ckpts.sort(key=lambda p: int(p.name.split("-")[1]))
print(ckpts[-1])
PY
}

run_eval() {
  local ckpt="$1"
  local cfg="$OUT_DIR/configs/same16_highrank.yaml"
  echo "EVAL same16_highrank $ckpt $(date -Is)" | tee "$OUT_DIR/logs/same16_highrank_eval.status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$DLLM_REPO_DIR/eval/dream_eval.py" config="$ROOT_DIR/$cfg" \
      experiment.eval_checkpoint="$ckpt" \
      eval.alg=dynamic eval.block_size=8 eval.steps=64 eval.factor=1.0 \
      eval.threshold=0.9 eval.dual_cache=false eval.tail_token=pad eval.eos_tail_mode=fill \
      eval.max_samples=-1 \
    2>&1 | tee "$OUT_DIR/logs/same16_highrank_eval.log"
}

summarize_gate() {
  "$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR" "$1"
from __future__ import annotations

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
checkpoint = sys.argv[2]
root = out / "train_runs" / "same16_highrank"
result_paths = sorted(root.glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
if not result_paths:
    raise SystemExit("same16_highrank eval result missing")
rp = result_paths[-1]
r = json.loads(rp.read_text())
samples_path = rp.parent / "samples.jsonl"
samples = [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()] if samples_path.exists() else []

ratios = []
short = 0
exact = 0
examples = []
for row in samples:
    gt = str(row.get("gt", "")).split()
    pred = str(row.get("pred", "")).split()
    ratio = len(pred) / max(1, len(gt))
    ratios.append(ratio)
    short += ratio < 0.5
    exact += pred == gt
    if len(examples) < 5 and pred != gt:
        examples.append({"idx": row.get("idx"), "gt": row.get("gt"), "pred": row.get("pred"), "len_ratio": ratio})

per = float(r["wer"]) / 100.0
health = {
    "mean_hyp_ref_len_ratio": sum(ratios) / max(1, len(ratios)),
    "short_output_rate": short / max(1, len(samples)),
    "sequence_exact": exact / max(1, len(samples)),
    "error_examples": examples,
}
passed = per <= 0.05 and health["short_output_rate"] <= 0.05 and 0.90 <= health["mean_hyp_ref_len_ratio"] <= 1.10
payload = {
    "stage": "same16_highrank",
    "result_path": str(rp),
    "checkpoint": checkpoint,
    "per": per,
    "wer_percent_from_eval": r.get("wer"),
    "n_err": r.get("n_err"),
    "n_total": r.get("n_total"),
    "avg_nfe": r.get("avg_nfe"),
    "n_samples": r.get("n_samples"),
    "alg": r.get("alg"),
    "block_size": r.get("block_size"),
    "steps": r.get("steps"),
    "factor": r.get("factor"),
    "tail_token_id": r.get("tail_token_id"),
    "health": health,
    "passed": passed,
}
(out / "same16_highrank_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
summary = {
    "run_id": "C66D_dllm_vsr_highrank_lora_gate",
    "status": "passed_same16_highrank_gate" if passed else "failed_same16_highrank_gate",
    "gate": {
        "per_max": 0.05,
        "short_output_max": 0.05,
        "len_ratio_min": 0.90,
        "len_ratio_max": 1.10,
    },
    "same16_highrank": payload,
    "full_training_permission": False,
    "next_gate": "If this passes, run same64 with same high-rank config and locked dynamic block8 tailpad decode. If it fails, switch model route or redesign adaptation beyond LoRA rank.",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if not passed:
    raise SystemExit(1)
PY
}

run_train
CKPT="$(latest_ckpt "$ROOT_DIR/$OUT_DIR/train_runs/same16_highrank")"
run_eval "$CKPT"
summarize_gate "$CKPT"
