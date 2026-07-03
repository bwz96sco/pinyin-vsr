#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66C_dllm_vsr_allmask_objective_gate}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
C66A_DIR="${C66A_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66A_dllm_vsr_highmask_continue_gate}"
C66B_DIR="${C66B_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66B_dllm_vsr_decode_policy_sweep_gate}"
C66C_SOURCE_CKPT="${C66C_SOURCE_CKPT:-$C66A_DIR/train_runs/same16_highmask/checkpoint-500}"
C66C_LR="${C66C_LR:-2.0e-5}"
C66C_STEPS="${C66C_STEPS:-400}"
C66C_FORCE_MASK_PROB="${C66C_FORCE_MASK_PROB:-1.0}"
C66C_SAVE_EVERY="${C66C_SAVE_EVERY:-100}"
C66C_CLEAN_RUNS="${C66C_CLEAN_RUNS:-0}"

mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/logs"
if [[ "$C66C_CLEAN_RUNS" == "1" ]]; then
  rm -rf "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/logs" \
    "$OUT_DIR/patched_train_force_mask.py" "$OUT_DIR/gate_summary.json" \
    "$OUT_DIR/same16_allmask_summary.json" "$OUT_DIR/run_env.txt" "$OUT_DIR/tmux.log"
  mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/logs"
fi

PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing DLLM-VSR venv python: $PY" >&2
  exit 2
fi

{
  echo "run_id: C66C_dllm_vsr_allmask_objective_gate"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "c66a_dir: $C66A_DIR"
  echo "c66b_dir: $C66B_DIR"
  echo "source_ckpt: $C66C_SOURCE_CKPT"
  echo "c66c_lr: $C66C_LR"
  echo "c66c_steps: $C66C_STEPS"
  echo "c66c_force_mask_prob: $C66C_FORCE_MASK_PROB"
  echo "c66c_save_every: $C66C_SAVE_EVERY"
  echo "c66c_clean_runs: $C66C_CLEAN_RUNS"
} > "$OUT_DIR/run_env.txt"

export ROOT_DIR OUT_DIR C66A_DIR C66B_DIR C66C_SOURCE_CKPT C66C_LR C66C_STEPS C66C_FORCE_MASK_PROB C66C_SAVE_EVERY

"$PY" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["ROOT_DIR"]).resolve()
out = (root / os.environ["OUT_DIR"]).resolve()
c66a = (root / os.environ["C66A_DIR"]).resolve()
c66b = (root / os.environ["C66B_DIR"]).resolve()
ckpt = (root / os.environ["C66C_SOURCE_CKPT"]).resolve()

for path in [c66a / "gate_summary.json", c66b / "gate_summary.json", c66a / "configs" / "same16_highmask.yaml"]:
    if not path.exists():
        raise SystemExit(f"required input missing: {path}")
if not ckpt.exists():
    raise SystemExit(f"C66C source checkpoint missing: {ckpt}")

c66b_gate = json.loads((c66b / "gate_summary.json").read_text())
if c66b_gate.get("status") != "failed_same16_decode_gate":
    raise SystemExit(f"C66B unexpected status: {c66b_gate.get('status')}")

cfg = OmegaConf.load(c66a / "configs" / "same16_highmask.yaml")
cfg.experiment.name = "c66c_same16_allmask_objective"
cfg.experiment.output_dir = str(out / "train_runs" / "same16_allmask")
cfg.experiment.save_every = int(os.environ["C66C_SAVE_EVERY"])
cfg.experiment.eval_every = int(os.environ["C66C_SAVE_EVERY"])
cfg.experiment.generate_every = int(os.environ["C66C_SAVE_EVERY"])
cfg.experiment.log_every = 5
cfg.experiment.log_grad_norm_every = 10
cfg.experiment.resume_from_checkpoint = False
cfg.experiment.finetune_from = str(ckpt)
cfg.optimizer.params.learning_rate = float(os.environ["C66C_LR"])
cfg.lr_scheduler.scheduler = "constant_with_warmup"
cfg.lr_scheduler.params.learning_rate = "${optimizer.params.learning_rate}"
cfg.lr_scheduler.params.warmup_steps = 5
cfg.lr_scheduler.params.min_lr_scale = 1.0
cfg.training.mixed_precision = "no"
cfg.training.max_train_steps = int(os.environ["C66C_STEPS"])
cfg.training.cond_dropout_prob = 0.0
cfg.training.min_masking_rate = float(os.environ["C66C_FORCE_MASK_PROB"])
cfg.training.force_mask_prob = float(os.environ["C66C_FORCE_MASK_PROB"])
cfg.training.seed = 20260626
cfg.eval.alg = "dynamic"
cfg.eval.block_size = 8
cfg.eval.steps = 64
cfg.eval.factor = 1.0
cfg.eval.threshold = 0.9
cfg.eval.tail_token = "pad"
cfg.eval.eos_tail_mode = "fill"
cfg.eval.answer_len = 160

path = out / "configs" / "same16_allmask.yaml"
OmegaConf.save(cfg, path)
print(f"wrote {path}")
PY

"$PY" - <<'PY' "$ROOT_DIR/$DLLM_REPO_DIR/training/train.py" "$ROOT_DIR/$OUT_DIR/patched_train_force_mask.py"
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
text = src.read_text()
needle = "                eps=1e-3,\n                eos_token_id=tokenizer.eos_token_id,"
replacement = "                eps=1e-3,\n                force_mask_prob=config.training.get(\"force_mask_prob\", None),\n                eos_token_id=tokenizer.eos_token_id,"
count = text.count(needle)
if count != 1:
    raise SystemExit(f"train.py corruption-call pattern count={count}; refuse unverified all-mask run")
dst.write_text(text.replace(needle, replacement, 1))
print(f"wrote {dst}")
PY

run_train() {
  local cfg="$OUT_DIR/configs/same16_allmask.yaml"
  echo "TRAIN same16_allmask $(date -Is)" | tee "$OUT_DIR/logs/same16_allmask_train.status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$OUT_DIR/patched_train_force_mask.py" config="$ROOT_DIR/$cfg" \
    2>&1 | tee "$OUT_DIR/logs/same16_allmask_train.log"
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
  local cfg="$OUT_DIR/configs/same16_allmask.yaml"
  echo "EVAL same16_allmask $ckpt $(date -Is)" | tee "$OUT_DIR/logs/same16_allmask_eval.status.log"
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
    2>&1 | tee "$OUT_DIR/logs/same16_allmask_eval.log"
}

summarize_gate() {
  "$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR" "$1"
from __future__ import annotations

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
checkpoint = sys.argv[2]
root = out / "train_runs" / "same16_allmask"
result_paths = sorted(root.glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
if not result_paths:
    raise SystemExit("same16_allmask eval result missing")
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
    "stage": "same16_allmask",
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
(out / "same16_allmask_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
summary = {
    "run_id": "C66C_dllm_vsr_allmask_objective_gate",
    "status": "passed_same16_allmask_gate" if passed else "failed_same16_allmask_gate",
    "gate": {
        "per_max": 0.05,
        "short_output_max": 0.05,
        "len_ratio_min": 0.90,
        "len_ratio_max": 1.10,
    },
    "same16_allmask": payload,
    "full_training_permission": False,
    "next_gate": "If this passes, run same64 with locked dynamic block8 tailpad decode. If it fails, change trainable capacity/adaptation or switch route.",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if not passed:
    raise SystemExit(1)
PY
}

run_train
CKPT="$(latest_ckpt "$ROOT_DIR/$OUT_DIR/train_runs/same16_allmask")"
run_eval "$CKPT"
summarize_gate "$CKPT"
