#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66A_dllm_vsr_highmask_continue_gate}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
C66_DIR="${C66_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66_dllm_vsr_tiny_repair_gate}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
C66A_SOURCE_CKPT="${C66A_SOURCE_CKPT:-$C66_DIR/train_runs/same16/checkpoint-220}"
C66A_LR="${C66A_LR:-5.0e-5}"
C66A_STEPS="${C66A_STEPS:-500}"
C66A_MIN_MASKING_RATE="${C66A_MIN_MASKING_RATE:-0.95}"
C66A_FORCE_MASK_PROB="${C66A_FORCE_MASK_PROB:-0.95}"
C66A_SAVE_EVERY="${C66A_SAVE_EVERY:-100}"
C66A_CLEAN_RUNS="${C66A_CLEAN_RUNS:-0}"

mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs"
if [[ "$C66A_CLEAN_RUNS" == "1" ]]; then
  rm -rf "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/gate_summary.json" \
    "$OUT_DIR/patched_train_force_mask.py" \
    "$OUT_DIR/same16_highmask_summary.json" \
    "$OUT_DIR/same16_highmask_train.log" \
    "$OUT_DIR/same16_highmask_train_status.log" \
    "$OUT_DIR/same16_highmask_eval.log" \
    "$OUT_DIR/same16_highmask_eval_status.log" \
    "$OUT_DIR/tmux.log"
  mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs"
fi

PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing DLLM-VSR venv python: $PY" >&2
  exit 2
fi

{
  echo "run_id: C66A_dllm_vsr_highmask_continue_gate"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "c66_dir: $C66_DIR"
  echo "source_ckpt: $C66A_SOURCE_CKPT"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "c66a_lr: $C66A_LR"
  echo "c66a_steps: $C66A_STEPS"
  echo "c66a_min_masking_rate: $C66A_MIN_MASKING_RATE"
  echo "c66a_force_mask_prob: $C66A_FORCE_MASK_PROB"
  echo "c66a_save_every: $C66A_SAVE_EVERY"
  echo "c66a_clean_runs: $C66A_CLEAN_RUNS"
} > "$OUT_DIR/run_env.txt"

export ROOT_DIR OUT_DIR C66_DIR C66A_SOURCE_CKPT C66A_LR C66A_STEPS C66A_MIN_MASKING_RATE C66A_FORCE_MASK_PROB C66A_SAVE_EVERY

"$PY" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["ROOT_DIR"]).resolve()
out = (root / os.environ["OUT_DIR"]).resolve()
c66 = (root / os.environ["C66_DIR"]).resolve()
source_ckpt = (root / os.environ["C66A_SOURCE_CKPT"]).resolve()

same16_summary = c66 / "same16_summary.json"
if not same16_summary.exists():
    raise SystemExit(f"C66 same16 summary missing: {same16_summary}")
same16 = json.loads(same16_summary.read_text())
if same16.get("passed"):
    raise SystemExit("C66 already passed same16; C66A high-mask repair is not the right next gate")
if not source_ckpt.exists():
    raise SystemExit(f"C66A source checkpoint missing: {source_ckpt}")

src = c66 / "configs" / "same16.yaml"
cfg = OmegaConf.load(src)
cfg.experiment.name = "c66a_same16_highmask_continue"
cfg.experiment.output_dir = str(out / "train_runs" / "same16_highmask")
cfg.experiment.save_every = int(os.environ["C66A_SAVE_EVERY"])
cfg.experiment.eval_every = int(os.environ["C66A_SAVE_EVERY"])
cfg.experiment.generate_every = int(os.environ["C66A_SAVE_EVERY"])
cfg.experiment.log_every = 5
cfg.experiment.log_grad_norm_every = 10
cfg.experiment.resume_from_checkpoint = False
cfg.experiment.finetune_from = str(source_ckpt)
cfg.optimizer.params.learning_rate = float(os.environ["C66A_LR"])
cfg.lr_scheduler.scheduler = "constant_with_warmup"
cfg.lr_scheduler.params.learning_rate = "${optimizer.params.learning_rate}"
cfg.lr_scheduler.params.warmup_steps = 5
cfg.lr_scheduler.params.min_lr_scale = 1.0
cfg.training.mixed_precision = "no"
cfg.training.max_train_steps = int(os.environ["C66A_STEPS"])
cfg.training.cond_dropout_prob = 0.0
cfg.training.min_masking_rate = float(os.environ["C66A_MIN_MASKING_RATE"])
cfg.training.force_mask_prob = float(os.environ["C66A_FORCE_MASK_PROB"])
cfg.training.seed = 20260626
cfg.eval.block_size = 1
cfg.eval.threshold = 0.9
cfg.eval.answer_len = 160

path = out / "configs" / "same16_highmask.yaml"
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
    raise SystemExit(f"train.py corruption-call pattern count={count}; refuse unverified high-mask run")
patched = text.replace(needle, replacement, 1)
dst.write_text(patched)
print(f"wrote {dst}")
PY

run_train() {
  local cfg="$OUT_DIR/configs/same16_highmask.yaml"
  echo "TRAIN same16_highmask $(date -Is)" | tee "$OUT_DIR/same16_highmask_train_status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$OUT_DIR/patched_train_force_mask.py" config="$ROOT_DIR/$cfg" \
    2>&1 | tee "$OUT_DIR/same16_highmask_train.log"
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
  local cfg="$OUT_DIR/configs/same16_highmask.yaml"
  echo "EVAL same16_highmask $ckpt $(date -Is)" | tee "$OUT_DIR/same16_highmask_eval_status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$DLLM_REPO_DIR/eval/dream_eval.py" config="$ROOT_DIR/$cfg" \
      experiment.eval_checkpoint="$ckpt" \
      eval.alg=threshold eval.block_size=1 eval.steps=64 eval.threshold=0.9 \
      eval.dual_cache=false eval.max_samples=-1 \
    2>&1 | tee "$OUT_DIR/same16_highmask_eval.log"
}

summarize_gate() {
  "$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR" "$1"
from __future__ import annotations

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
checkpoint = sys.argv[2]
root = out / "train_runs" / "same16_highmask"
result_paths = sorted(root.glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
if not result_paths:
    raise SystemExit("same16_highmask eval result missing")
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
    "stage": "same16_highmask",
    "result_path": str(rp),
    "checkpoint": checkpoint,
    "per": per,
    "wer_percent_from_eval": r.get("wer"),
    "n_err": r.get("n_err"),
    "n_total": r.get("n_total"),
    "avg_nfe": r.get("avg_nfe"),
    "n_samples": r.get("n_samples"),
    "health": health,
    "passed": passed,
}
(out / "same16_highmask_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
summary = {
    "run_id": "C66A_dllm_vsr_highmask_continue_gate",
    "status": "passed_same16_highmask_gate" if passed else "failed_same16_highmask_gate",
    "gate": {
        "per_max": 0.05,
        "short_output_max": 0.05,
        "len_ratio_min": 0.90,
        "len_ratio_max": 1.10,
    },
    "same16_highmask": payload,
    "full_training_permission": False,
    "next_gate": "If this passes, run same64 repair before capped held-out. If it fails, redesign adaptation/objective or route.",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if not passed:
    raise SystemExit(1)
PY
}

run_train
CKPT="$(latest_ckpt "$ROOT_DIR/$OUT_DIR/train_runs/same16_highmask")"
run_eval "$CKPT"
summarize_gate "$CKPT"
