#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C63_dllm_vsr_tiny_trainfit_gate}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
C62_DIR="${C62_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C62_dllm_vsr_env_forward_probe}"
C61_DIR="${C61_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C61_dllm_vsr_pinyin_trainfit_design_probe}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
DLLM_STAGE2="${DLLM_STAGE2:-models/dllm-vsr/usr2/dream_stage2}"
C63_TORCH_DTYPE="${C63_TORCH_DTYPE:-float32}"
C63_MIXED_PRECISION="${C63_MIXED_PRECISION:-no}"
C63_LR="${C63_LR:-1.0e-5}"
C63_CLEAN_RUNS="${C63_CLEAN_RUNS:-0}"

mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs"
if [[ "$C63_CLEAN_RUNS" == "1" ]]; then
  rm -rf "$OUT_DIR/configs" "$OUT_DIR/train_runs" "$OUT_DIR/gate_summary.json"
  mkdir -p "$OUT_DIR/configs" "$OUT_DIR/train_runs"
fi

PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing C62 venv python: $PY" >&2
  exit 2
fi

{
  echo "run_id: C63_dllm_vsr_tiny_trainfit_gate"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "c62_dir: $C62_DIR"
  echo "c61_dir: $C61_DIR"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "dllm_stage2: $DLLM_STAGE2"
  echo "c63_torch_dtype: $C63_TORCH_DTYPE"
  echo "c63_mixed_precision: $C63_MIXED_PRECISION"
  echo "c63_lr: $C63_LR"
  echo "c63_clean_runs: $C63_CLEAN_RUNS"
} > "$OUT_DIR/run_env.txt"

"$PY" - <<'PY' "$ROOT_DIR/$C62_DIR/forward_probe.json"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"C62 forward_probe.json missing: {path}")
obj = json.loads(path.read_text())
if obj.get("status") != "passed_forward_probe" or not obj.get("loss_is_finite"):
    raise SystemExit(f"C62 did not pass: {obj.get('status')} finite={obj.get('loss_is_finite')}")
print("C62 gate ok")
PY

export ROOT_DIR OUT_DIR C61_DIR DLLM_REPO_DIR USR2_REPO DLLM_STAGE2 C63_TORCH_DTYPE C63_MIXED_PRECISION C63_LR

"$PY" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["ROOT_DIR"]).resolve()
out = (root / os.environ["OUT_DIR"]).resolve()
c61 = (root / os.environ["C61_DIR"]).resolve()
dllm_stage2 = (root / os.environ["DLLM_STAGE2"]).resolve()

def write_cfg(name: str, steps: int, finetune_from: Path) -> Path:
    src = c61 / "configs" / f"{name}_usr2_pinyin_v2.yaml"
    cfg = OmegaConf.load(src)
    cfg.experiment.project = "dllm-vsr-pinyin"
    cfg.experiment.name = f"c63_{name}_usr2_pinyin_v2"
    cfg.experiment.output_dir = str(out / "train_runs" / name)
    cfg.experiment.save_every = max(20, min(50, steps))
    cfg.experiment.eval_every = cfg.experiment.save_every
    cfg.experiment.generate_every = cfg.experiment.save_every
    cfg.experiment.log_every = 5
    cfg.experiment.log_grad_norm_every = 10
    cfg.experiment.resume_from_checkpoint = False
    cfg.experiment.finetune_from = str(finetune_from)
    cfg.model.torch_dtype = str(os.environ["C63_TORCH_DTYPE"])
    cfg.model.gradient_checkpointing = True
    cfg.dataset.vsr.max_video_frames = 400
    cfg.dataset.raw_video.train_crop = "center"
    cfg.dataset.raw_video.enable_time_mask = False
    cfg.dataset.dataloader.num_workers = 0
    cfg.dataset.dataloader.persistent_workers = False
    cfg.optimizer.params.learning_rate = float(os.environ["C63_LR"])
    cfg.lr_scheduler.params.learning_rate = "${optimizer.params.learning_rate}"
    cfg.training.mixed_precision = str(os.environ["C63_MIXED_PRECISION"])
    cfg.training.enable_tf32 = True
    cfg.training.max_batch_size = 1
    cfg.training.max_train_steps = steps
    cfg.training.seed = 20260626
    cfg.eval.block_size = 1
    cfg.eval.threshold = 0.9
    cfg.eval.answer_len = 160
    path = out / "configs" / f"{name}.yaml"
    OmegaConf.save(cfg, path)
    return path

write_cfg("same16", 100, dllm_stage2)
# same64 finetune_from is filled after same16 checkpoint exists.
write_cfg("same64", 160, dllm_stage2)
PY

run_train() {
  local name="$1"
  local cfg="$OUT_DIR/configs/$name.yaml"
  echo "TRAIN $name $(date -Is)" | tee "$OUT_DIR/${name}_train_status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$DLLM_REPO_DIR/training/train.py" config="$ROOT_DIR/$cfg" \
    2>&1 | tee "$OUT_DIR/${name}_train.log"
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
  local name="$1"
  local cfg="$OUT_DIR/configs/$name.yaml"
  local ckpt="$2"
  echo "EVAL $name $ckpt $(date -Is)" | tee "$OUT_DIR/${name}_eval_status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$DLLM_REPO_DIR/eval/dream_eval.py" config="$ROOT_DIR/$cfg" \
      experiment.eval_checkpoint="$ckpt" \
      eval.alg=threshold eval.block_size=1 eval.steps=64 eval.threshold=0.9 \
      eval.dual_cache=false eval.max_samples=-1 \
    2>&1 | tee "$OUT_DIR/${name}_eval.log"
}

run_train same16
SAME16_CKPT="$(latest_ckpt "$ROOT_DIR/$OUT_DIR/train_runs/same16")"
run_eval same16 "$SAME16_CKPT"

"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR"
from __future__ import annotations

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
result_paths = sorted((out / "train_runs" / "same16").glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
if not result_paths:
    raise SystemExit("same16 eval result missing")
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
    if len(examples) < 10 and pred != gt:
        examples.append({"idx": row.get("idx"), "gt": row.get("gt"), "pred": row.get("pred"), "len_ratio": ratio})
per = float(r["wer"]) / 100.0
health = {
    "mean_hyp_ref_len_ratio": sum(ratios) / max(1, len(ratios)),
    "short_output_rate": short / max(1, len(samples)),
    "sequence_exact": exact / max(1, len(samples)),
    "error_examples": examples,
}
passed = per <= 0.05 and health["short_output_rate"] <= 0.05 and 0.90 <= health["mean_hyp_ref_len_ratio"] <= 1.10
if not passed:
    summary = {
        "run_id": "C63_dllm_vsr_tiny_trainfit_gate",
        "status": "failed_tiny_trainfit_gate_same16_per",
        "same16_gate": {"per_max": 0.05, "short_output_max": 0.05, "len_ratio_min": 0.90, "len_ratio_max": 1.10},
        "same16": {
            "result_path": str(rp),
            "checkpoint": r.get("ckpt"),
            "per": per,
            "wer_percent_from_eval": r.get("wer"),
            "n_err": r.get("n_err"),
            "n_total": r.get("n_total"),
            "avg_nfe": r.get("avg_nfe"),
            "n_samples": r.get("n_samples"),
            "health": health,
            "passed": False,
        },
        "same64": {"status": "not_run_same16_gate_failed"},
        "full_training_permission": False,
        "next_gate": "Do not run C64/full training. Diagnose DLLM objective/decode/training stability or change route.",
    }
    (out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    raise SystemExit(1)
print(f"same16 passed: PER={per:.6f}")
PY

"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR/configs/same64.yaml" "$SAME16_CKPT"
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
cfg.experiment.finetune_from = sys.argv[2]
OmegaConf.save(cfg, sys.argv[1])
print(f"same64 finetune_from={sys.argv[2]}")
PY

run_train same64
SAME64_CKPT="$(latest_ckpt "$ROOT_DIR/$OUT_DIR/train_runs/same64")"
run_eval same64 "$SAME64_CKPT"

"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR"
from __future__ import annotations

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])

def latest_eval(name: str) -> tuple[Path, dict, list[dict]]:
    root = out / "train_runs" / name
    candidates = sorted(root.glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit(f"missing eval result for {name}")
    result_path = candidates[-1]
    result = json.loads(result_path.read_text())
    samples_path = result_path.parent / "samples.jsonl"
    samples = [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]
    return result_path, result, samples

def health(samples: list[dict]) -> dict:
    ratios = []
    short = 0
    exact = 0
    harmful = []
    for row in samples:
        gt = str(row.get("gt", "")).split()
        pred = str(row.get("pred", "")).split()
        ratio = len(pred) / max(1, len(gt))
        ratios.append(ratio)
        if ratio < 0.5:
            short += 1
        if pred == gt:
            exact += 1
        if len(harmful) < 10 and pred != gt:
            harmful.append({
                "idx": row.get("idx"),
                "gt": row.get("gt"),
                "pred": row.get("pred"),
                "len_ratio": ratio,
            })
    return {
        "n": len(samples),
        "mean_hyp_ref_len_ratio": sum(ratios) / max(1, len(ratios)),
        "short_output_rate": short / max(1, len(samples)),
        "sequence_exact": exact / max(1, len(samples)),
        "error_examples": harmful,
    }

summary = {
    "run_id": "C63_dllm_vsr_tiny_trainfit_gate",
    "status": "started",
    "same16_gate": {"per_max": 0.05, "short_output_max": 0.05, "len_ratio_min": 0.90, "len_ratio_max": 1.10},
    "same64_gate": {"per_max": 0.10, "short_output_max": 0.05, "len_ratio_min": 0.90, "len_ratio_max": 1.10},
    "full_training_permission": False,
}

passed = True
for name in ("same16", "same64"):
    result_path, result, samples = latest_eval(name)
    h = health(samples)
    per = float(result["wer"]) / 100.0
    gate = summary[f"{name}_gate"]
    name_passed = (
        per <= gate["per_max"]
        and h["short_output_rate"] <= gate["short_output_max"]
        and gate["len_ratio_min"] <= h["mean_hyp_ref_len_ratio"] <= gate["len_ratio_max"]
    )
    passed = passed and name_passed
    summary[name] = {
        "result_path": str(result_path),
        "checkpoint": result.get("ckpt"),
        "per": per,
        "wer_percent_from_eval": result.get("wer"),
        "n_err": result.get("n_err"),
        "n_total": result.get("n_total"),
        "avg_nfe": result.get("avg_nfe"),
        "health": h,
        "passed": name_passed,
    }

summary["status"] = "passed_tiny_trainfit_gate" if passed else "failed_tiny_trainfit_gate"
summary["next_gate"] = "C64 capped held-out only if passed; otherwise diagnose objective/decode."
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if not passed:
    raise SystemExit(1)
PY

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader > "$OUT_DIR/gpu_after.csv" || true
date -Is > "$OUT_DIR/finished_at.txt"
