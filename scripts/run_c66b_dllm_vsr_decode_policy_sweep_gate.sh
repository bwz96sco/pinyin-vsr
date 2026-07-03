#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66B_dllm_vsr_decode_policy_sweep_gate}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
C66A_DIR="${C66A_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66A_dllm_vsr_highmask_continue_gate}"
C66B_SOURCE_CKPT="${C66B_SOURCE_CKPT:-$C66A_DIR/train_runs/same16_highmask/checkpoint-500}"
C66B_CLEAN_RUNS="${C66B_CLEAN_RUNS:-0}"

mkdir -p "$OUT_DIR/configs" "$OUT_DIR/eval_runs" "$OUT_DIR/logs"
if [[ "$C66B_CLEAN_RUNS" == "1" ]]; then
  rm -rf "$OUT_DIR/configs" "$OUT_DIR/eval_runs" "$OUT_DIR/logs" \
    "$OUT_DIR/gate_summary.json" "$OUT_DIR/decode_sweep_summary.json" "$OUT_DIR/run_env.txt"
  mkdir -p "$OUT_DIR/configs" "$OUT_DIR/eval_runs" "$OUT_DIR/logs"
fi

PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing DLLM-VSR venv python: $PY" >&2
  exit 2
fi

{
  echo "run_id: C66B_dllm_vsr_decode_policy_sweep_gate"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "c66a_dir: $C66A_DIR"
  echo "source_ckpt: $C66B_SOURCE_CKPT"
  echo "clean_runs: $C66B_CLEAN_RUNS"
} > "$OUT_DIR/run_env.txt"

export ROOT_DIR OUT_DIR C66A_DIR C66B_SOURCE_CKPT

"$PY" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["ROOT_DIR"]).resolve()
out = (root / os.environ["OUT_DIR"]).resolve()
c66a = (root / os.environ["C66A_DIR"]).resolve()
ckpt = (root / os.environ["C66B_SOURCE_CKPT"]).resolve()

gate_path = c66a / "gate_summary.json"
cfg_path = c66a / "configs" / "same16_highmask.yaml"
if not gate_path.exists():
    raise SystemExit(f"C66A gate summary missing: {gate_path}")
if not cfg_path.exists():
    raise SystemExit(f"C66A config missing: {cfg_path}")
if not ckpt.exists():
    raise SystemExit(f"C66B source checkpoint missing: {ckpt}")

gate = json.loads(gate_path.read_text())
if gate.get("full_training_permission") is not False:
    raise SystemExit("C66A does not have explicit full_training_permission=false")

cfg = OmegaConf.load(cfg_path)
cfg.experiment.name = "c66b_same16_decode_policy_sweep"
cfg.experiment.output_dir = str(out / "eval_runs")
cfg.experiment.eval_checkpoint = str(ckpt)
cfg.training.mixed_precision = "no"
cfg.dataset.dataloader.num_workers = 0
cfg.eval.answer_len = 160

path = out / "configs" / "same16_decode_sweep.yaml"
OmegaConf.save(cfg, path)
print(f"wrote {path}")
PY

run_eval() {
  local name="$1"
  local alg="$2"
  local block="$3"
  local steps="$4"
  local threshold="$5"
  local fixed_k="$6"
  local factor="$7"
  local dual_cache="$8"
  local tail_token="$9"
  local eos_tail_mode="${10}"

  echo "EVAL $name $(date -Is)" | tee "$OUT_DIR/logs/${name}.status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$DLLM_REPO_DIR/eval/dream_eval.py" \
      config="$ROOT_DIR/$OUT_DIR/configs/same16_decode_sweep.yaml" \
      experiment.eval_checkpoint="$ROOT_DIR/$C66B_SOURCE_CKPT" \
      eval.alg="$alg" \
      eval.block_size="$block" \
      eval.steps="$steps" \
      eval.threshold="$threshold" \
      eval.fixed_k="$fixed_k" \
      eval.factor="$factor" \
      eval.dual_cache="$dual_cache" \
      eval.tail_token="$tail_token" \
      eval.eos_tail_mode="$eos_tail_mode" \
      eval.max_samples=-1 \
    2>&1 | tee "$OUT_DIR/logs/${name}.log"
}

# Material decode changes versus C66A block_size=1 threshold decode.
# Keep candidate count small: full same16 eval is slow on RTX8000.
run_eval th_b4_s64_t090_tailpad threshold 4 64 0.90 1 1.0 false pad fill
run_eval th_b8_s64_t090_tailpad threshold 8 64 0.90 1 1.0 false pad fill
run_eval th_b8_s128_t095_tailpad threshold 8 128 0.95 1 1.0 false pad fill
run_eval dyn_b8_s64_f10_tailpad dynamic 8 64 0.90 1 1.0 false pad fill

"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR"
from __future__ import annotations

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
result_paths = sorted((out / "eval_runs").glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
if not result_paths:
    raise SystemExit("no decode sweep result.json files found")

def load_samples(result_path: Path):
    samples_path = result_path.parent / "samples.jsonl"
    if not samples_path.exists():
        return []
    return [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]

rows = []
for rp in result_paths:
    r = json.loads(rp.read_text())
    samples = load_samples(rp)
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
    rows.append({
        "name": rp.parent.name,
        "result_path": str(rp),
        "per": per,
        "wer_percent_from_eval": r.get("wer"),
        "n_err": r.get("n_err"),
        "n_total": r.get("n_total"),
        "avg_nfe": r.get("avg_nfe"),
        "n_samples": r.get("n_samples"),
        "alg": r.get("alg"),
        "block_size": r.get("block_size"),
        "steps": r.get("steps"),
        "dual_cache": r.get("dual_cache"),
        "threshold": r.get("threshold"),
        "fixed_k": r.get("fixed_k"),
        "factor": r.get("factor"),
        "health": health,
        "passed": passed,
    })

rows.sort(key=lambda x: (x["per"], x["health"]["short_output_rate"], abs(x["health"]["mean_hyp_ref_len_ratio"] - 1.0)))
best = rows[0]
summary = {
    "run_id": "C66B_dllm_vsr_decode_policy_sweep_gate",
    "status": "passed_same16_decode_gate" if best["passed"] else "failed_same16_decode_gate",
    "gate": {
        "per_max": 0.05,
        "short_output_max": 0.05,
        "len_ratio_min": 0.90,
        "len_ratio_max": 1.10,
    },
    "best": best,
    "candidates": rows,
    "full_training_permission": False,
    "next_gate": "If best passes, lock decode policy and run same64. If best fails, redesign trainable params/objective or switch route.",
}
(out / "decode_sweep_summary.json").write_text(json.dumps({"candidates": rows}, indent=2), encoding="utf-8")
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if not best["passed"]:
    raise SystemExit(1)
PY
