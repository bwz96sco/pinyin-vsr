#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66_dllm_vsr_tiny_repair_gate}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
C65_DIR="${C65_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C65_dllm_vsr_failure_audit}"
C61_DIR="${C61_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C61_dllm_vsr_pinyin_trainfit_design_probe}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
DLLM_STAGE2="${DLLM_STAGE2:-models/dllm-vsr/usr2/dream_stage2}"
C66_LR="${C66_LR:-5.0e-5}"
C66_ONE1_STEPS="${C66_ONE1_STEPS:-200}"
C66_SAME16_STEPS="${C66_SAME16_STEPS:-220}"
C66_MIN_MASKING_RATE="${C66_MIN_MASKING_RATE:-0.75}"
C66_SAVE_EVERY="${C66_SAVE_EVERY:-100}"
C66_CLEAN_RUNS="${C66_CLEAN_RUNS:-0}"

mkdir -p "$OUT_DIR/configs" "$OUT_DIR/manifests" "$OUT_DIR/train_runs"
if [[ "$C66_CLEAN_RUNS" == "1" ]]; then
  rm -rf "$OUT_DIR/configs" "$OUT_DIR/manifests" "$OUT_DIR/train_runs" "$OUT_DIR/gate_summary.json"
  mkdir -p "$OUT_DIR/configs" "$OUT_DIR/manifests" "$OUT_DIR/train_runs"
fi

PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing DLLM-VSR venv python: $PY" >&2
  exit 2
fi

{
  echo "run_id: C66_dllm_vsr_tiny_repair_gate"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "c65_dir: $C65_DIR"
  echo "c61_dir: $C61_DIR"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "dllm_stage2: $DLLM_STAGE2"
  echo "c66_lr: $C66_LR"
  echo "c66_one1_steps: $C66_ONE1_STEPS"
  echo "c66_same16_steps: $C66_SAME16_STEPS"
  echo "c66_min_masking_rate: $C66_MIN_MASKING_RATE"
  echo "c66_save_every: $C66_SAVE_EVERY"
  echo "c66_clean_runs: $C66_CLEAN_RUNS"
} > "$OUT_DIR/run_env.txt"

"$PY" - <<'PY' "$ROOT_DIR/$C65_DIR/failure_audit.json"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"C65 failure_audit.json missing: {path}")
obj = json.loads(path.read_text())
if obj.get("status") != "completed_audit":
    raise SystemExit(f"C65 not complete: {obj.get('status')}")
if not obj.get("one_delta_retry", {}).get("allowed"):
    raise SystemExit("C65 did not allow a one-delta retry")
print("C65 gate ok")
PY

export ROOT_DIR OUT_DIR C61_DIR DLLM_REPO_DIR USR2_REPO DLLM_STAGE2 C66_LR C66_ONE1_STEPS C66_SAME16_STEPS C66_MIN_MASKING_RATE C66_SAVE_EVERY

"$PY" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ["ROOT_DIR"]).resolve()
out = (root / os.environ["OUT_DIR"]).resolve()
c61 = (root / os.environ["C61_DIR"]).resolve()
dllm_stage2 = (root / os.environ["DLLM_STAGE2"]).resolve()
src_manifest = c61 / "manifests" / "same16"
one_manifest = out / "manifests" / "one1"
one_manifest.mkdir(parents=True, exist_ok=True)

tsv_lines = (src_manifest / "train.tsv").read_text(encoding="utf-8").splitlines()
wrd_lines = (src_manifest / "train.wrd").read_text(encoding="utf-8").splitlines()
if len(tsv_lines) < 2 or not wrd_lines:
    raise SystemExit("same16 manifest missing first sample")
for split in ["train", "test"]:
    (one_manifest / f"{split}.tsv").write_text(tsv_lines[0] + "\n" + tsv_lines[1] + "\n", encoding="utf-8")
    (one_manifest / f"{split}.wrd").write_text(wrd_lines[0] + "\n", encoding="utf-8")

def write_cfg(name: str, manifest_root: Path, steps: int, finetune_from: Path) -> Path:
    src = c61 / "configs" / "same16_usr2_pinyin_v2.yaml"
    cfg = OmegaConf.load(src)
    cfg.experiment.project = "dllm-vsr-pinyin"
    cfg.experiment.name = f"c66_{name}_usr2_pinyin_repair"
    cfg.experiment.output_dir = str(out / "train_runs" / name)
    cfg.experiment.save_every = int(os.environ["C66_SAVE_EVERY"])
    cfg.experiment.eval_every = int(os.environ["C66_SAVE_EVERY"])
    cfg.experiment.generate_every = int(os.environ["C66_SAVE_EVERY"])
    cfg.experiment.log_every = 5
    cfg.experiment.log_grad_norm_every = 10
    cfg.experiment.resume_from_checkpoint = False
    cfg.experiment.finetune_from = str(finetune_from)
    cfg.model.torch_dtype = "float32"
    cfg.model.gradient_checkpointing = True
    cfg.dataset.vsr.manifest_root = str(manifest_root)
    cfg.dataset.vsr.max_video_frames = 400
    cfg.dataset.raw_video.train_crop = "center"
    cfg.dataset.raw_video.enable_time_mask = False
    cfg.dataset.dataloader.num_workers = 0
    cfg.dataset.dataloader.persistent_workers = False
    cfg.optimizer.params.learning_rate = float(os.environ["C66_LR"])
    cfg.lr_scheduler.scheduler = "constant_with_warmup"
    cfg.lr_scheduler.params.learning_rate = "${optimizer.params.learning_rate}"
    cfg.lr_scheduler.params.warmup_steps = 5
    cfg.lr_scheduler.params.min_lr_scale = 1.0
    cfg.training.mixed_precision = "no"
    cfg.training.enable_tf32 = True
    cfg.training.max_batch_size = 1
    cfg.training.max_train_steps = steps
    cfg.training.seed = 20260626
    cfg.training.cond_dropout_prob = 0.0
    cfg.training.min_masking_rate = float(os.environ["C66_MIN_MASKING_RATE"])
    cfg.eval.block_size = 1
    cfg.eval.threshold = 0.9
    cfg.eval.answer_len = 160
    path = out / "configs" / f"{name}.yaml"
    OmegaConf.save(cfg, path)
    return path

write_cfg("one1", one_manifest, int(os.environ["C66_ONE1_STEPS"]), dllm_stage2)
write_cfg("same16", src_manifest, int(os.environ["C66_SAME16_STEPS"]), dllm_stage2)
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
  local ckpt="$2"
  local cfg="$OUT_DIR/configs/$name.yaml"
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

summarize_gate() {
  "$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR" "$1" "$2"
from __future__ import annotations

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
stage = sys.argv[2]
checkpoint = sys.argv[3]
root = out / "train_runs" / stage
result_paths = sorted(root.glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
if not result_paths:
    raise SystemExit(f"{stage} eval result missing")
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
    "stage": stage,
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
(out / f"{stage}_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
if not passed:
    summary = {
        "run_id": "C66_dllm_vsr_tiny_repair_gate",
        "status": f"failed_{stage}_repair_gate",
        "gate": {
            "per_max": 0.05,
            "short_output_max": 0.05,
            "len_ratio_min": 0.90,
            "len_ratio_max": 1.10
        },
        stage: payload,
        "same16": {"status": "not_run" if stage == "one1" else "failed"},
        "full_training_permission": False,
        "next_gate": "If one1 fails park DLLM-VSR route; if same16 fails redesign objective/schedule before C64."
    }
    (out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    raise SystemExit(1)
PY
}

run_train one1
ONE1_CKPT="$(latest_ckpt "$ROOT_DIR/$OUT_DIR/train_runs/one1")"
run_eval one1 "$ONE1_CKPT"
summarize_gate one1 "$ONE1_CKPT"

"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR/configs/same16.yaml" "$ONE1_CKPT"
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
cfg.experiment.finetune_from = sys.argv[2]
OmegaConf.save(cfg, sys.argv[1])
print(f"same16 finetune_from={sys.argv[2]}")
PY

run_train same16
SAME16_CKPT="$(latest_ckpt "$ROOT_DIR/$OUT_DIR/train_runs/same16")"
run_eval same16 "$SAME16_CKPT"
summarize_gate same16 "$SAME16_CKPT"

"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR"
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
one1 = json.loads((out / "one1_summary.json").read_text())
same16 = json.loads((out / "same16_summary.json").read_text())
summary = {
    "run_id": "C66_dllm_vsr_tiny_repair_gate",
    "status": "passed_tiny_repair_gate" if one1["passed"] and same16["passed"] else "failed_tiny_repair_gate",
    "one1": one1,
    "same16": same16,
    "full_training_permission": False,
    "next_gate": "C64 capped held-out only if this passed; full training still locked."
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if summary["status"] != "passed_tiny_repair_gate":
    raise SystemExit(1)
PY
