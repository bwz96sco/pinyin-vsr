#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C68A_dllm_vsr_regularized_capped_repair_gate}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
VENV_DIR="${VENV_DIR:-.venv-dllm-vsr}"
DLLM_REPO_DIR="${DLLM_REPO_DIR:-external/dllm-vsr}"
USR2_REPO="${USR2_REPO:-external/dllm-vsr/third_party/usr2}"
SPLIT_DIR="${SPLIT_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5R_failure_audit_and_route_redesign/random_split_512_128_128/data}"
CHINESE_LIPS_ROOT="${CHINESE_LIPS_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/cnvsrc_data/chinese_lips_pinyin}"
C66E_DIR="${C66E_DIR:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C66E_dllm_vsr_highrank_same64_gate}"
C66E_SOURCE_CKPT="${C66E_SOURCE_CKPT:-${C66E_DIR}/train_runs/same64_highrank/checkpoint-1600}"
C68A_LORA_R="${C68A_LORA_R:-64}"
C68A_LORA_ALPHA="${C68A_LORA_ALPHA:-128}"
C68A_LR="${C68A_LR:-5.0e-6}"
C68A_STEPS="${C68A_STEPS:-750}"
C68A_FORCE_MASK_PROB="${C68A_FORCE_MASK_PROB:-0.95}"
C68A_SAVE_EVERY="${C68A_SAVE_EVERY:-250}"
C68A_LORA_DROPOUT="${C68A_LORA_DROPOUT:-0.20}"
C68A_WEIGHT_DECAY="${C68A_WEIGHT_DECAY:-0.05}"
C68A_GRAD_ACCUM="${C68A_GRAD_ACCUM:-2}"
C68A_VALID_PER_MAX_TO_TEST="${C68A_VALID_PER_MAX_TO_TEST:-0.75}"
C68A_VALID_IMPROVEMENT_MIN="${C68A_VALID_IMPROVEMENT_MIN:-0.10}"
C68A_C67_VALID_PER="${C68A_C67_VALID_PER:-0.8911787365177196}"
C68A_MIN_VALID_MASKED_ACC="${C68A_MIN_VALID_MASKED_ACC:-0.12}"
C68A_MAX_VIDEO_FRAMES="${C68A_MAX_VIDEO_FRAMES:-520}"
C68A_CLEAN_RUNS="${C68A_CLEAN_RUNS:-0}"
C68A_PRECHECK_ONLY="${C68A_PRECHECK_ONLY:-0}"

mkdir -p "$OUT_DIR/configs" "$OUT_DIR/manifests" "$OUT_DIR/train_runs" "$OUT_DIR/eval_runs" "$OUT_DIR/logs"
if [[ "$C68A_CLEAN_RUNS" == "1" ]]; then
  rm -rf "$OUT_DIR/configs" "$OUT_DIR/manifests" "$OUT_DIR/train_runs" "$OUT_DIR/eval_runs" "$OUT_DIR/logs" \
    "$OUT_DIR/patched_train_highrank.py" "$OUT_DIR/gate_summary.json" "$OUT_DIR/preflight_summary.json" \
    "$OUT_DIR/valid_sweep_summary.json" "$OUT_DIR/test_best_summary.json" "$OUT_DIR/run_env.txt" "$OUT_DIR/tmux.log"
  mkdir -p "$OUT_DIR/configs" "$OUT_DIR/manifests" "$OUT_DIR/train_runs" "$OUT_DIR/eval_runs" "$OUT_DIR/logs"
fi

PY="$VENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "missing DLLM-VSR venv python: $PY" >&2
  exit 2
fi

{
  echo "run_id: C68A_dllm_vsr_regularized_capped_repair_gate"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "venv_dir: $VENV_DIR"
  echo "dllm_repo_dir: $DLLM_REPO_DIR"
  echo "usr2_repo: $USR2_REPO"
  echo "split_dir: $SPLIT_DIR"
  echo "chinese_lips_root: $CHINESE_LIPS_ROOT"
  echo "c66e_dir: $C66E_DIR"
  echo "source_ckpt: $C66E_SOURCE_CKPT"
  echo "lora_r: $C68A_LORA_R"
  echo "lora_alpha: $C68A_LORA_ALPHA"
  echo "lr: $C68A_LR"
  echo "steps: $C68A_STEPS"
  echo "force_mask_prob: $C68A_FORCE_MASK_PROB"
  echo "save_every: $C68A_SAVE_EVERY"
  echo "lora_dropout: $C68A_LORA_DROPOUT"
  echo "weight_decay: $C68A_WEIGHT_DECAY"
  echo "grad_accum: $C68A_GRAD_ACCUM"
  echo "valid_per_max_to_test: $C68A_VALID_PER_MAX_TO_TEST"
  echo "valid_improvement_min: $C68A_VALID_IMPROVEMENT_MIN"
  echo "c67_valid_per: $C68A_C67_VALID_PER"
  echo "min_valid_masked_acc: $C68A_MIN_VALID_MASKED_ACC"
  echo "max_video_frames: $C68A_MAX_VIDEO_FRAMES"
  echo "clean_runs: $C68A_CLEAN_RUNS"
  echo "precheck_only: $C68A_PRECHECK_ONLY"
} > "$OUT_DIR/run_env.txt"

export ROOT_DIR OUT_DIR SPLIT_DIR CHINESE_LIPS_ROOT C66E_DIR C66E_SOURCE_CKPT
export C68A_LORA_R C68A_LORA_ALPHA C68A_LR C68A_STEPS C68A_FORCE_MASK_PROB C68A_SAVE_EVERY C68A_MAX_VIDEO_FRAMES
export C68A_LORA_DROPOUT C68A_WEIGHT_DECAY C68A_GRAD_ACCUM C68A_VALID_PER_MAX_TO_TEST C68A_VALID_IMPROVEMENT_MIN C68A_C67_VALID_PER C68A_MIN_VALID_MASKED_ACC

"$PY" - <<'PY'
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from statistics import mean

from omegaconf import OmegaConf

root = Path(os.environ["ROOT_DIR"]).resolve()
out = (root / os.environ["OUT_DIR"]).resolve()
split_dir = (root / os.environ["SPLIT_DIR"]).resolve()
video_root = (root / os.environ["CHINESE_LIPS_ROOT"]).resolve()
c66e = (root / os.environ["C66E_DIR"]).resolve()
source_ckpt = (root / os.environ["C66E_SOURCE_CKPT"]).resolve()

required = [
    split_dir / "train512.csv",
    split_dir / "valid128.csv",
    split_dir / "test128.csv",
    split_dir / "pinyin_refs_subset.csv",
    c66e / "gate_summary.json",
    c66e / "configs" / "same64_highrank.yaml",
    source_ckpt / "trainable_model.safetensors",
]
for path in required:
    if not path.exists():
        raise SystemExit(f"required input missing: {path}")

c66e_gate = json.loads((c66e / "gate_summary.json").read_text())
if c66e_gate.get("status") != "passed_same64_highrank_gate":
    raise SystemExit(f"C66E unexpected status: {c66e_gate.get('status')}")

def read_refs(path: Path) -> dict[str, str]:
    refs: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            refs[row["sample_id"]] = row["reference_pinyin"].strip()
    return refs

def read_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 4:
                continue
            dataset, rel_path, frames, token_ids = row[:4]
            rows.append(
                {
                    "dataset": dataset,
                    "rel_path": rel_path,
                    "frames": int(frames),
                    "token_ids": token_ids,
                    "sample_id": Path(rel_path).stem,
                }
            )
    return rows

refs = read_refs(split_dir / "pinyin_refs_subset.csv")
splits = {
    "train512": read_rows(split_dir / "train512.csv"),
    "valid128": read_rows(split_dir / "valid128.csv"),
    "test128": read_rows(split_dir / "test128.csv"),
}

def write_split(manifest_dir: Path, split_name: str, rows: list[dict]) -> dict:
    missing_refs: list[str] = []
    missing_videos: list[str] = []
    frame_counts: list[int] = []
    label_lengths: list[int] = []
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with (manifest_dir / f"{split_name}.tsv").open("w", encoding="utf-8") as tsv, (
        manifest_dir / f"{split_name}.wrd"
    ).open("w", encoding="utf-8") as wrd:
        tsv.write(str(video_root) + "\n")
        for row in rows:
            label = refs.get(row["sample_id"], "")
            if not label:
                missing_refs.append(row["sample_id"])
            video_path = video_root / row["rel_path"]
            if not video_path.exists():
                missing_videos.append(str(video_path))
            frame_count = int(row["frames"])
            duration = frame_count / 25.0
            tsv.write(f"{row['sample_id']}\t{row['rel_path']}\t\t{frame_count}\t0\t{duration:.3f}\n")
            wrd.write(label + "\n")
            frame_counts.append(frame_count)
            label_lengths.append(len(label.split()))
    return {
        "split": split_name,
        "rows": len(rows),
        "missing_refs_count": len(set(missing_refs)),
        "missing_videos_count": len(set(missing_videos)),
        "missing_videos_sample": sorted(set(missing_videos))[:5],
        "max_frames": max(frame_counts) if frame_counts else None,
        "mean_frames": mean(frame_counts) if frame_counts else None,
        "max_label_syllables": max(label_lengths) if label_lengths else None,
        "mean_label_syllables": mean(label_lengths) if label_lengths else None,
    }

def make_manifest_pair(name: str, eval_split: str) -> dict:
    manifest_dir = out / "manifests" / name
    train_stats = write_split(manifest_dir, "train", splits["train512"])
    eval_stats = write_split(manifest_dir, "test", splits[eval_split])
    return {
        "name": name,
        "manifest_dir": str(manifest_dir),
        "train": train_stats,
        "test_alias": eval_split,
        "test": eval_stats,
    }

manifest_valid = make_manifest_pair("train512_valid128", "valid128")
manifest_test = make_manifest_pair("train512_test128", "test128")

base_cfg = OmegaConf.load(c66e / "configs" / "same64_highrank.yaml")
base_cfg.experiment.name = "c68a_train512_valid128_regularized_highrank_lora"
base_cfg.experiment.output_dir = str(out / "train_runs" / "train512_regularized_highrank")
base_cfg.experiment.save_every = int(os.environ["C68A_SAVE_EVERY"])
base_cfg.experiment.eval_every = int(os.environ["C68A_SAVE_EVERY"])
base_cfg.experiment.generate_every = int(os.environ["C68A_SAVE_EVERY"])
base_cfg.experiment.log_every = 10
base_cfg.experiment.log_grad_norm_every = 25
base_cfg.experiment.resume_from_checkpoint = False
base_cfg.experiment.finetune_from = str(source_ckpt)
base_cfg.wandb.mode = "offline"
base_cfg.model.lora.r = int(os.environ["C68A_LORA_R"])
base_cfg.model.lora.alpha = int(os.environ["C68A_LORA_ALPHA"])
base_cfg.model.lora.dropout = float(os.environ["C68A_LORA_DROPOUT"])
base_cfg.model.torch_dtype = "float32"
base_cfg.model.gradient_checkpointing = True
base_cfg.model.force_first_eos_mask = False
base_cfg.model.train_batch_pad_loss = True
base_cfg.dataset.vsr.manifest_root = str(out / "manifests" / "train512_valid128")
base_cfg.dataset.vsr.max_video_frames = int(os.environ["C68A_MAX_VIDEO_FRAMES"])
base_cfg.dataset.raw_video.train_crop = "center"
base_cfg.dataset.raw_video.enable_time_mask = False
base_cfg.dataset.dataloader.num_workers = 0
base_cfg.dataset.dataloader.persistent_workers = False
base_cfg.optimizer.params.learning_rate = float(os.environ["C68A_LR"])
base_cfg.optimizer.params.weight_decay = float(os.environ["C68A_WEIGHT_DECAY"])
base_cfg.lr_scheduler.scheduler = "constant_with_warmup"
base_cfg.lr_scheduler.params.learning_rate = "${optimizer.params.learning_rate}"
base_cfg.lr_scheduler.params.warmup_steps = 20
base_cfg.lr_scheduler.params.min_lr_scale = 1.0
base_cfg.training.mixed_precision = "no"
base_cfg.training.gradient_accumulation_steps = int(os.environ["C68A_GRAD_ACCUM"])
base_cfg.training.max_train_steps = int(os.environ["C68A_STEPS"])
base_cfg.training.cond_dropout_prob = 0.0
base_cfg.training.min_masking_rate = float(os.environ["C68A_FORCE_MASK_PROB"])
base_cfg.training.force_mask_prob = float(os.environ["C68A_FORCE_MASK_PROB"])
base_cfg.training.seed = 20260626
base_cfg.training.max_batch_size = 1
base_cfg.training.max_tokens = 1200
base_cfg.eval.alg = "dynamic"
base_cfg.eval.block_size = 8
base_cfg.eval.steps = 64
base_cfg.eval.factor = 1.0
base_cfg.eval.threshold = 0.9
base_cfg.eval.tail_token = "pad"
base_cfg.eval.eos_tail_mode = "fill"
base_cfg.eval.answer_len = 160

train_cfg_path = out / "configs" / "train512_valid128_regularized_highrank.yaml"
OmegaConf.save(base_cfg, train_cfg_path)

valid_eval_cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
valid_eval_cfg.experiment.name = "c68a_eval_valid128_regularized_highrank_lora"
valid_eval_cfg.experiment.output_dir = str(out / "eval_runs" / "valid128")
valid_eval_cfg.dataset.vsr.manifest_root = str(out / "manifests" / "train512_valid128")
valid_eval_path = out / "configs" / "eval_valid128_regularized_highrank.yaml"
OmegaConf.save(valid_eval_cfg, valid_eval_path)

test_eval_cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
test_eval_cfg.experiment.name = "c68a_eval_test128_regularized_highrank_lora"
test_eval_cfg.experiment.output_dir = str(out / "eval_runs" / "test128")
test_eval_cfg.dataset.vsr.manifest_root = str(out / "manifests" / "train512_test128")
test_eval_path = out / "configs" / "eval_test128_regularized_highrank.yaml"
OmegaConf.save(test_eval_cfg, test_eval_path)

ids = {name: {row["sample_id"] for row in rows} for name, rows in splits.items()}
overlap = {
    "train_valid": len(ids["train512"] & ids["valid128"]),
    "train_test": len(ids["train512"] & ids["test128"]),
    "valid_test": len(ids["valid128"] & ids["test128"]),
}
summary = {
    "run_id": "C68A_dllm_vsr_regularized_capped_repair_gate",
    "status": "passed_preflight" if all(v == 0 for v in overlap.values()) else "failed_overlap_preflight",
    "source_c66e_status": c66e_gate.get("status"),
    "source_checkpoint": str(source_ckpt),
    "split_dir": str(split_dir),
    "video_root": str(video_root),
    "splits": {k: len(v) for k, v in splits.items()},
    "max_video_frames": int(os.environ["C68A_MAX_VIDEO_FRAMES"]),
    "regularization": {
        "lr": float(os.environ["C68A_LR"]),
        "steps": int(os.environ["C68A_STEPS"]),
        "save_every": int(os.environ["C68A_SAVE_EVERY"]),
        "force_mask_prob": float(os.environ["C68A_FORCE_MASK_PROB"]),
        "lora_dropout": float(os.environ["C68A_LORA_DROPOUT"]),
        "weight_decay": float(os.environ["C68A_WEIGHT_DECAY"]),
        "grad_accum": int(os.environ["C68A_GRAD_ACCUM"]),
    },
    "overlap": overlap,
    "manifest_valid": manifest_valid,
    "manifest_test": manifest_test,
    "configs": {
        "train_valid": str(train_cfg_path),
        "eval_valid": str(valid_eval_path),
        "eval_test": str(test_eval_path),
    },
    "full_training_permission": False,
}
bad_counts = []
for manifest in [manifest_valid, manifest_test]:
    for section in ["train", "test"]:
        stats = manifest[section]
        if stats["missing_refs_count"] or stats["missing_videos_count"]:
            bad_counts.append({"manifest": manifest["name"], "section": section, "stats": stats})
if bad_counts:
    summary["status"] = "failed_missing_input_preflight"
    summary["bad_counts"] = bad_counts
too_long = {
    split_name: max((row["frames"] for row in rows), default=0)
    for split_name, rows in splits.items()
    if max((row["frames"] for row in rows), default=0) > int(os.environ["C68A_MAX_VIDEO_FRAMES"])
}
if too_long:
    summary["status"] = "failed_max_frame_preflight"
    summary["too_long"] = too_long
(out / "preflight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if summary["status"] != "passed_preflight":
    raise SystemExit(1)
PY

if [[ "$C68A_PRECHECK_ONLY" == "1" ]]; then
  echo "C68A precheck complete; not launching training."
  exit 0
fi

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
    raise SystemExit(f"corrupt_answer_region call pattern count={count}; refuse unverified C68A run")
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
  local cfg="$OUT_DIR/configs/train512_valid128_regularized_highrank.yaml"
  echo "TRAIN train512_regularized_highrank $(date -Is)" | tee "$OUT_DIR/logs/train512_regularized_highrank_train.status.log"
  PYTHONPATH="$ROOT_DIR/$DLLM_REPO_DIR:$ROOT_DIR/$USR2_REPO:${PYTHONPATH:-}" \
    USR2_REPO="$ROOT_DIR/$USR2_REPO" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=offline \
    "$PY" "$ROOT_DIR/$OUT_DIR/patched_train_highrank.py" config="$ROOT_DIR/$cfg" \
    2>&1 | tee "$OUT_DIR/logs/train512_regularized_highrank_train.log"
}

checkpoint_list() {
  "$PY" - <<'PY' "$1"
import sys
from pathlib import Path
out = Path(sys.argv[1])
ckpts = [p for p in out.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")]
if not ckpts:
    raise SystemExit(f"no checkpoint in {out}")
ckpts.sort(key=lambda p: int(p.name.split("-")[1]))
for ckpt in ckpts:
    print(ckpt)
PY
}

run_eval_cfg() {
  local split_name="$1"
  local cfg="$2"
  local ckpt="$3"
  echo "EVAL $split_name $ckpt $(date -Is)" | tee -a "$OUT_DIR/logs/${split_name}_eval.status.log"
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
    2>&1 | tee -a "$OUT_DIR/logs/${split_name}_eval.log"
}

summarize_result() {
  "$PY" - <<'PY' "$1" "$2"
from __future__ import annotations

import json
import sys
from pathlib import Path

eval_root = Path(sys.argv[1])
split_name = sys.argv[2]
result_paths = sorted(eval_root.glob("eval_dream_*/result.json"), key=lambda p: p.stat().st_mtime)
if not result_paths:
    raise SystemExit(f"{split_name} eval result missing under {eval_root}")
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
    if len(examples) < 8 and pred != gt:
        examples.append({"idx": row.get("idx"), "gt": row.get("gt"), "pred": row.get("pred"), "len_ratio": ratio})

payload = {
    "split": split_name,
    "result_path": str(rp),
    "per": float(r["wer"]) / 100.0,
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
    "checkpoint": r.get("ckpt"),
    "health": {
        "mean_hyp_ref_len_ratio": sum(ratios) / max(1, len(ratios)),
        "short_output_rate": short / max(1, len(samples)),
        "sequence_exact": exact / max(1, len(samples)),
        "error_examples": examples,
    },
}
print(json.dumps(payload))
PY
}

screen_valid() {
  "$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR"
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
valid_sweep = json.loads((out / "valid_sweep_summary.json").read_text())
best_valid = valid_sweep["best_valid"]
log_path = out / "logs" / "train512_regularized_highrank_train.log"
mask_acc_rows = []
if log_path.exists():
    for match in re.finditer(r"\[TEST@(\d+)\]\s+masked_acc=([0-9.]+)%", log_path.read_text(errors="replace")):
        mask_acc_rows.append({"step": int(match.group(1)), "masked_acc": float(match.group(2)) / 100.0})
max_masked_acc = max((row["masked_acc"] for row in mask_acc_rows), default=None)
gate = {
    "valid_per_max_to_test": float(os.environ["C68A_VALID_PER_MAX_TO_TEST"]),
    "valid_improvement_min": float(os.environ["C68A_VALID_IMPROVEMENT_MIN"]),
    "c67_valid_per": float(os.environ["C68A_C67_VALID_PER"]),
    "min_valid_masked_acc": float(os.environ["C68A_MIN_VALID_MASKED_ACC"]),
    "test_per_max": 0.75,
    "short_output_max": 0.10,
    "len_ratio_min": 0.80,
    "len_ratio_max": 1.20,
    "baseline_c45_test_per": 0.7683026584867075,
}
valid_health = best_valid["health"]
valid_improvement = gate["c67_valid_per"] - best_valid["per"]
masked_acc_ok = max_masked_acc is None or max_masked_acc >= gate["min_valid_masked_acc"]
passed = (
    best_valid["per"] <= gate["valid_per_max_to_test"]
    and valid_improvement >= gate["valid_improvement_min"]
    and valid_health["short_output_rate"] <= gate["short_output_max"]
    and gate["len_ratio_min"] <= valid_health["mean_hyp_ref_len_ratio"] <= gate["len_ratio_max"]
    and masked_acc_ok
)
summary = {
    "run_id": "C68A_dllm_vsr_regularized_capped_repair_gate",
    "status": "passed_valid_screen_ready_for_test" if passed else "failed_valid_failfast_gate",
    "stage": "valid128_screen",
    "gate": gate,
    "best_valid": best_valid,
    "valid_improvement_over_c67": valid_improvement,
    "train_validation_masked_acc": {
        "rows": mask_acc_rows,
        "max_masked_acc": max_masked_acc,
        "parse_warning": None if mask_acc_rows else "No [TEST@step] masked_acc rows found in training log.",
    },
    "valid_sweep": valid_sweep["valid128"],
    "test128": None,
    "full_training_permission": False,
    "next_gate": "Run test128 only if this screen passes. If it fails, move to C68B stronger visual/source-pretraining scout before any midscale or full training.",
}
if not passed:
    (out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), file=sys.stderr)
    raise SystemExit(2)
print(best_valid["checkpoint"])
PY
}

write_gate() {
  "$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR"
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
valid_sweep = json.loads((out / "valid_sweep_summary.json").read_text())
test_best = json.loads((out / "test_best_summary.json").read_text())
best_valid = valid_sweep["best_valid"]
log_path = out / "logs" / "train512_regularized_highrank_train.log"
mask_acc_rows = []
if log_path.exists():
    for match in re.finditer(r"\[TEST@(\d+)\]\s+masked_acc=([0-9.]+)%", log_path.read_text(errors="replace")):
        mask_acc_rows.append({"step": int(match.group(1)), "masked_acc": float(match.group(2)) / 100.0})
max_masked_acc = max((row["masked_acc"] for row in mask_acc_rows), default=None)
gate = {
    "valid_per_max_to_test": float(os.environ["C68A_VALID_PER_MAX_TO_TEST"]),
    "valid_improvement_min": float(os.environ["C68A_VALID_IMPROVEMENT_MIN"]),
    "c67_valid_per": float(os.environ["C68A_C67_VALID_PER"]),
    "min_valid_masked_acc": float(os.environ["C68A_MIN_VALID_MASKED_ACC"]),
    "test_per_max": 0.75,
    "short_output_max": 0.10,
    "len_ratio_min": 0.80,
    "len_ratio_max": 1.20,
    "baseline_c45_test_per": 0.7683026584867075,
}
test = test_best["test128"]
valid_health = best_valid["health"]
test_health = test["health"]
valid_improvement = gate["c67_valid_per"] - best_valid["per"]
masked_acc_ok = max_masked_acc is None or max_masked_acc >= gate["min_valid_masked_acc"]
passed = (
    best_valid["per"] <= gate["valid_per_max_to_test"]
    and valid_improvement >= gate["valid_improvement_min"]
    and valid_health["short_output_rate"] <= gate["short_output_max"]
    and gate["len_ratio_min"] <= valid_health["mean_hyp_ref_len_ratio"] <= gate["len_ratio_max"]
    and masked_acc_ok
    and test["per"] <= gate["test_per_max"]
    and test_health["short_output_rate"] <= gate["short_output_max"]
    and gate["len_ratio_min"] <= test_health["mean_hyp_ref_len_ratio"] <= gate["len_ratio_max"]
    and test["per"] < gate["baseline_c45_test_per"]
)
summary = {
    "run_id": "C68A_dllm_vsr_regularized_capped_repair_gate",
    "status": "passed_regularized_capped_heldout_gate" if passed else "failed_regularized_capped_heldout_gate",
    "stage": "test128_after_valid_screen",
    "gate": gate,
    "best_valid": best_valid,
    "valid_improvement_over_c67": valid_improvement,
    "train_validation_masked_acc": {
        "rows": mask_acc_rows,
        "max_masked_acc": max_masked_acc,
        "parse_warning": None if mask_acc_rows else "No [TEST@step] masked_acc rows found in training log.",
    },
    "test128": test,
    "valid_sweep": valid_sweep["valid128"],
    "full_training_permission": False,
    "next_gate": "If this passes, run C68 midscale ladder. If it fails, audit held-out failure and move to C68B stronger visual/source-pretraining scout before any full training.",
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if not passed:
    raise SystemExit(1)
PY
}

run_train

valid_jsonl="$OUT_DIR/logs/valid_sweep.jsonl"
: > "$valid_jsonl"
while IFS= read -r ckpt; do
  run_eval_cfg "valid128" "$OUT_DIR/configs/eval_valid128_regularized_highrank.yaml" "$ckpt"
  summarize_result "$ROOT_DIR/$OUT_DIR/eval_runs/valid128" "valid128" >> "$valid_jsonl"
done < <(checkpoint_list "$ROOT_DIR/$OUT_DIR/train_runs/train512_regularized_highrank")

"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR/logs/valid_sweep.jsonl" "$ROOT_DIR/$OUT_DIR/valid_sweep_summary.json"
import json
import sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
if not rows:
    raise SystemExit("empty valid sweep")
best = sorted(
    rows,
    key=lambda r: (
        r["per"],
        r["health"]["short_output_rate"],
        abs(r["health"]["mean_hyp_ref_len_ratio"] - 1.0),
    ),
)[0]
payload = {"valid128": rows, "best_valid": best}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

if ! BEST_CKPT="$(screen_valid)"; then
  echo "C68A valid screen failed; test128 not run." | tee -a "$OUT_DIR/logs/valid_screen.status.log"
  exit 1
fi

run_eval_cfg "test128" "$OUT_DIR/configs/eval_test128_regularized_highrank.yaml" "$BEST_CKPT"
test_json="$OUT_DIR/logs/test128_best.json"
summarize_result "$ROOT_DIR/$OUT_DIR/eval_runs/test128" "test128" > "$test_json"
"$PY" - <<'PY' "$ROOT_DIR/$OUT_DIR/test_best_summary.json" "$ROOT_DIR/$test_json"
import json
import sys
from pathlib import Path

payload = {"test128": json.loads(Path(sys.argv[2]).read_text())}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

write_gate
