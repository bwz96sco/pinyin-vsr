#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C21_cnvsrc_finetuned_checkpoint_acquisition_probe}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2023-pinyin}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
MODEL_DIR="${MODEL_DIR:-models/cnvsrc2023}"
REPO_ID="${REPO_ID:-DataOceanAI/CNVSRC2023Baseline}"
FILENAMES="${FILENAMES:-model_avg_last5_cncvs_cnvsrc-single.pth model_avg_last5_cncvs_cnvsrc-multi.pth}"
MANIFEST_ROOT="${MANIFEST_ROOT:-runs/experiments/packs/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest}"
DATA_ROOT="$MANIFEST_ROOT/cnvsrc_data"
TRAIN_CSV="$DATA_ROOT/chinese_lips_pinyin/train.csv"
VALID_CSV="$DATA_ROOT/chinese_lips_pinyin/valid.csv"
TEST_CSV="$DATA_ROOT/chinese_lips_pinyin/test.csv"
UNITS="$MANIFEST_ROOT/tokenizer/pinyin_units.txt"
REFS="$MANIFEST_ROOT/pinyin_refs.csv"

cd "$ROOT"
mkdir -p "$OUT" "$MODEL_DIR"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$DATA_ROOT" "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV" "$UNITS" "$REFS"; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with huggingface_hub --with pyyaml --with opencv-python-headless --with numpy --with torch --with torchvision)

{
  printf "run_id=C21_cnvsrc_finetuned_checkpoint_acquisition_probe\n"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "repo_id=%s\n" "$REPO_ID"
  printf "filenames=%s\n" "$FILENAMES"
  printf "manifest_root=%s\n" "$MANIFEST_ROOT"
  wc -l "$TRAIN_CSV" "$VALID_CSV" "$TEST_CSV"
} | tee "$OUT/preflight.log"

"${UV_RUN[@]}" python - "$REPO_ID" "$MODEL_DIR" "$OUT" $FILENAMES <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

repo_id = sys.argv[1]
model_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
filenames = sys.argv[4:]
model_dir.mkdir(parents=True, exist_ok=True)
out_dir.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


api = HfApi()
repo_files = api.list_repo_files(repo_id)
items = []
for filename in filenames:
    item = {"filename": filename, "exists_in_repo": filename in repo_files}
    if not item["exists_in_repo"]:
        items.append(item)
        continue
    cache_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    dst_path = model_dir / filename
    if not dst_path.exists() or dst_path.stat().st_size != cache_path.stat().st_size:
        tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
        shutil.copy2(cache_path, tmp_path)
        os.replace(tmp_path, dst_path)
    item.update(
        {
            "status": "downloaded" if dst_path.exists() else "missing",
            "cache_path": str(cache_path),
            "model_path": str(dst_path),
            "model_bytes": dst_path.stat().st_size,
            "model_sha256": sha256_file(dst_path),
        }
    )
    items.append(item)

summary = {
    "run_id": "C21_cnvsrc_finetuned_checkpoint_acquisition_probe",
    "repo_id": repo_id,
    "repo_files": repo_files,
    "items": items,
    "all_downloaded": all(item.get("status") == "downloaded" for item in items),
}
(out_dir / "checkpoint_acquisition_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
(out_dir / "checkpoint_sha256.txt").write_text(
    "".join(
        f"{item.get('model_sha256', '')}  {item.get('model_path', item['filename'])}\n"
        for item in items
    ),
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
if not summary["all_downloaded"]:
    raise SystemExit(2)
PY

for filename in $FILENAMES; do
  checkpoint="$MODEL_DIR/$filename"
  name="${filename%.pth}"
  probe_dir="$OUT/probe_${name}"
  mkdir -p "$probe_dir"
  PYTHONUNBUFFERED=1 "${UV_RUN[@]}" python code/pinyin-vsr/scripts/train_cnvsrc_pinyin.py \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$checkpoint" \
    --units-path "$UNITS" \
    --data-root "$DATA_ROOT" \
    --train-csv "$TRAIN_CSV" \
    --valid-csv "$VALID_CSV" \
    --test-csv "$TEST_CSV" \
    --refs-csv "$REFS" \
    --output-dir "$probe_dir" \
    --device cuda \
    --seed 20260625 \
    --batch-size 1 \
    --eval-batch-size 1 \
    --max-train-samples 1 \
    --max-valid-samples 1 \
    --max-test-samples 1 \
    --max-frames 220 \
    --frame-size 88 \
    --video-reader opencv \
    --mtlalpha 1.0 \
    --probe-only \
    2>&1 | tee "$probe_dir/probe.log"
done

"${UV_RUN[@]}" python - "$OUT" $FILENAMES <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
filenames = sys.argv[2:]
acq = json.loads((out / "checkpoint_acquisition_summary.json").read_text(encoding="utf-8"))
items = []
for filename in filenames:
    name = filename[:-4] if filename.endswith(".pth") else filename
    probe_dir = out / f"probe_{name}"
    probe_path = probe_dir / "probe.json"
    audit_path = probe_dir / "checkpoint_load_audit.json"
    item = {"filename": filename, "probe_path": str(probe_path), "audit_path": str(audit_path)}
    if probe_path.exists():
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        item.update(
            {
                "probe_status": probe.get("status"),
                "loss": probe.get("loss"),
                "trainable_parameter_count": probe.get("trainable_parameter_count"),
                "batch_shape": probe.get("batch_shape"),
            }
        )
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        item.update(
            {
                "loaded_tensors": audit.get("loaded_tensors"),
                "shape_mismatch_count": audit.get("shape_mismatch_count"),
                "missing_after_load": audit.get("missing_after_load_count"),
                "unexpected_after_load": audit.get("unexpected_after_load_count"),
                "checkpoint_sha256": audit.get("checkpoint_sha256"),
            }
        )
    item["pass"] = item.get("probe_status") == "pass" and item.get("shape_mismatch_count") is not None
    items.append(item)
summary = {
    "run_id": "C21_cnvsrc_finetuned_checkpoint_acquisition_probe",
    "acquisition_pass": bool(acq.get("all_downloaded")),
    "items": items,
    "pass": bool(acq.get("all_downloaded")) and all(item.get("pass") for item in items),
}
summary["status"] = "passed" if summary["pass"] else "failed"
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
