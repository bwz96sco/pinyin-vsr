#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C8_supervised_chinese_vsr_checkpoint_scout}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
MODEL_DIR="${MODEL_DIR:-models/cnvsrc2023}"
REPO_ID="${REPO_ID:-DataOceanAI/CNVSRC2023Baseline}"
FILENAME="${FILENAME:-model_avg_last10_cncvs_4s_30s.pth}"

cd "$ROOT"
mkdir -p "$OUT" "$MODEL_DIR"
date -Iseconds > "$OUT/c8_acquisition_started_at.txt"

"$UV" run --python "$PYTHON_BIN" --with huggingface_hub python - "$REPO_ID" "$FILENAME" "$MODEL_DIR" "$OUT" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


repo_id, filename, model_dir_arg, out_arg = sys.argv[1:5]
model_dir = Path(model_dir_arg)
out_dir = Path(out_arg)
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
if filename not in repo_files:
    raise SystemExit(f"{filename} not found in {repo_id}; files={repo_files}")

cache_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
dst_path = model_dir / filename
if not dst_path.exists() or dst_path.stat().st_size != cache_path.stat().st_size:
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    shutil.copy2(cache_path, tmp_path)
    os.replace(tmp_path, dst_path)

summary = {
    "run_id": "C8_supervised_chinese_vsr_checkpoint_scout",
    "status": "passed" if dst_path.exists() else "failed",
    "repo_id": repo_id,
    "repo_files": repo_files,
    "selected_filename": filename,
    "cache_path": str(cache_path),
    "model_path": str(dst_path),
    "model_bytes": dst_path.stat().st_size,
    "model_sha256": sha256_file(dst_path),
    "source_evidence": [
        "runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C8_supervised_chinese_vsr_checkpoint_scout/fetch_hf_cnvsrc2023baseline.json",
        "runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C8_supervised_chinese_vsr_checkpoint_scout/fetch_github_cnvsrc2023baseline.json",
    ],
}
(out_dir / "cnvsrc_checkpoint_acquisition_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
(out_dir / "cnvsrc_checkpoint_sha256.txt").write_text(
    f"{summary['model_sha256']}  {dst_path}\n",
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
raise SystemExit(0 if summary["status"] == "passed" else 1)
PY

date -Iseconds > "$OUT/c8_acquisition_finished_at.txt"
