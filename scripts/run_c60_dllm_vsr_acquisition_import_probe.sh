#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C60_dllm_vsr_acquisition_import_probe}"
ROOT_DIR="${ROOT_DIR:-$(pwd)}"
REPO_DIR="${DLLM_VSR_REPO_DIR:-external/dllm-vsr}"
HF_DIR="${DLLM_VSR_HF_DIR:-models/dllm-vsr}"
USR2_CKPT="${USR2_CKPT:-models/usr2/usr2_huge_ssl.pth}"
UV_BIN="${UV_BIN:-}"

if [[ -z "$UV_BIN" ]]; then
  if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    UV_BIN="$HOME/.local/bin/uv"
  else
    UV_BIN=""
  fi
fi

mkdir -p "$OUT_DIR" "$REPO_DIR" "$HF_DIR"

{
  echo "run_id: C60_dllm_vsr_acquisition_import_probe"
  echo "started_at: $(date -Is)"
  echo "root_dir: $ROOT_DIR"
  echo "repo_dir: $REPO_DIR"
  echo "hf_dir: $HF_DIR"
  echo "usr2_ckpt: $USR2_CKPT"
  echo "uv_bin: ${UV_BIN:-missing}"
} > "$OUT_DIR/run_env.txt"

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader > "$OUT_DIR/gpu_before.csv" || true

if [[ -d "$REPO_DIR/.git" ]]; then
  git -C "$REPO_DIR" fetch --depth 1 origin main
  git -C "$REPO_DIR" checkout main
  git -C "$REPO_DIR" pull --ff-only
else
  rm -rf "$REPO_DIR"
  GIT_TERMINAL_PROMPT=0 git clone --depth 1 https://github.com/JeongHun0716/dllm-vsr.git "$REPO_DIR"
fi

git -C "$REPO_DIR" rev-parse HEAD > "$OUT_DIR/dllm_vsr_commit.txt"

PY_SCRIPT="$OUT_DIR/c60_probe.py"
cat > "$PY_SCRIPT" <<'PY'
from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import subprocess
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

try:
    from safetensors import safe_open
except Exception as exc:  # pragma: no cover - probe records dependency state
    safe_open = None
    SAFE_TENSORS_IMPORT_ERROR = repr(exc)
else:
    SAFE_TENSORS_IMPORT_ERROR = ""


root = Path(os.environ["ROOT_DIR"])
out_dir = Path(os.environ["OUT_DIR"])
hf_dir = Path(os.environ["HF_DIR"])
repo_dir = Path(os.environ["REPO_DIR"])
usr2_ckpt = Path(os.environ["USR2_CKPT"])

api = HfApi()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sibling_record(sib):
    return {
        "rfilename": getattr(sib, "rfilename", None),
        "size": getattr(sib, "size", None),
        "blob_id": getattr(sib, "blob_id", None),
        "lfs": getattr(sib, "lfs", None),
    }


def run(cmd: list[str]) -> dict:
    try:
        cp = subprocess.run(cmd, text=True, capture_output=True, check=False)
    except Exception as exc:
        return {"cmd": cmd, "ok": False, "error": repr(exc)}
    return {
        "cmd": cmd,
        "ok": cp.returncode == 0,
        "returncode": cp.returncode,
        "stdout": cp.stdout.strip()[-4000:],
        "stderr": cp.stderr.strip()[-4000:],
    }


repo_id = "jh-y/dllm-vsr"
dream_id = "Dream-org/Dream-v0-Instruct-7B"

info = api.model_info(repo_id, files_metadata=True)
files = [sibling_record(s) for s in getattr(info, "siblings", [])]
(out_dir / "hf_jh_y_dllm_vsr_files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")

download_path = snapshot_download(
    repo_id=repo_id,
    local_dir=str(hf_dir),
    local_dir_use_symlinks=False,
    allow_patterns=[
        "README.md",
        "usr2/dream_stage2/*",
        "usr2/len_pred/*",
    ],
    max_workers=4,
)

downloaded = []
for path in sorted(hf_dir.rglob("*")):
    if path.is_file():
        downloaded.append({
            "path": str(path),
            "relative_path": str(path.relative_to(hf_dir)),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
(out_dir / "downloaded_files.json").write_text(json.dumps(downloaded, indent=2), encoding="utf-8")

tensor_probe = {
    "safetensors_available": safe_open is not None,
    "safetensors_import_error": SAFE_TENSORS_IMPORT_ERROR,
    "files": [],
}
if safe_open is not None:
    for path in sorted(hf_dir.rglob("*.safetensors")):
        entry = {"path": str(path), "keys": [], "num_tensors": None, "error": ""}
        try:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                keys = list(f.keys())
                entry["num_tensors"] = len(keys)
                entry["keys"] = keys[:20]
        except Exception as exc:
            entry["error"] = repr(exc)
        tensor_probe["files"].append(entry)
(out_dir / "safetensors_probe.json").write_text(json.dumps(tensor_probe, indent=2), encoding="utf-8")

dream_access = {"repo_id": dream_id, "ok": False, "file_count": 0, "error": ""}
try:
    dream_files = api.list_repo_files(dream_id)
    dream_access.update({"ok": True, "file_count": len(dream_files), "sample_files": dream_files[:50]})
except Exception as exc:
    dream_access["error"] = repr(exc)
(out_dir / "dream_access.json").write_text(json.dumps(dream_access, indent=2), encoding="utf-8")

repo_probe = {
    "repo_dir": str(repo_dir),
    "exists": repo_dir.exists(),
    "has_training_dir": (repo_dir / "training").exists(),
    "has_models_dir": (repo_dir / "models").exists(),
    "has_lrs3_configs": (repo_dir / "configs" / "lrs3").exists(),
    "requirements_exists": (repo_dir / "requirements.txt").exists(),
    "readme_exists": (repo_dir / "README.md").exists(),
}
(out_dir / "repo_probe.json").write_text(json.dumps(repo_probe, indent=2), encoding="utf-8")

gpu_after = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"])

summary = {
    "run_id": "C60_dllm_vsr_acquisition_import_probe",
    "status": "passed_acquisition_probe" if (
        repo_probe["exists"]
        and len(downloaded) >= 3
        and usr2_ckpt.exists()
        and dream_access["ok"]
    ) else "completed_with_gaps",
    "python": platform.python_version(),
    "snapshot_download_signature": str(inspect.signature(snapshot_download)),
    "dllm_repo_commit": (out_dir / "dllm_vsr_commit.txt").read_text().strip() if (out_dir / "dllm_vsr_commit.txt").exists() else "",
    "dllm_hf_repo": repo_id,
    "downloaded_file_count": len(downloaded),
    "downloaded_total_bytes": sum(d["size"] for d in downloaded),
    "usr2_ckpt": str(usr2_ckpt),
    "usr2_ckpt_exists": usr2_ckpt.exists(),
    "usr2_ckpt_size": usr2_ckpt.stat().st_size if usr2_ckpt.exists() else None,
    "dream_access": dream_access,
    "repo_probe": repo_probe,
    "safetensors_probe": tensor_probe,
    "gpu_after": gpu_after,
    "full_training_permission": False,
    "next_gate": "C61 DLLM-VSR pinyin trainfit design only if this probe has no dependency/memory blocker.",
}
(out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

export ROOT_DIR OUT_DIR HF_DIR REPO_DIR USR2_CKPT
if [[ -n "$UV_BIN" ]]; then
  "$UV_BIN" run --with huggingface_hub --with safetensors python "$PY_SCRIPT" | tee "$OUT_DIR/probe_stdout.json"
else
  python3 "$PY_SCRIPT" | tee "$OUT_DIR/probe_stdout.json"
fi

nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader > "$OUT_DIR/gpu_after.csv" || true
date -Is > "$OUT_DIR/finished_at.txt"
