#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C5S_emvsr_mavhubert_acquisition}"
REPO_URL="https://github.com/JeongHun0716/e-mvsr.git"
MODEL_URL="https://www.dropbox.com/scl/fo/pv9ldbregra0okmykfu3f/AP53yir_loStodqzl6UD0a0?rlkey=3iifzcqfohe6hrekkfvus0bgc&st=dfcfg97l&dl=1"
WORKTREE="code/worktrees/e-mvsr"
MODEL_DIR="models/emvsr"
ZIP_PATH="$MODEL_DIR/mavhubert_dropbox_folder.zip"
MODEL_PATH="$MODEL_DIR/mavhubert.pt"
PY_RUN="${PY_RUN:-uv run python}"

mkdir -p "$OUT" "$MODEL_DIR" code/worktrees

if [[ ! -d "$WORKTREE/.git" ]]; then
  git clone "$REPO_URL" "$WORKTREE"
fi

git -C "$WORKTREE" rev-parse HEAD > "$OUT/e_mvsr_commit.txt"
git -C "$WORKTREE" status --short > "$OUT/e_mvsr_status.txt"

if [[ ! -f "$MODEL_PATH" ]]; then
  PYTHONUNBUFFERED=1 $PY_RUN - "$MODEL_URL" "$ZIP_PATH" "$MODEL_PATH" "$OUT" <<'PY'
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

url = sys.argv[1]
zip_path = Path(sys.argv[2])
model_path = Path(sys.argv[3])
out_dir = Path(sys.argv[4])
tmp_extract = out_dir / "extract_tmp"

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

if not zip_path.exists():
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response, zip_path.open("wb") as handle:
        total = int(response.headers.get("content-length") or 0)
        downloaded = 0
        last_report = time.time()
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_report >= 10:
                pct = (downloaded / total * 100) if total else 0.0
                print(json.dumps({"downloaded": downloaded, "total": total, "pct": round(pct, 2)}), flush=True)
                last_report = now

zip_sha = sha256_file(zip_path)
members = []
with zipfile.ZipFile(zip_path) as archive:
    members = archive.namelist()
    candidates = [name for name in members if name.endswith("mavhubert.pt")]
    if not candidates:
        raise SystemExit(f"mavhubert.pt not found in zip; first members={members[:20]}")
    tmp_extract.mkdir(parents=True, exist_ok=True)
    archive.extract(candidates[0], tmp_extract)
    extracted = tmp_extract / candidates[0]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    extracted.replace(model_path)

summary = {
    "model_url": url,
    "zip_path": str(zip_path),
    "zip_bytes": zip_path.stat().st_size,
    "zip_sha256": zip_sha,
    "zip_member_count": len(members),
    "model_path": str(model_path),
    "model_bytes": model_path.stat().st_size,
    "model_sha256": sha256_file(model_path),
}
(out_dir / "download_extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY
fi

PYTHONUNBUFFERED=1 $PY_RUN - "$WORKTREE" "$MODEL_PATH" "$OUT" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

worktree = Path(sys.argv[1])
model_path = Path(sys.argv[2])
out_dir = Path(sys.argv[3])

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

summary = {
    "run_id": "C5S_emvsr_mavhubert_acquisition",
    "status": "passed" if model_path.exists() else "failed",
    "repo_url": "https://github.com/JeongHun0716/e-mvsr.git",
    "repo_commit": subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip(),
    "model_path": str(model_path),
    "model_exists": model_path.exists(),
    "model_bytes": model_path.stat().st_size if model_path.exists() else 0,
    "model_sha256": sha256_file(model_path) if model_path.exists() else "",
    "source_model": "mavhubert.pt",
    "source_training_hours": 5512,
    "source_languages": ["En", "Es", "It", "Fr", "Pt", "De", "Ru", "Ar", "El"],
    "source_page": "https://github.com/JeongHun0716/e-mvsr",
}
(out_dir / "acquisition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
raise SystemExit(0 if summary["status"] == "passed" else 1)
PY
