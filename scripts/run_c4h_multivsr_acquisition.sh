#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
cd "$ROOT"

RUN="runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C4h_multivsr_checkpoint_acquisition"
MODEL_DIR="models/multivsr"
REPO_DIR="code/worktrees/multivsr"

FEATURE_URL="https://www.robots.ox.ac.uk/~vgg/research/vtp-for-lip-reading/checkpoints/extended_train_data/feature_extractor.pth"
MODEL_URL="https://www.robots.ox.ac.uk/~vgg/research/multivsr/model.pth"
REPO_URL="https://github.com/Sindhu-Hegde/multivsr.git"

mkdir -p "$RUN" "$MODEL_DIR" "$(dirname "$REPO_DIR")"

if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone --depth 1 "$REPO_URL" "$REPO_DIR"
else
  git -C "$REPO_DIR" rev-parse HEAD >/dev/null
fi

download_one() {
  local url="$1"
  local dst="$2"
  if [[ ! -s "$dst" ]]; then
    wget -O "$dst.tmp" "$url"
    mv "$dst.tmp" "$dst"
  fi
}

download_one "$FEATURE_URL" "$MODEL_DIR/feature_extractor.pth"
download_one "$MODEL_URL" "$MODEL_DIR/model.pth"

sha256sum "$MODEL_DIR/feature_extractor.pth" "$MODEL_DIR/model.pth" > "$RUN/sha256.txt"
cat > "$RUN/sources.txt" <<EOF
repo=$REPO_URL
feature_extractor=$FEATURE_URL
lipreading_transformer=$MODEL_URL
source_evidence=runs/experiments/packs/pinyin-vsr-strong-frontend-acquisition-adaptation/C10_checkpoint_scout/multivsr_github.md
EOF

cat > "$RUN/acquisition_summary.json" <<EOF
{
  "run_id": "C4h_multivsr_checkpoint_acquisition",
  "status": "downloaded",
  "repo_dir": "$REPO_DIR",
  "model_dir": "$MODEL_DIR",
  "feature_extractor": "$MODEL_DIR/feature_extractor.pth",
  "lipreading_transformer": "$MODEL_DIR/model.pth",
  "source_evidence": "runs/experiments/packs/pinyin-vsr-strong-frontend-acquisition-adaptation/C10_checkpoint_scout/multivsr_github.md",
  "sha256_file": "$RUN/sha256.txt"
}
EOF

cat "$RUN/acquisition_summary.json"
