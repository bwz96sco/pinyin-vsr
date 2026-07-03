#!/usr/bin/env python3
"""Probe USR2 checkpoint import and Chinese-LiPS visual forward pass."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch


BACKBONES: dict[str, dict[str, int | float]] = {
    "base": {
        "idim": 512,
        "adim": 512,
        "aheads": 8,
        "eunits": 2048,
        "elayers": 12,
        "ddim": 512,
        "dheads": 8,
        "dunits": 2048,
        "dlayers": 6,
        "gamma_init": 0.1,
    },
    "baseplus": {
        "idim": 512,
        "adim": 768,
        "aheads": 12,
        "eunits": 3072,
        "elayers": 12,
        "ddim": 768,
        "dheads": 12,
        "dunits": 3072,
        "dlayers": 6,
        "gamma_init": 0.1,
    },
    "large": {
        "idim": 512,
        "adim": 1024,
        "aheads": 16,
        "eunits": 4096,
        "elayers": 24,
        "ddim": 1024,
        "dheads": 16,
        "dunits": 4096,
        "dlayers": 9,
        "gamma_init": 0.1,
    },
    "huge": {
        "idim": 512,
        "adim": 1280,
        "aheads": 16,
        "eunits": 5120,
        "elayers": 32,
        "ddim": 1280,
        "dheads": 16,
        "dunits": 5120,
        "dlayers": 9,
        "gamma_init": 0.1,
    },
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(path: Path) -> dict[str, str]:
    def run_git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=path,
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except Exception:
            return ""

    return {
        "commit": run_git("rev-parse", "HEAD"),
        "status_short": run_git("status", "--short"),
    }


def read_first_sample(manifest_csv: Path) -> dict[str, str]:
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    return row


def load_video(path: Path, max_frames: int = 0) -> torch.Tensor:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != (96, 96):
            gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        arr = (gray.astype(np.float32) / 255.0 - 0.421) / 0.165
        frames.append(arr)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"No frames read from {path}")
    return torch.from_numpy(np.stack(frames, axis=0)).contiguous()


def strip_usr2_key(key: str) -> str:
    prefixes = (
        "model._orig_mod.model.backbone.",
        "model.model.backbone.",
        "model.backbone.",
        "_orig_mod.",
    )
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> dict[str, Any]:
    raw = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)}")

    source: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if torch.is_tensor(value):
            source[strip_usr2_key(key)] = value

    target = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    shape_mismatch: list[dict[str, Any]] = []
    for key, value in source.items():
        if key not in target:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            shape_mismatch.append(
                {
                    "key": key,
                    "source_shape": list(value.shape),
                    "target_shape": list(target[key].shape),
                }
            )
            continue
        matched[key] = value

    missing = sorted(set(target) - set(matched))
    model.load_state_dict(matched, strict=False)
    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "source_tensor_count": len(source),
        "target_tensor_count": len(target),
        "loaded_tensor_count": len(matched),
        "missing_tensor_count": len(missing),
        "unexpected_tensor_count": len(unexpected),
        "shape_mismatch_count": len(shape_mismatch),
        "missing_keys_sample": missing[:40],
        "unexpected_keys_sample": unexpected[:40],
        "shape_mismatch_sample": shape_mismatch[:40],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usr2-root", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="huge")
    parser.add_argument("--device", default="")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    usr2_root = Path(args.usr2_root).expanduser().resolve()
    if str(usr2_root) not in sys.path:
        sys.path.insert(0, str(usr2_root))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # noqa: PLC0415

    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    manifest_csv = Path(args.manifest_csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sample = read_first_sample(manifest_csv)
    video_path = Path(sample["extracted_video_path"]).expanduser().resolve()

    model_args = SimpleNamespace(**BACKBONES[args.backbone], ctc_rel_weight=0.0)
    model = E2E(1049, model_args)
    load_audit = load_checkpoint(model, checkpoint_path)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    video = load_video(video_path, max_frames=args.max_frames).unsqueeze(0).to(device)
    model.eval().to(device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.time()
    with torch.no_grad():
        features = model.encoder(xs_v=video)
    elapsed = time.time() - start

    finite = bool(torch.isfinite(features).all().item())
    probe = {
        "status": "pass" if finite and features.numel() > 0 and load_audit["loaded_tensor_count"] > 0 else "fail",
        "timestamp_unix": time.time(),
        "usr2_root": str(usr2_root),
        "usr2_git_state": git_state(usr2_root),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": load_audit["checkpoint_sha256"],
            "size_bytes": checkpoint_path.stat().st_size,
        },
        "checkpoint_load_audit": load_audit,
        "sample": {
            "sample_id": sample.get("sample_id", ""),
            "split": sample.get("split", ""),
            "video_path": str(video_path),
            "manifest_frame_count": int(sample.get("frame_count") or 0),
            "pinyin_tokens": sample.get("pinyin_tokens", ""),
        },
        "preprocess_contract": "Chinese-LiPS normalized 96x96 processed mouth clip; USR2 visual normalization mean=0.421 std=0.165; no landmark detector.",
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "input_shape": list(video.shape),
        "feature_shape": list(features.shape),
        "feature_dtype": str(features.dtype),
        "feature_finite": finite,
        "feature_mean": float(features.mean().detach().cpu()),
        "feature_std": float(features.std().detach().cpu()),
        "runtime_seconds": elapsed,
        "cuda_peak_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
    }
    (output_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
    if probe["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
