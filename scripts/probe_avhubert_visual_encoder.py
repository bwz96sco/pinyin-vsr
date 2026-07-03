#!/usr/bin/env python3
"""Probe AV-HuBERT video-only feature extraction on one Chinese-LiPS clip."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_avhubert_pinyin_ctc import (  # noqa: E402
    load_avhubert_model,
    load_video,
    make_padding_mask,
    sha256_file,
)


def pick_manifest_row(manifest_csv: Path, sample_id: str) -> dict[str, str]:
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"Empty manifest: {manifest_csv}")
    if sample_id:
        for row in rows:
            if row.get("sample_id") == sample_id:
                return row
        raise SystemExit(f"Sample id not found in manifest: {sample_id}")
    for row in rows:
        if row.get("status", "ok") == "ok":
            return row
    return rows[0]


def resolve_video_path(args: argparse.Namespace, row: dict[str, str]) -> Path:
    if args.video_path:
        return Path(args.video_path).expanduser().resolve()
    extracted = row.get("extracted_video_path", "")
    if extracted and Path(extracted).exists():
        return Path(extracted)
    if args.data_root:
        data_root = Path(args.data_root).expanduser().resolve()
        return data_root / row["cnvsrc_dataset"] / row["cnvsrc_rel_path"]
    manifest_root = Path(args.manifest_csv).expanduser().resolve().parent
    return manifest_root / "cnvsrc_data" / row["cnvsrc_dataset"] / row["cnvsrc_rel_path"]


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_csv = Path(args.manifest_csv).expanduser().resolve()
    row = pick_manifest_row(manifest_csv, args.sample_id)
    video_path = resolve_video_path(args, row)
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    started = time.time()
    encoder, load_audit = load_avhubert_model(
        Path(args.avhubert_root).expanduser().resolve(),
        Path(args.checkpoint_path).expanduser().resolve(),
        Path(args.fairseq_task_data_dir).expanduser().resolve() if args.fairseq_task_data_dir else output_dir / "fairseq_dummy_task",
    )
    encoder.to(device)
    encoder.eval()

    video = load_video(video_path, args.max_frames, args.frame_size).unsqueeze(0).to(device)
    lengths = torch.tensor([video.shape[1]], dtype=torch.long, device=device)
    video_bcthw = video.transpose(1, 2).contiguous()
    padding_mask = make_padding_mask(lengths, video.shape[1])
    with torch.no_grad():
        features, feature_padding_mask = encoder.extract_finetune(
            {"audio": None, "video": video_bcthw},
            padding_mask=padding_mask,
            mask=False,
        )
    finite = torch.isfinite(features)
    feature_lengths = (
        (~feature_padding_mask).sum(dim=1).detach().cpu().tolist()
        if feature_padding_mask is not None
        else [features.shape[1]]
    )
    probe = {
        "status": "pass" if bool(finite.all().item()) and features.ndim == 3 and features.shape[1] > 0 and features.shape[2] > 0 else "fail",
        "sample_id": row.get("sample_id", ""),
        "split": row.get("split", ""),
        "video_path": str(video_path),
        "video_sha256": sha256_file(video_path),
        "checkpoint_path": args.checkpoint_path,
        "checkpoint_sha256": load_audit.get("checkpoint_sha256"),
        "input_shape_b_t_c_h_w": list(video.shape),
        "feature_shape_b_t_d": list(features.shape),
        "feature_lengths": feature_lengths,
        "feature_finite_ratio": float(finite.float().mean().detach().cpu()),
        "feature_mean": float(features.float().mean().detach().cpu()),
        "feature_std": float(features.float().std().detach().cpu()),
        "feature_min": float(features.float().min().detach().cpu()),
        "feature_max": float(features.float().max().detach().cpu()),
        "elapsed_sec": time.time() - started,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "load_audit": load_audit,
        "args": vars(args),
    }
    (output_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
    if probe["status"] != "pass":
        raise SystemExit(2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--avhubert-root", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-id", default="")
    parser.add_argument("--video-path", default="")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--fairseq-task-data-dir", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--video-reader", choices=("opencv",), default="opencv")
    parser.add_argument("--max-frames", type=int, default=160)
    parser.add_argument("--frame-size", type=int, default=88)
    return parser.parse_args()


if __name__ == "__main__":
    main()
