#!/usr/bin/env python3
"""Probe MultiVSR checkpoint import and one-video forward contract."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_finite_ratio(tensor: torch.Tensor) -> float:
    return float(torch.isfinite(tensor).float().mean().detach().cpu())


def strip_module_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        out[key[7:] if key.startswith("module.") else key] = value
    return out


def load_state_audit(model: torch.nn.Module, checkpoint: Path, face_encoder_only: bool = False) -> dict[str, Any]:
    raw = torch.load(checkpoint, map_location="cpu")
    state = raw["state_dict"] if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict) else raw
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)}")
    source = strip_module_state(state)
    if face_encoder_only:
        source = {
            key.replace("face_encoder.", "", 1): value
            for key, value in source.items()
            if key.startswith("face_encoder.")
        }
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
                {"key": key, "source_shape": list(value.shape), "target_shape": list(target[key].shape)}
            )
            continue
        matched[key] = value
    missing = sorted(set(target) - set(matched))
    model.load_state_dict(matched, strict=False)
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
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


def read_first_sample(csv_path: Path, data_root: Path, sample_index: int) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < sample_index:
                continue
            dataset_name, rel_path, frame_count, token_id_text = line.strip().split(",", maxsplit=3)
            return {
                "dataset_name": dataset_name,
                "rel_path": rel_path,
                "sample_id": Path(rel_path).stem,
                "frame_count": int(frame_count),
                "token_count": len([item for item in token_id_text.split() if item]),
                "video_path": str(data_root / dataset_name / rel_path),
            }
    raise IndexError(f"sample_index {sample_index} not found in {csv_path}")


def read_faces(video_path: Path, device: torch.device, max_frames: int) -> torch.Tensor:
    import decord  # type: ignore
    import numpy as np  # type: ignore

    with video_path.open("rb") as handle:
        reader = decord.VideoReader(handle, width=160, height=160)
        frame_count = min(len(reader), max_frames) if max_frames else len(reader)
        if frame_count <= 0:
            raise ValueError(f"No frames in {video_path}")
        frames = reader.get_batch(list(range(frame_count))).asnumpy().astype(np.float32)
    faces = torch.from_numpy(frames).float().to(device).unsqueeze(0)
    faces = faces.div(255.0).permute(0, 4, 1, 2, 3).contiguous()
    crop_x = (faces.size(3) - 96) // 2
    crop_y = (faces.size(4) - 96) // 2
    return faces[:, :, :, crop_x : crop_x + 96, crop_y : crop_y + 96]


def subsequent_mask(size: int, device: torch.device) -> torch.Tensor:
    mask = torch.triu(torch.ones((1, size, size), dtype=torch.uint8, device=device), diagonal=1)
    return mask == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multivsr-root", required=True)
    parser.add_argument("--model-checkpoint", required=True)
    parser.add_argument("--feature-checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=96)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    multivsr_root = Path(args.multivsr_root).resolve()
    sys.path.insert(0, str(multivsr_root))
    from models import build_model, build_visual_encoder  # type: ignore
    from tokenizer import get_tokenizer  # type: ignore

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = build_model().to(device).eval()
    visual_encoder = build_visual_encoder().to(device).eval()
    model_audit = load_state_audit(model, Path(args.model_checkpoint).resolve())
    visual_audit = load_state_audit(visual_encoder, Path(args.feature_checkpoint).resolve(), face_encoder_only=True)

    tokenizer = get_tokenizer(language="zh")
    start_tokens = [tokenizer.sot, tokenizer.language_token, tokenizer.tokenizer.encode("<|transcribe|>")[0]]
    sample = read_first_sample(Path(args.manifest_csv).resolve(), Path(args.data_root).resolve(), args.sample_index)
    faces = read_faces(Path(sample["video_path"]), device, args.max_frames)
    with torch.no_grad():
        feats = visual_encoder(faces)
        src_mask = torch.ones((1, 1, feats.shape[1]), dtype=torch.long, device=device)
        encoder_out, encoded_mask = model.encode(feats, src_mask)
        tgt = torch.tensor([start_tokens], dtype=torch.long, device=device)
        logits = model.decode(encoder_out, encoded_mask, tgt, subsequent_mask(tgt.shape[1], device))

    probe = {
        "status": "pass",
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "multivsr_root": str(multivsr_root),
        "model_checkpoint_load": model_audit,
        "visual_checkpoint_load": visual_audit,
        "sample": sample,
        "input_contract": {
            "reader": "decord.VideoReader(width=160,height=160)",
            "normalization": "float32 / 255.0",
            "layout": "B,C,T,H,W",
            "center_crop": "96x96",
            "max_frames": args.max_frames,
            "tokenizer": "MultiVSR local GPT2 multilingual tokenizer",
            "decoder_start_tokens": start_tokens,
        },
        "faces_shape": list(faces.shape),
        "features_shape": list(feats.shape),
        "encoder_out_shape": list(encoder_out.shape),
        "logits_shape": list(logits.shape),
        "features_finite_ratio": tensor_finite_ratio(feats),
        "encoder_finite_ratio": tensor_finite_ratio(encoder_out),
        "logits_finite_ratio": tensor_finite_ratio(logits),
    }
    if (
        model_audit["missing_tensor_count"]
        or model_audit["unexpected_tensor_count"]
        or model_audit["shape_mismatch_count"]
        or visual_audit["missing_tensor_count"]
        or visual_audit["unexpected_tensor_count"]
        or visual_audit["shape_mismatch_count"]
        or probe["features_finite_ratio"] < 1.0
        or probe["encoder_finite_ratio"] < 1.0
        or probe["logits_finite_ratio"] < 1.0
    ):
        probe["status"] = "fail"

    (output_dir / "import_probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
    if probe["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
