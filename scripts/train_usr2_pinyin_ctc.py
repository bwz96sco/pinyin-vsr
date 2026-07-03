#!/usr/bin/env python3
"""Train/evaluate USR2 visual features with a pinyin CTC head."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


DATASET_NAME = "chinese_lips_pinyin"
BACKBONES: dict[str, dict[str, int | float]] = {
    "base": dict(idim=512, adim=512, aheads=8, eunits=2048, elayers=12, ddim=512, dheads=8, dunits=2048, dlayers=6, gamma_init=0.1),
    "baseplus": dict(idim=512, adim=768, aheads=12, eunits=3072, elayers=12, ddim=768, dheads=12, dunits=3072, dlayers=6, gamma_init=0.1),
    "large": dict(idim=512, adim=1024, aheads=16, eunits=4096, elayers=24, ddim=1024, dheads=16, dunits=4096, dlayers=9, gamma_init=0.1),
    "huge": dict(idim=512, adim=1280, aheads=16, eunits=5120, elayers=32, ddim=1280, dheads=16, dunits=5120, dlayers=9, gamma_init=0.1),
}


@dataclass
class CsvSample:
    sample_id: str
    dataset_name: str
    rel_path: str
    video_path: str
    frame_count: int
    token_ids: list[int]
    reference_pinyin: str


def sha256_file(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(repo_root: Path) -> dict[str, str]:
    def run_git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=repo_root,
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except Exception:
            return ""

    return {"commit": run_git("rev-parse", "HEAD"), "status_short": run_git("status", "--short")}


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_tok in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_tok in enumerate(hyp, start=1):
            cost = 0 if ref_tok == hyp_tok else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def load_units(units_path: Path) -> tuple[list[str], dict[int, str]]:
    token_by_id: dict[int, str] = {}
    with units_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            token, idx = line.rstrip("\n").rsplit(maxsplit=1)
            token_by_id[int(idx)] = token
    token_list = ["<blank>"] + [token_by_id[idx] for idx in sorted(token_by_id)] + ["<eos>"]
    return token_list, {idx: token for idx, token in enumerate(token_list)}


def read_refs(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["sample_id"]: row["reference_pinyin"] for row in csv.DictReader(handle)}


def read_cnvsrc_csv(path: Path, data_root: Path, refs: dict[str, str], limit: int = 0) -> list[CsvSample]:
    samples: list[CsvSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            dataset_name, rel_path, frame_count, token_id_text = line.split(",", maxsplit=3)
            sample_id = Path(rel_path).stem
            samples.append(
                CsvSample(
                    sample_id=sample_id,
                    dataset_name=dataset_name,
                    rel_path=rel_path,
                    video_path=str(data_root / dataset_name / rel_path),
                    frame_count=int(frame_count),
                    token_ids=[int(item) for item in token_id_text.split() if item],
                    reference_pinyin=refs.get(sample_id, ""),
                )
            )
            if limit and len(samples) >= limit:
                break
    return samples


def load_video(path: Path, max_frames: int) -> torch.Tensor:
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
    for prefix in ("model._orig_mod.model.backbone.", "model.model.backbone.", "model.backbone.", "_orig_mod."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_matching_state(model: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    raw = torch.load(checkpoint, map_location="cpu")
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)}")
    source = {strip_usr2_key(key): value for key, value in raw.items() if torch.is_tensor(value)}
    target = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    shape_mismatch: list[dict[str, object]] = []
    for key, value in source.items():
        if key not in target:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            shape_mismatch.append({"key": key, "source_shape": list(value.shape), "target_shape": list(target[key].shape)})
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


def load_usr2_encoder(usr2_root: Path, checkpoint: Path, backbone: str) -> tuple[nn.Module, dict[str, Any]]:
    if str(usr2_root) not in sys.path:
        sys.path.insert(0, str(usr2_root))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # noqa: PLC0415

    model_args = SimpleNamespace(**BACKBONES[backbone], ctc_rel_weight=1.0)
    model = E2E(1049, model_args)
    audit = load_matching_state(model, checkpoint)
    encoder = model.encoder
    encoder.eval()
    return encoder, {
        "usr2_root": str(usr2_root),
        "usr2_git_state": git_state(usr2_root),
        "backbone": backbone,
        "feature_dim": int(BACKBONES[backbone]["adim"]),
        "checkpoint_load": audit,
    }


def cache_path(cache_dir: Path, sample: CsvSample) -> Path:
    return cache_dir / f"{sample.sample_id}.pt"


def build_feature_cache(
    samples: list[CsvSample],
    cache_dir: Path,
    encoder: nn.Module,
    device: torch.device,
    max_frames: int,
    force: bool,
) -> list[dict[str, object]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    seen: dict[str, CsvSample] = {}
    for sample in samples:
        seen.setdefault(sample.sample_id, sample)
    with torch.no_grad():
        for sample in seen.values():
            path = cache_path(cache_dir, sample)
            if not path.exists() or force:
                video = load_video(Path(sample.video_path), max_frames=max_frames).unsqueeze(0).to(device)
                features = encoder(xs_v=video).squeeze(0).detach().cpu().float()
                torch.save(features, path)
            else:
                features = torch.load(path, map_location="cpu")
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "cache_path": str(path),
                    "feature_shape": list(features.shape),
                    "feature_finite": bool(torch.isfinite(features).all().item()),
                    "video_path": sample.video_path,
                }
            )
    return rows


class FeatureDataset(Dataset):
    def __init__(self, samples: list[CsvSample], feature_cache_dir: Path) -> None:
        self.samples = samples
        self.feature_cache_dir = feature_cache_dir

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        features = torch.load(cache_path(self.feature_cache_dir, sample), map_location="cpu").float()
        return {"sample": sample, "features": features, "target": torch.tensor(sample.token_ids, dtype=torch.long)}


def collate_features(batch: list[dict[str, object]]) -> dict[str, object]:
    features = [item["features"] for item in batch]
    targets = [item["target"] for item in batch]
    return {
        "samples": [item["sample"] for item in batch],
        "features": pad_sequence(features, batch_first=True),
        "feature_lengths": torch.tensor([item.shape[0] for item in features], dtype=torch.long),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-1),
        "target_lengths": torch.tensor([item.shape[0] for item in targets], dtype=torch.long),
    }


class RawVideoDataset(Dataset):
    def __init__(self, samples: list[CsvSample], max_frames: int) -> None:
        self.samples = samples
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        video = load_video(Path(sample.video_path), max_frames=self.max_frames)
        return {"sample": sample, "video": video, "target": torch.tensor(sample.token_ids, dtype=torch.long)}


def collate_videos(batch: list[dict[str, object]]) -> dict[str, object]:
    videos = [item["video"] for item in batch]
    targets = [item["target"] for item in batch]
    return {
        "samples": [item["sample"] for item in batch],
        "videos": pad_sequence(videos, batch_first=True),
        "feature_lengths": torch.tensor([item.shape[0] for item in videos], dtype=torch.long),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-1),
        "target_lengths": torch.tensor([item.shape[0] for item in targets], dtype=torch.long),
    }


class BiGRUHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, vocab_size: int, dropout: float, num_layers: int = 2) -> None:
        super().__init__()
        if hidden_dim % 2:
            raise ValueError("--head-hidden-dim must be even")
        self.norm = nn.LayerNorm(input_dim)
        self.rnn = nn.GRU(
            input_dim,
            hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.norm(features)
        x, _ = self.rnn(x)
        return self.out(self.dropout(x))


def build_head(head_type: str, input_dim: int, hidden_dim: int, vocab_size: int, dropout: float, blank_bias: float) -> nn.Module:
    if head_type == "linear":
        head: nn.Module = nn.Linear(input_dim, vocab_size)
    elif head_type == "mlp":
        head = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, vocab_size))
    elif head_type == "bigru":
        head = BiGRUHead(input_dim, hidden_dim, vocab_size, dropout)
    else:
        raise ValueError(f"Unsupported head type: {head_type}")
    last_linear = next((module for module in reversed(list(head.modules())) if isinstance(module, nn.Linear)), None)
    if blank_bias and last_linear is not None and last_linear.bias is not None:
        nn.init.zeros_(last_linear.bias)
        with torch.no_grad():
            last_linear.bias[0] = blank_bias
    return head


class FeatureCTC(nn.Module):
    def __init__(self, input_dim: int, vocab_size: int, head_type: str, hidden_dim: int, dropout: float, blank_bias: float) -> None:
        super().__init__()
        self.ctc_head = build_head(head_type, input_dim, hidden_dim, vocab_size, dropout, blank_bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.ctc_head(features)


class OnlineUSR2CTC(nn.Module):
    def __init__(self, encoder: nn.Module, input_dim: int, vocab_size: int, head_type: str, hidden_dim: int, dropout: float, blank_bias: float) -> None:
        super().__init__()
        self.encoder = encoder
        self.ctc_head = build_head(head_type, input_dim, hidden_dim, vocab_size, dropout, blank_bias)

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        features = self.encoder(xs_v=videos)
        return self.ctc_head(features)


def configure_encoder_trainability(encoder: nn.Module, trainable_layers: int, train_after_norm: bool) -> dict[str, object]:
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    selected_prefixes: list[str] = []
    if trainable_layers > 0 and hasattr(encoder, "encoders"):
        total_layers = len(encoder.encoders)
        start = max(0, total_layers - trainable_layers)
        for layer_idx in range(start, total_layers):
            layer = encoder.encoders[layer_idx]
            layer.train()
            prefix = f"encoders.{layer_idx}."
            selected_prefixes.append(prefix)
            for param in layer.parameters():
                param.requires_grad = True
    if train_after_norm and hasattr(encoder, "after_norm"):
        encoder.after_norm.train()
        selected_prefixes.append("after_norm.")
        for param in encoder.after_norm.parameters():
            param.requires_grad = True
    trainable_names = [name for name, param in encoder.named_parameters() if param.requires_grad]
    return {
        "trainable_encoder_layers": trainable_layers,
        "train_after_norm": train_after_norm,
        "selected_prefixes": selected_prefixes,
        "trainable_encoder_parameter_count": sum(param.numel() for param in encoder.parameters() if param.requires_grad),
        "trainable_encoder_names_sample": trainable_names[:80],
    }


def set_encoder_train_mode(encoder: nn.Module, trainable_layers: int, train_after_norm: bool) -> None:
    encoder.eval()
    if trainable_layers > 0 and hasattr(encoder, "encoders"):
        total_layers = len(encoder.encoders)
        start = max(0, total_layers - trainable_layers)
        for layer_idx in range(start, total_layers):
            encoder.encoders[layer_idx].train()
    if train_after_norm and hasattr(encoder, "after_norm"):
        encoder.after_norm.train()


def flatten_targets(targets: torch.Tensor) -> torch.Tensor:
    return torch.cat([row[row >= 0] for row in targets], dim=0)


def collapse_ctc(ids: list[int], blank_id: int = 0) -> list[int]:
    out: list[int] = []
    last = None
    for idx in ids:
        if idx != blank_id and idx != last:
            out.append(idx)
        last = idx
    return out


def ids_to_pinyin(ids: list[int], id_to_token: dict[int, str], eos_id: int) -> list[str]:
    return [id_to_token[idx] for idx in ids if idx not in (0, eos_id) and idx in id_to_token]


def finite_float(value: object) -> float | None:
    return float(value) if value is not None else None


def batch_inputs(batch: dict[str, object], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if "features" in batch:
        return batch["features"].to(device), batch["feature_lengths"].to(device)
    return batch["videos"].to(device), batch["feature_lengths"].to(device)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    id_to_token: dict[int, str],
    eos_id: int,
    max_batches: int = 0,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    model.eval()
    rows: list[dict[str, object]] = []
    total_edits = 0
    total_ref = 0
    exact = 0
    short_hyp = 0
    blank_hyp = 0
    blank_argmax = 0
    argmax_total = 0
    ref_lengths: list[int] = []
    hyp_lengths: list[int] = []
    top_tokens: Counter[int] = Counter()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            model_input, lengths = batch_inputs(batch, device)
            logits = model(model_input)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            for sample, seq, feat_len in zip(batch["samples"], pred_ids, lengths.detach().cpu().tolist()):
                usable = seq[: int(feat_len)]
                blank_argmax += sum(1 for idx in usable if idx == 0)
                argmax_total += len(usable)
                top_tokens.update(idx for idx in usable if idx != 0)
                hyp_tokens = ids_to_pinyin(collapse_ctc(usable), id_to_token, eos_id)
                ref_tokens = sample.reference_pinyin.split() if sample.reference_pinyin else [id_to_token[idx] for idx in sample.token_ids if idx in id_to_token]
                edits = edit_distance(ref_tokens, hyp_tokens)
                total_edits += edits
                total_ref += len(ref_tokens)
                exact += int(ref_tokens == hyp_tokens)
                short_hyp += int(len(hyp_tokens) < max(1, int(0.5 * len(ref_tokens))))
                blank_hyp += int(len(hyp_tokens) == 0)
                ref_lengths.append(len(ref_tokens))
                hyp_lengths.append(len(hyp_tokens))
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "reference_pinyin": " ".join(ref_tokens),
                        "prediction_pinyin": " ".join(hyp_tokens),
                        "edits": edits,
                        "ref_tokens": len(ref_tokens),
                        "hyp_tokens": len(hyp_tokens),
                        "hyp_ref_ratio": len(hyp_tokens) / len(ref_tokens) if ref_tokens else 0.0,
                        "blank_argmax_frac": sum(1 for idx in usable if idx == 0) / len(usable) if usable else 0.0,
                        "per": edits / len(ref_tokens) if ref_tokens else 0.0,
                        "sequence_exact": ref_tokens == hyp_tokens,
                        "decode_mode": "ctc_greedy",
                    }
                )
            if max_batches and batch_idx + 1 >= max_batches:
                break
    metrics = {
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref,
        "per": total_edits / total_ref if total_ref else None,
        "syllable_accuracy": 1 - (total_edits / total_ref) if total_ref else None,
        "sequence_exact_rate": exact / len(rows) if rows else None,
        "short_hypothesis_rate": short_hyp / len(rows) if rows else None,
        "blank_hypothesis_rate": blank_hyp / len(rows) if rows else None,
        "blank_argmax_frac": blank_argmax / argmax_total if argmax_total else None,
        "mean_ref_tokens": sum(ref_lengths) / len(ref_lengths) if ref_lengths else None,
        "mean_hyp_tokens": sum(hyp_lengths) / len(hyp_lengths) if hyp_lengths else None,
        "mean_hyp_ref_length_ratio": sum((h / r) for h, r in zip(hyp_lengths, ref_lengths) if r) / len(ref_lengths) if ref_lengths else None,
        "top_pred_tokens": [{"id": idx, "token": id_to_token.get(idx, ""), "count": count} for idx, count in top_tokens.most_common(20)],
    }
    return metrics, rows


def write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "sample_id",
        "reference_pinyin",
        "prediction_pinyin",
        "edits",
        "ref_tokens",
        "hyp_tokens",
        "hyp_ref_ratio",
        "blank_argmax_frac",
        "per",
        "sequence_exact",
        "decode_mode",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_manifest_paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.manifest_root:
        root = Path(args.manifest_root).expanduser().resolve()
        data_root = Path(args.data_root).expanduser().resolve() if args.data_root else root / "cnvsrc_data"
        label_dir = data_root / DATASET_NAME
        return {
            "manifest_root": root,
            "data_root": data_root,
            "train_csv": Path(args.train_csv).expanduser().resolve() if args.train_csv else label_dir / "train.csv",
            "valid_csv": Path(args.valid_csv).expanduser().resolve() if args.valid_csv else label_dir / "valid.csv",
            "test_csv": Path(args.test_csv).expanduser().resolve() if args.test_csv else label_dir / "test.csv",
            "units_path": Path(args.units_path).expanduser().resolve() if args.units_path else root / "tokenizer" / "pinyin_units.txt",
            "refs_csv": Path(args.refs_csv).expanduser().resolve() if args.refs_csv else root / "pinyin_refs.csv",
        }
    required = {"data_root": args.data_root, "train_csv": args.train_csv, "valid_csv": args.valid_csv, "test_csv": args.test_csv, "units_path": args.units_path}
    missing = [key for key, value in required.items() if not value]
    if missing:
        raise SystemExit(f"Missing required path args without --manifest-root: {missing}")
    return {
        "manifest_root": Path(".").resolve(),
        "data_root": Path(args.data_root).expanduser().resolve(),
        "train_csv": Path(args.train_csv).expanduser().resolve(),
        "valid_csv": Path(args.valid_csv).expanduser().resolve(),
        "test_csv": Path(args.test_csv).expanduser().resolve(),
        "units_path": Path(args.units_path).expanduser().resolve(),
        "refs_csv": Path(args.refs_csv).expanduser().resolve() if args.refs_csv else Path(""),
    }


def load_head_checkpoint(model: FeatureCTC, checkpoint: Path, device: torch.device) -> dict[str, object]:
    raw = torch.load(checkpoint, map_location=device)
    state = raw.get("ctc_head", raw) if isinstance(raw, dict) else raw
    model.ctc_head.load_state_dict(state, strict=True)
    return {
        "checkpoint_path": str(checkpoint),
        "format": raw.get("format", "raw_state_dict") if isinstance(raw, dict) else "raw_state_dict",
        "epoch": raw.get("epoch") if isinstance(raw, dict) else None,
    }


def save_head_checkpoint(model: FeatureCTC, args: argparse.Namespace, epoch: int, valid_metrics: dict[str, object], path: Path) -> None:
    torch.save(
        {
            "format": "usr2_frozen_feature_pinyin_ctc_head_v1",
            "epoch": epoch,
            "valid_metrics": valid_metrics,
            "ctc_head": model.ctc_head.state_dict(),
            "args": vars(args),
        },
        path,
    )


def save_online_checkpoint(model: OnlineUSR2CTC, args: argparse.Namespace, epoch: int, valid_metrics: dict[str, object], path: Path, trainability: dict[str, object]) -> None:
    torch.save(
        {
            "format": "usr2_online_pinyin_ctc_v1",
            "epoch": epoch,
            "valid_metrics": valid_metrics,
            "model": model.state_dict(),
            "args": vars(args),
            "encoder_trainability": trainability,
        },
        path,
    )


def load_online_checkpoint(model: OnlineUSR2CTC, checkpoint: Path, device: torch.device) -> dict[str, object]:
    raw = torch.load(checkpoint, map_location=device)
    state = raw.get("model", raw) if isinstance(raw, dict) else raw
    model.load_state_dict(state, strict=True)
    return {
        "checkpoint_path": str(checkpoint),
        "format": raw.get("format", "raw_state_dict") if isinstance(raw, dict) else "raw_state_dict",
        "epoch": raw.get("epoch") if isinstance(raw, dict) else None,
    }


def main() -> None:
    args = parse_args()
    repo_root = Path.cwd()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_manifest_paths(args)
    token_list, id_to_token = load_units(paths["units_path"])
    eos_id = len(token_list) - 1
    refs = read_refs(paths["refs_csv"]) if paths["refs_csv"] and paths["refs_csv"].exists() else {}
    train_samples = read_cnvsrc_csv(paths["train_csv"], paths["data_root"], refs, args.max_train_samples)
    valid_samples = read_cnvsrc_csv(paths["valid_csv"], paths["data_root"], refs, args.max_valid_samples)
    test_samples = read_cnvsrc_csv(paths["test_csv"], paths["data_root"], refs, args.max_test_samples)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder, encoder_audit = load_usr2_encoder(
        Path(args.usr2_root).expanduser().resolve(),
        Path(args.checkpoint_path).expanduser().resolve(),
        args.backbone,
    )
    encoder.to(device)
    encoder_trainability: dict[str, object] = {}
    if args.online_encoder:
        encoder_trainability = configure_encoder_trainability(encoder, args.trainable_encoder_layers, args.train_encoder_after_norm)
        model = OnlineUSR2CTC(
            encoder=encoder,
            input_dim=int(BACKBONES[args.backbone]["adim"]),
            vocab_size=len(token_list),
            head_type=args.head_type,
            hidden_dim=args.head_hidden_dim,
            dropout=args.head_dropout,
            blank_bias=args.blank_bias,
        ).to(device)
        head_load_audit = load_online_checkpoint(model, Path(args.head_checkpoint).expanduser().resolve(), device) if args.head_checkpoint else None
        video_rows = [
            {"sample_id": sample.sample_id, "video_path": sample.video_path, "frame_count": sample.frame_count, "used_frame_count": min(sample.frame_count, args.max_frames) if args.max_frames else sample.frame_count}
            for sample in train_samples + valid_samples + test_samples
        ]
        (output_dir / "video_manifest.json").write_text(json.dumps(video_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        feature_cache_dir = None
    else:
        for param in encoder.parameters():
            param.requires_grad = False
        feature_cache_dir = Path(args.feature_cache_dir).expanduser().resolve() if args.feature_cache_dir else output_dir / "feature_cache"
        cache_rows = build_feature_cache(
            train_samples + valid_samples + test_samples,
            feature_cache_dir,
            encoder,
            device,
            args.max_frames,
            args.force_feature_cache,
        )
        (output_dir / "feature_cache_manifest.json").write_text(json.dumps(cache_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = FeatureCTC(
            input_dim=int(BACKBONES[args.backbone]["adim"]),
            vocab_size=len(token_list),
            head_type=args.head_type,
            hidden_dim=args.head_hidden_dim,
            dropout=args.head_dropout,
            blank_bias=args.blank_bias,
        ).to(device)
        head_load_audit = load_head_checkpoint(model, Path(args.head_checkpoint).expanduser().resolve(), device) if args.head_checkpoint else None
    ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    (output_dir / "checkpoint_load_audit.json").write_text(json.dumps(encoder_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    run_manifest = {
        "script": __file__,
        "timestamp_unix": time.time(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_state": git_state(repo_root),
        "paths": {key: str(value) for key, value in paths.items()},
        "feature_cache_dir": str(feature_cache_dir) if feature_cache_dir else "",
        "blank_id": 0,
        "eos_id": eos_id,
        "odim": len(token_list),
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "test_samples": len(test_samples),
        "head_load_audit": head_load_audit,
        "encoder_trainability": encoder_trainability,
        "args": vars(args),
        "route": "USR2 Huge SSL online trainable encoder + pinyin CTC head" if args.online_encoder else "USR2 Huge SSL frozen visual encoder cached features + pinyin CTC head",
        "trainable_parameter_count": sum(param.numel() for param in model.parameters() if param.requires_grad),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.online_encoder:
        train_loader = DataLoader(RawVideoDataset(train_samples, args.max_frames), batch_size=args.batch_size, shuffle=True, collate_fn=collate_videos, num_workers=args.num_workers)
        valid_loader = DataLoader(RawVideoDataset(valid_samples, args.max_frames), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_videos, num_workers=args.num_workers)
        test_loader = DataLoader(RawVideoDataset(test_samples, args.max_frames), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_videos, num_workers=args.num_workers)
        eval_train_loader = DataLoader(RawVideoDataset(train_samples, args.max_frames), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_videos, num_workers=args.num_workers)
    else:
        assert feature_cache_dir is not None
        train_loader = DataLoader(FeatureDataset(train_samples, feature_cache_dir), batch_size=args.batch_size, shuffle=True, collate_fn=collate_features, num_workers=args.num_workers)
        valid_loader = DataLoader(FeatureDataset(valid_samples, feature_cache_dir), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_features, num_workers=args.num_workers)
        test_loader = DataLoader(FeatureDataset(test_samples, feature_cache_dir), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_features, num_workers=args.num_workers)
        eval_train_loader = DataLoader(FeatureDataset(train_samples, feature_cache_dir), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_features, num_workers=args.num_workers)

    if args.probe_only:
        batch = next(iter(train_loader))
        model_input, feature_lengths = batch_inputs(batch, device)
        targets = batch["targets"].to(device)
        logits = model(model_input)
        loss = ctc_loss(logits.log_softmax(dim=-1).transpose(0, 1), flatten_targets(targets), feature_lengths, batch["target_lengths"].to(device))
        probe = {
            "status": "pass" if torch.isfinite(loss).item() else "fail",
            "loss": float(loss.detach().cpu()),
            "input_shape": list(model_input.shape),
            "logits_shape": list(logits.shape),
            "feature_lengths": feature_lengths.detach().cpu().tolist(),
            "target_lengths": batch["target_lengths"].tolist(),
            "encoder_trainability": encoder_trainability,
        }
        (output_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
        if probe["status"] != "pass":
            raise SystemExit(1)
        return

    if args.eval_only:
        if not args.head_checkpoint:
            raise SystemExit("--eval-only requires --head-checkpoint")
        split_outputs: dict[str, dict[str, object]] = {}
        for split_name, split_loader in (("train", eval_train_loader), ("valid", valid_loader), ("test", test_loader)):
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            split_metrics, split_rows = evaluate(model, split_loader, device, id_to_token, eos_id, args.max_eval_batches)
            split_metrics.update({"split": split_name, "eval_only": True, "verdict": gate_verdict(split_metrics, args)})
            (split_dir / "metrics.json").write_text(json.dumps(split_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            write_predictions(split_dir / "pinyin_predictions.csv", split_rows)
            split_outputs[split_name] = split_metrics
        summary = {"mode": "eval_only", "splits": split_outputs, "verdict": "pass" if all(item.get("verdict") == "pass" for item in split_outputs.values()) else "fail"}
        (output_dir / "split_eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return

    head_params = [param for name, param in model.named_parameters() if param.requires_grad and not name.startswith("encoder.")]
    encoder_params = [param for name, param in model.named_parameters() if param.requires_grad and name.startswith("encoder.")]
    param_groups: list[dict[str, object]] = []
    if head_params:
        param_groups.append({"params": head_params, "lr": args.lr, "weight_decay": args.weight_decay})
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": args.encoder_lr, "weight_decay": args.encoder_weight_decay})
    optimizer = torch.optim.AdamW(param_groups)
    best_valid_per: float | None = None
    best_valid_epoch: int | None = None
    best_checkpoint_path = output_dir / ("best_model.pt" if args.online_encoder else "best_head.pt")
    log_rows: list[dict[str, object]] = []
    log_fieldnames = ["epoch", "batch_idx", "loss", "feature_length_mean", "target_length_mean", "valid_per", "valid_short_hypothesis_rate", "valid_blank_hypothesis_rate"]
    early_stop_reason = ""

    for epoch in range(args.epochs):
        model.train()
        if args.online_encoder:
            set_encoder_train_mode(model.encoder, args.trainable_encoder_layers, args.train_encoder_after_norm)  # type: ignore[attr-defined]
        for batch_idx, batch in enumerate(train_loader):
            model_input, feature_lengths = batch_inputs(batch, device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(model_input)
            loss = ctc_loss(logits.log_softmax(dim=-1).transpose(0, 1), flatten_targets(targets), feature_lengths, target_lengths)
            if not torch.isfinite(loss).item():
                early_stop_reason = f"non_finite_loss_epoch_{epoch}_batch_{batch_idx}"
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            log_rows.append(
                {
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "loss": float(loss.detach().cpu()),
                    "feature_length_mean": float(feature_lengths.float().mean().detach().cpu()),
                    "target_length_mean": float(target_lengths.float().mean().detach().cpu()),
                    "valid_per": "",
                    "valid_short_hypothesis_rate": "",
                    "valid_blank_hypothesis_rate": "",
                }
            )
            if args.max_train_batches and batch_idx + 1 >= args.max_train_batches:
                break
        if early_stop_reason:
            break
        valid_metrics, _ = evaluate(model, valid_loader, device, id_to_token, eos_id, args.max_eval_batches)
        valid_per = finite_float(valid_metrics["per"])
        if log_rows:
            log_rows[-1]["valid_per"] = valid_per
            log_rows[-1]["valid_short_hypothesis_rate"] = valid_metrics["short_hypothesis_rate"]
            log_rows[-1]["valid_blank_hypothesis_rate"] = valid_metrics["blank_hypothesis_rate"]
        if valid_per is not None and (best_valid_per is None or valid_per < best_valid_per):
            best_valid_per = valid_per
            best_valid_epoch = epoch
            if args.save_best_checkpoint:
                if args.online_encoder:
                    save_online_checkpoint(model, args, epoch, valid_metrics, best_checkpoint_path, encoder_trainability)  # type: ignore[arg-type]
                else:
                    save_head_checkpoint(model, args, epoch, valid_metrics, best_checkpoint_path)  # type: ignore[arg-type]
        with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)
        print(json.dumps({"epoch": epoch, "last_train": log_rows[-1] if log_rows else None, "valid": valid_metrics}, ensure_ascii=False), flush=True)
        short_rate = valid_metrics.get("short_hypothesis_rate")
        if not args.disable_collapse_stop and epoch + 1 >= args.collapse_check_epoch and short_rate is not None and float(short_rate) > args.stop_short_hyp_rate:
            early_stop_reason = f"collapse_short_hypothesis_rate_{short_rate}"
            break

    with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)
    if args.test_best_checkpoint and best_checkpoint_path.exists():
        if args.online_encoder:
            load_online_checkpoint(model, best_checkpoint_path, device)  # type: ignore[arg-type]
        else:
            load_head_checkpoint(model, best_checkpoint_path, device)  # type: ignore[arg-type]

    test_metrics, prediction_rows = evaluate(model, test_loader, device, id_to_token, eos_id, args.max_eval_batches)
    test_metrics.update(
        {
            "epochs_requested": args.epochs,
            "epochs_completed": max([int(row["epoch"]) for row in log_rows], default=-1) + 1,
            "early_stop_reason": early_stop_reason,
            "train_sample_count": len(train_samples),
            "valid_sample_count": len(valid_samples),
            "test_sample_count": len(test_samples),
            "best_valid_per": best_valid_per,
            "best_valid_epoch": best_valid_epoch,
            "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path.exists() else "",
            "tested_best_checkpoint": bool(args.test_best_checkpoint and best_checkpoint_path.exists()),
            "success_per": args.success_per,
            "success_short_hyp_rate": args.success_short_hyp_rate,
            "verdict": gate_verdict(test_metrics, args),
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)


def gate_verdict(metrics: dict[str, object], args: argparse.Namespace) -> str:
    per = finite_float(metrics.get("per"))
    short_rate = finite_float(metrics.get("short_hypothesis_rate"))
    length = finite_float(metrics.get("mean_hyp_ref_length_ratio"))
    ok = (
        per is not None
        and per <= args.success_per
        and (short_rate is None or short_rate <= args.success_short_hyp_rate)
        and (length is None or args.min_length_ratio <= length <= args.max_length_ratio)
    )
    return "pass" if ok else "fail"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usr2-root", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="huge")
    parser.add_argument("--manifest-root")
    parser.add_argument("--units-path")
    parser.add_argument("--data-root")
    parser.add_argument("--train-csv")
    parser.add_argument("--valid-csv")
    parser.add_argument("--test-csv")
    parser.add_argument("--refs-csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--feature-cache-dir")
    parser.add_argument("--force-feature-cache", action="store_true")
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--head-type", choices=["linear", "mlp", "bigru"], default="bigru")
    parser.add_argument("--head-hidden-dim", type=int, default=768)
    parser.add_argument("--head-dropout", type=float, default=0.2)
    parser.add_argument("--blank-bias", type=float, default=-2.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--online-encoder", action="store_true")
    parser.add_argument("--trainable-encoder-layers", type=int, default=0)
    parser.add_argument("--train-encoder-after-norm", action="store_true")
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--encoder-weight-decay", type=float, default=1e-5)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-valid-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=160)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--head-checkpoint")
    parser.add_argument("--save-best-checkpoint", action="store_true")
    parser.add_argument("--test-best-checkpoint", action="store_true")
    parser.add_argument("--disable-collapse-stop", action="store_true")
    parser.add_argument("--collapse-check-epoch", type=int, default=2)
    parser.add_argument("--stop-short-hyp-rate", type=float, default=0.50)
    parser.add_argument("--success-per", type=float, default=0.05)
    parser.add_argument("--success-short-hyp-rate", type=float, default=0.05)
    parser.add_argument("--min-length-ratio", type=float, default=0.90)
    parser.add_argument("--max-length-ratio", type=float, default=1.10)
    return parser.parse_args()


if __name__ == "__main__":
    main()
