#!/usr/bin/env python3
"""Train/evaluate a MultiVSR frozen visual encoder with a pinyin CTC head."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_avhubert_pinyin_ctc import (  # noqa: E402
    DATASET_NAME,
    CsvSample,
    collapse_ctc,
    edit_distance,
    finite_float,
    flatten_targets,
    git_state,
    load_units,
    read_cnvsrc_csv,
    read_refs,
    sha256_file,
)


def load_state(model: torch.nn.Module, checkpoint: Path, face_encoder_only: bool = False) -> dict[str, Any]:
    raw = torch.load(checkpoint, map_location="cpu")
    state = raw["state_dict"] if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict) else raw
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)}")
    source: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        key = key[7:] if key.startswith("module.") else key
        if face_encoder_only:
            if not key.startswith("face_encoder."):
                continue
            key = key.replace("face_encoder.", "", 1)
        source[key] = value
    target = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    shape_mismatch: list[dict[str, Any]] = []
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


def read_faces(path: Path, max_frames: int) -> torch.Tensor:
    import decord  # type: ignore
    import numpy as np  # type: ignore

    with path.open("rb") as handle:
        reader = decord.VideoReader(handle, width=160, height=160)
        frame_count = min(len(reader), max_frames) if max_frames else len(reader)
        if frame_count <= 0:
            raise ValueError(f"No frames in {path}")
        frames = reader.get_batch(list(range(frame_count))).asnumpy().astype(np.float32)
    faces = torch.from_numpy(frames).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
    crop_x = (faces.size(2) - 96) // 2
    crop_y = (faces.size(3) - 96) // 2
    return faces[:, :, crop_x : crop_x + 96, crop_y : crop_y + 96]


class FaceDataset(Dataset):
    def __init__(self, samples: list[CsvSample], max_frames: int, cache_videos: bool) -> None:
        self.samples = samples
        self.max_frames = max_frames
        self.cache_videos = cache_videos
        self.cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        faces = self.cache.get(sample.video_path)
        if faces is None:
            faces = read_faces(Path(sample.video_path), self.max_frames)
            if self.cache_videos:
                self.cache[sample.video_path] = faces
        return {
            "sample": sample,
            "input": faces,
            "target": torch.tensor(sample.token_ids, dtype=torch.long),
        }


def collate_faces(batch: list[dict[str, object]]) -> dict[str, object]:
    inputs = [item["input"] for item in batch]
    targets = [item["target"] for item in batch]
    samples = [item["sample"] for item in batch]
    return {
        "samples": samples,
        "inputs": pad_sequence(inputs, batch_first=True),
        "input_lengths": torch.tensor([item.shape[0] for item in inputs], dtype=torch.long),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-1),
        "target_lengths": torch.tensor([item.shape[0] for item in targets], dtype=torch.long),
    }


class BiGRUHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, vocab_size: int, dropout: float, num_layers: int = 2) -> None:
        super().__init__()
        if hidden_dim % 2:
            raise ValueError("--head-hidden-dim must be even for bigru head")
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


def make_src_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    steps = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return (steps < lengths.unsqueeze(1)).unsqueeze(1).long()


class MultiVSRPinyinCTC(nn.Module):
    def __init__(
        self,
        visual_encoder: nn.Module,
        seq2seq_model: nn.Module,
        vocab_size: int,
        head_type: str,
        head_hidden_dim: int,
        dropout: float,
        blank_bias: float,
        unfreeze_seq2seq_last_n: int = 0,
    ) -> None:
        super().__init__()
        self.visual_encoder = visual_encoder
        self.seq2seq_model = seq2seq_model
        for param in self.visual_encoder.parameters():
            param.requires_grad = False
        for param in self.seq2seq_model.parameters():
            param.requires_grad = False
        self.train_seq2seq = unfreeze_seq2seq_last_n > 0
        if unfreeze_seq2seq_last_n > 0:
            encoder_layers = getattr(getattr(self.seq2seq_model, "encoder", None), "layers", None)
            if encoder_layers is None:
                raise ValueError("--unfreeze-seq2seq-last-n requested but seq2seq_model.encoder.layers was not found")
            layers = list(encoder_layers)
            if unfreeze_seq2seq_last_n > len(layers):
                raise ValueError(f"--unfreeze-seq2seq-last-n={unfreeze_seq2seq_last_n} exceeds encoder layer count {len(layers)}")
            for layer in layers[-unfreeze_seq2seq_last_n:]:
                for param in layer.parameters():
                    param.requires_grad = True
        self.ctc_head = build_head(head_type, 768, head_hidden_dim, vocab_size, dropout, blank_bias)

    def extract_features(self, faces_btchw: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        faces = faces_btchw.permute(0, 2, 1, 3, 4).contiguous()
        src_mask = make_src_mask(lengths, faces.shape[2])
        with torch.no_grad():
            visual_features = self.visual_encoder(faces, src_mask)
        if self.train_seq2seq:
            encoder_out, _ = self.seq2seq_model.encode(visual_features.detach(), src_mask)
        else:
            with torch.no_grad():
                encoder_out, _ = self.seq2seq_model.encode(visual_features, src_mask)
        return encoder_out, lengths.to(torch.long)

    def forward(self, faces_btchw: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features, feature_lengths = self.extract_features(faces_btchw, lengths)
        return self.ctc_head(features), feature_lengths


def ids_to_pinyin(ids: list[int], id_to_token: dict[int, str], eos_id: int) -> list[str]:
    return [id_to_token[idx] for idx in ids if idx not in (0, eos_id) and idx in id_to_token]


def evaluate(
    model: MultiVSRPinyinCTC,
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
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            logits, feature_lengths = model(inputs, lengths)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            for sample, seq, feat_len in zip(batch["samples"], pred_ids, feature_lengths.detach().cpu().tolist()):
                usable = seq[: int(feat_len)]
                blank_argmax += sum(1 for idx in usable if idx == 0)
                argmax_total += len(usable)
                top_tokens.update(idx for idx in usable if idx != 0)
                hyp_tokens = ids_to_pinyin(collapse_ctc(usable), id_to_token, eos_id)
                ref_tokens = sample.reference_pinyin.split() if sample.reference_pinyin else [
                    id_to_token[idx] for idx in sample.token_ids if idx in id_to_token
                ]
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
        "mean_hyp_ref_ratio": sum((h / r) for h, r in zip(hyp_lengths, ref_lengths) if r) / len(ref_lengths) if ref_lengths else None,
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


def build_adaptation_checkpoint(
    model: MultiVSRPinyinCTC,
    args: argparse.Namespace,
    epoch: int,
    valid_metrics: dict[str, object],
) -> dict[str, object]:
    payload: dict[str, object] = {
        "format": "multivsr_pinyin_ctc_adaptation_v2",
        "epoch": epoch,
        "valid_metrics": valid_metrics,
        "train_seq2seq": model.train_seq2seq,
        "unfreeze_seq2seq_last_n": args.unfreeze_seq2seq_last_n,
        "ctc_head": model.ctc_head.state_dict(),
    }
    if model.train_seq2seq:
        payload["seq2seq_model"] = model.seq2seq_model.state_dict()
    return payload


def load_adaptation_checkpoint(model: MultiVSRPinyinCTC, checkpoint: Path, device: torch.device) -> dict[str, object]:
    raw = torch.load(checkpoint, map_location=device)
    if isinstance(raw, dict) and "ctc_head" in raw:
        model.ctc_head.load_state_dict(raw["ctc_head"], strict=True)
        loaded = ["ctc_head"]
        if "seq2seq_model" in raw:
            model.seq2seq_model.load_state_dict(raw["seq2seq_model"], strict=True)
            loaded.append("seq2seq_model")
        return {
            "checkpoint_path": str(checkpoint),
            "format": raw.get("format", "unknown_dict_with_ctc_head"),
            "loaded": loaded,
            "epoch": raw.get("epoch"),
            "train_seq2seq": raw.get("train_seq2seq"),
            "unfreeze_seq2seq_last_n": raw.get("unfreeze_seq2seq_last_n"),
        }
    model.ctc_head.load_state_dict(raw, strict=True)
    return {
        "checkpoint_path": str(checkpoint),
        "format": "legacy_ctc_head_state_dict",
        "loaded": ["ctc_head"],
    }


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


def load_multivsr(args: argparse.Namespace, device: torch.device) -> tuple[MultiVSRPinyinCTC, dict[str, object]]:
    multivsr_root = Path(args.multivsr_root).expanduser().resolve()
    sys.path.insert(0, str(multivsr_root))
    from models import build_model, build_visual_encoder  # type: ignore

    seq2seq = build_model()
    visual_encoder = build_visual_encoder()
    model_audit = load_state(seq2seq, Path(args.model_checkpoint).expanduser().resolve())
    visual_audit = load_state(visual_encoder, Path(args.feature_checkpoint).expanduser().resolve(), face_encoder_only=True)
    model = MultiVSRPinyinCTC(
        visual_encoder=visual_encoder,
        seq2seq_model=seq2seq,
        vocab_size=args.vocab_size,
        head_type=args.head_type,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.head_dropout,
        blank_bias=args.blank_bias,
        unfreeze_seq2seq_last_n=args.unfreeze_seq2seq_last_n,
    )
    return model.to(device), {
        "multivsr_root": str(multivsr_root),
        "model_checkpoint_load": model_audit,
        "visual_checkpoint_load": visual_audit,
        "feature_dim": 768,
        "trainable_parameter_count": sum(param.numel() for param in model.parameters() if param.requires_grad),
        "frozen_parameter_count": sum(param.numel() for param in model.parameters() if not param.requires_grad),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multivsr-root", required=True)
    parser.add_argument("--model-checkpoint", required=True)
    parser.add_argument("--feature-checkpoint", required=True)
    parser.add_argument("--manifest-root")
    parser.add_argument("--units-path")
    parser.add_argument("--data-root")
    parser.add_argument("--train-csv")
    parser.add_argument("--valid-csv")
    parser.add_argument("--test-csv")
    parser.add_argument("--refs-csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--head-type", choices=["linear", "mlp", "bigru"], default="bigru")
    parser.add_argument("--head-hidden-dim", type=int, default=768)
    parser.add_argument("--head-dropout", type=float, default=0.2)
    parser.add_argument("--blank-bias", type=float, default=-2.0)
    parser.add_argument("--unfreeze-seq2seq-last-n", type=int, default=0)
    parser.add_argument("--seq2seq-train-mode", action="store_true")
    parser.add_argument("--encoder-lr", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-valid-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=220)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-videos", action="store_true")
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
    return parser.parse_args()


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
    args.vocab_size = len(token_list)
    eos_id = len(token_list) - 1
    refs = read_refs(paths["refs_csv"]) if paths["refs_csv"] and paths["refs_csv"].exists() else {}
    train_samples = read_cnvsrc_csv(paths["train_csv"], paths["data_root"], refs, args.max_train_samples)
    valid_samples = read_cnvsrc_csv(paths["valid_csv"], paths["data_root"], refs, args.max_valid_samples)
    test_samples = read_cnvsrc_csv(paths["test_csv"], paths["data_root"], refs, args.max_test_samples)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, load_audit = load_multivsr(args, device)
    ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    (output_dir / "checkpoint_load_audit.json").write_text(json.dumps(load_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    route = "MultiVSR visual_encoder frozen + "
    route += (
        f"seq2seq encoder last {args.unfreeze_seq2seq_last_n} layers trainable "
        f"({'train-mode' if args.seq2seq_train_mode else 'eval-mode'}) + pinyin CTC head"
        if model.train_seq2seq
        else "seq2seq encoder frozen + pinyin CTC head"
    )
    run_manifest = {
        "script": __file__,
        "timestamp_unix": time.time(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_state": git_state(repo_root),
        "paths": {key: str(value) for key, value in paths.items()},
        "blank_id": 0,
        "eos_id": eos_id,
        "odim": len(token_list),
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "test_samples": len(test_samples),
        "args": vars(args),
        "route": route,
        "train_seq2seq": model.train_seq2seq,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    train_loader = DataLoader(FaceDataset(train_samples, args.max_frames, args.cache_videos), batch_size=args.batch_size, shuffle=True, collate_fn=collate_faces, num_workers=args.num_workers)
    valid_loader = DataLoader(FaceDataset(valid_samples, args.max_frames, args.cache_videos), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_faces, num_workers=args.num_workers)
    test_loader = DataLoader(FaceDataset(test_samples, args.max_frames, args.cache_videos), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_faces, num_workers=args.num_workers)
    eval_train_loader = DataLoader(FaceDataset(train_samples, args.max_frames, args.cache_videos), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_faces, num_workers=args.num_workers)

    if args.probe_only:
        batch = next(iter(train_loader))
        inputs = batch["inputs"].to(device)
        lengths = batch["input_lengths"].to(device)
        targets = batch["targets"].to(device)
        logits, feature_lengths = model(inputs, lengths)
        loss = ctc_loss(logits.log_softmax(dim=-1).transpose(0, 1), flatten_targets(targets), feature_lengths, batch["target_lengths"].to(device))
        probe = {
            "status": "pass" if torch.isfinite(loss).item() else "fail",
            "loss": float(loss.detach().cpu()),
            "input_shape": list(inputs.shape),
            "feature_lengths": feature_lengths.detach().cpu().tolist(),
            "logits_shape": list(logits.shape),
            "target_lengths": batch["target_lengths"].tolist(),
        }
        (output_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
        if probe["status"] != "pass":
            raise SystemExit(1)
        return

    if args.eval_only:
        if not args.head_checkpoint:
            raise SystemExit("--eval-only requires --head-checkpoint")
        head_checkpoint = Path(args.head_checkpoint).expanduser().resolve()
        checkpoint_audit = load_adaptation_checkpoint(model, head_checkpoint, device)
        (output_dir / "loaded_checkpoint_audit.json").write_text(json.dumps(checkpoint_audit, indent=2, ensure_ascii=False), encoding="utf-8")
        split_outputs: dict[str, dict[str, object]] = {}
        for split_name, split_loader in (("train", eval_train_loader), ("valid", valid_loader), ("test", test_loader)):
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            split_metrics, split_rows = evaluate(model, split_loader, device, id_to_token, eos_id, args.max_eval_batches)
            split_metrics.update(
                {
                    "split": split_name,
                    "head_checkpoint": str(head_checkpoint),
                    "eval_only": True,
                    "success_per": args.success_per,
                    "success_short_hyp_rate": args.success_short_hyp_rate,
                    "verdict": "pass"
                    if split_metrics.get("per") is not None
                    and float(split_metrics["per"]) <= args.success_per
                    and (split_metrics.get("short_hypothesis_rate") is None or float(split_metrics["short_hypothesis_rate"]) <= args.success_short_hyp_rate)
                    else "fail",
                }
            )
            (split_dir / "metrics.json").write_text(json.dumps(split_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            write_predictions(split_dir / "pinyin_predictions.csv", split_rows)
            split_outputs[split_name] = split_metrics
            print(json.dumps({"split": split_name, "metrics": split_metrics}, ensure_ascii=False), flush=True)
        summary = {
            "mode": "eval_only",
            "head_checkpoint": str(head_checkpoint),
            "splits": split_outputs,
            "verdict": "pass"
            if all(metrics.get("verdict") == "pass" for metrics in split_outputs.values())
            else "fail",
        }
        (output_dir / "split_eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return

    head_params = [param for param in model.ctc_head.parameters() if param.requires_grad]
    encoder_params = [
        param
        for name, param in model.seq2seq_model.named_parameters()
        if param.requires_grad
    ]
    param_groups: list[dict[str, object]] = [{"params": head_params, "lr": args.lr}]
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": args.encoder_lr or args.lr})
    trainable_params = [param for group in param_groups for param in group["params"]]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    best_valid_per: float | None = None
    best_valid_epoch: int | None = None
    best_checkpoint_path = output_dir / ("best_model.pt" if model.train_seq2seq else "best_head.pt")
    log_rows: list[dict[str, object]] = []
    log_fieldnames = ["epoch", "batch_idx", "loss", "feature_length_mean", "target_length_mean", "valid_per", "valid_short_hypothesis_rate", "valid_blank_hypothesis_rate"]
    early_stop_reason = ""

    for epoch in range(args.epochs):
        model.train()
        model.visual_encoder.eval()
        if model.train_seq2seq and args.seq2seq_train_mode:
            model.seq2seq_model.train()
        else:
            model.seq2seq_model.eval()
        for batch_idx, batch in enumerate(train_loader):
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, feature_lengths = model(inputs, lengths)
            loss = ctc_loss(logits.log_softmax(dim=-1).transpose(0, 1), flatten_targets(targets), feature_lengths, target_lengths)
            if not torch.isfinite(loss).item():
                early_stop_reason = f"non_finite_loss_epoch_{epoch}_batch_{batch_idx}"
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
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
                torch.save(build_adaptation_checkpoint(model, args, epoch, valid_metrics), best_checkpoint_path)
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
        load_adaptation_checkpoint(model, best_checkpoint_path, device)

    test_metrics, prediction_rows = evaluate(model, test_loader, device, id_to_token, eos_id, args.max_eval_batches)
    test_per = finite_float(test_metrics["per"])
    short_rate = finite_float(test_metrics["short_hypothesis_rate"])
    verdict = "blocked" if test_per is None else "pass" if test_per <= args.success_per and (short_rate is None or short_rate <= args.success_short_hyp_rate) else "fail"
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
            "verdict": verdict,
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
