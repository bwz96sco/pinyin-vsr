#!/usr/bin/env python3
"""AV-HuBERT pinyin CTC trainability debug runner."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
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
    PinyinDataset,
    collate,
    edit_distance,
    finite_float,
    git_state,
    load_avhubert_model,
    load_units,
    make_padding_mask,
    read_cnvsrc_csv,
    read_refs,
)


@dataclass
class FeatureSample:
    sample_id: str
    split: str
    feature_path: str
    token_ids: list[int]
    reference_pinyin: str
    source_video_path: str
    feature_length: int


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
    required = {
        "data_root": args.data_root,
        "train_csv": args.train_csv,
        "valid_csv": args.valid_csv,
        "test_csv": args.test_csv,
        "units_path": args.units_path,
    }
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


class TemporalConvHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, vocab_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.norm(features).transpose(1, 2)
        x = self.net(x).transpose(1, 2)
        return self.out(x)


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


def build_ctc_head(
    head_type: str,
    input_dim: int,
    hidden_dim: int,
    vocab_size: int,
    dropout: float,
    blank_bias: float,
) -> nn.Module:
    if head_type == "linear":
        head: nn.Module = nn.Linear(input_dim, vocab_size)
    elif head_type == "mlp":
        head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size),
        )
    elif head_type == "temporal_conv":
        head = TemporalConvHead(input_dim, hidden_dim, vocab_size, dropout)
    elif head_type == "bigru":
        head = BiGRUHead(input_dim, hidden_dim, vocab_size, dropout)
    else:
        raise ValueError(f"Unsupported head type: {head_type}")
    if blank_bias:
        modules = list(head.modules())
        last_linear = next((module for module in reversed(modules) if isinstance(module, nn.Linear)), None)
        if last_linear is not None and last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)
            with torch.no_grad():
                last_linear.bias[0] = blank_bias
    return head


def set_encoder_trainability(encoder: torch.nn.Module, mode: str) -> dict[str, object]:
    for param in encoder.parameters():
        param.requires_grad = False
    if mode == "frozen":
        return {"mode": mode, "trainable_parameter_count": 0, "trainable_name_sample": []}
    if not mode.startswith("unfreeze_last_"):
        raise ValueError(f"Unsupported encoder mode: {mode}")
    layer_count = int(mode.rsplit("_", maxsplit=1)[-1])
    transformer = getattr(encoder, "encoder", None)
    layers = list(getattr(transformer, "layers", []))
    if not layers:
        raise ValueError("AV-HuBERT encoder layers not found; cannot partially unfreeze")
    for layer in layers[-layer_count:]:
        for param in layer.parameters():
            param.requires_grad = True
    for attr in ("layer_norm",):
        module = getattr(transformer, attr, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = True
    trainable = [name for name, param in encoder.named_parameters() if param.requires_grad]
    return {
        "mode": mode,
        "total_transformer_layers": len(layers),
        "unfrozen_layers": layer_count,
        "trainable_parameter_count": sum(param.numel() for param in encoder.parameters() if param.requires_grad),
        "trainable_name_sample": trainable[:40],
    }


class AVHubertTrainabilityCTC(nn.Module):
    def __init__(
        self,
        encoder: torch.nn.Module | None,
        feature_dim: int,
        vocab_size: int,
        head_type: str,
        head_hidden_dim: int,
        dropout: float,
        blank_bias: float,
        encoder_mode: str,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder_mode = encoder_mode
        self.feature_dim = feature_dim
        self.ctc_head = build_ctc_head(head_type, feature_dim, head_hidden_dim, vocab_size, dropout, blank_bias)
        self.encoder_audit = (
            set_encoder_trainability(encoder, encoder_mode) if encoder is not None else {"mode": "cached_features"}
        )

    def extract_features(self, videos_bthw: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.encoder is None:
            raise RuntimeError("No encoder loaded for raw-video feature extraction")
        video = videos_bthw.transpose(1, 2).contiguous()
        padding_mask = make_padding_mask(lengths, videos_bthw.shape[1])
        source = {"audio": None, "video": video}
        if self.encoder_mode == "frozen":
            with torch.no_grad():
                features, feature_padding_mask = self.encoder.extract_finetune(source, padding_mask=padding_mask, mask=False)
        else:
            features, feature_padding_mask = self.encoder.extract_finetune(source, padding_mask=padding_mask, mask=False)
        if feature_padding_mask is None:
            feature_lengths = torch.full((features.shape[0],), features.shape[1], dtype=torch.long, device=features.device)
        else:
            feature_lengths = (~feature_padding_mask).sum(dim=1).to(torch.long)
        return features, feature_lengths

    def logits_from_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.ctc_head(features)

    def forward_video(self, videos_bthw: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features, feature_lengths = self.extract_features(videos_bthw, lengths)
        return self.logits_from_features(features), feature_lengths

    def forward_cached(self, features_btd: torch.Tensor, feature_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.logits_from_features(features_btd), feature_lengths


class FeatureDataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, limit: int = 0) -> None:
        self.rows: list[FeatureSample] = []
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["split"] != split:
                    continue
                self.rows.append(
                    FeatureSample(
                        sample_id=row["sample_id"],
                        split=row["split"],
                        feature_path=row["feature_path"],
                        token_ids=[int(item) for item in row["token_ids"].split() if item],
                        reference_pinyin=row["reference_pinyin"],
                        source_video_path=row["source_video_path"],
                        feature_length=int(row["feature_length"]),
                    )
                )
                if limit and len(self.rows) >= limit:
                    break

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self.rows[index]
        payload = torch.load(item.feature_path, map_location="cpu")
        features = payload["features"].float()
        return {
            "sample": CsvSample(
                sample_id=item.sample_id,
                dataset_name=DATASET_NAME,
                rel_path="",
                video_path=item.source_video_path,
                frame_count=0,
                token_ids=item.token_ids,
                reference_pinyin=item.reference_pinyin,
            ),
            "features": features,
            "feature_lengths": torch.tensor(features.shape[0], dtype=torch.long),
            "target": torch.tensor(item.token_ids, dtype=torch.long),
        }


def collate_features(batch: list[dict[str, object]]) -> dict[str, object]:
    features = [item["features"] for item in batch]
    targets = [item["target"] for item in batch]
    samples = [item["sample"] for item in batch]
    return {
        "samples": samples,
        "features": pad_sequence(features, batch_first=True),
        "feature_lengths": torch.tensor([item.shape[0] for item in features], dtype=torch.long),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-1),
        "target_lengths": torch.tensor([item.shape[0] for item in targets], dtype=torch.long),
    }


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


def logits_for_batch(
    model: AVHubertTrainabilityCTC,
    batch: dict[str, object],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "features" in batch:
        features = batch["features"].to(device)
        feature_lengths = batch["feature_lengths"].to(device)
        return model.forward_cached(features, feature_lengths)
    inputs = batch["inputs"].to(device)
    lengths = batch["input_lengths"].to(device)
    return model.forward_video(inputs, lengths)


def evaluate(
    model: AVHubertTrainabilityCTC,
    loader: DataLoader,
    device: torch.device,
    id_to_token: dict[int, str],
    eos_id: int,
    max_batches: int = 0,
    eval_encoder_mode: str = "train",
) -> tuple[dict[str, object], list[dict[str, object]]]:
    model.eval()
    if model.encoder is not None and model.encoder_mode != "frozen" and eval_encoder_mode == "train":
        model.encoder.train()
    rows: list[dict[str, object]] = []
    total_edits = 0
    total_ref = 0
    exact = 0
    short_hyp = 0
    blank_hyp = 0
    blank_argmax = 0
    argmax_total = 0
    token_counter: Counter[int] = Counter()
    ref_lengths: list[int] = []
    hyp_lengths: list[int] = []
    feature_lengths_all: list[int] = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            logits, feature_lengths = logits_for_batch(model, batch, device)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            feature_lengths_cpu = feature_lengths.detach().cpu().tolist()
            for sample, seq, feat_len in zip(batch["samples"], pred_ids, feature_lengths_cpu):
                usable_seq = seq[: int(feat_len)]
                blank_argmax += sum(1 for idx in usable_seq if idx == 0)
                argmax_total += len(usable_seq)
                token_counter.update(idx for idx in usable_seq if idx != 0)
                collapsed = collapse_ctc(usable_seq)
                hyp_tokens = ids_to_pinyin(collapsed, id_to_token, eos_id)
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
                feature_lengths_all.append(int(feat_len))
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "reference_pinyin": " ".join(ref_tokens),
                        "prediction_pinyin": " ".join(hyp_tokens),
                        "edits": edits,
                        "ref_tokens": len(ref_tokens),
                        "hyp_tokens": len(hyp_tokens),
                        "feature_tokens": int(feat_len),
                        "hyp_ref_ratio": len(hyp_tokens) / len(ref_tokens) if ref_tokens else 0.0,
                        "blank_argmax_frac": sum(1 for idx in usable_seq if idx == 0) / len(usable_seq) if usable_seq else 0.0,
                        "per": edits / len(ref_tokens) if ref_tokens else 0.0,
                        "sequence_exact": ref_tokens == hyp_tokens,
                        "decode_mode": "ctc_greedy",
                    }
                )
            if max_batches and batch_idx + 1 >= max_batches:
                break
    top_pred_tokens = [
        {"id": idx, "token": id_to_token.get(idx, ""), "count": count}
        for idx, count in token_counter.most_common(20)
    ]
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
        "mean_hyp_ref_ratio": (
            sum(h / r for h, r in zip(hyp_lengths, ref_lengths) if r) / len(ref_lengths) if ref_lengths else None
        ),
        "mean_feature_tokens": sum(feature_lengths_all) / len(feature_lengths_all) if feature_lengths_all else None,
        "top_pred_tokens": top_pred_tokens,
    }
    return metrics, rows


def write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "reference_pinyin",
        "prediction_pinyin",
        "edits",
        "ref_tokens",
        "hyp_tokens",
        "feature_tokens",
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


def write_feature_cache(
    model: AVHubertTrainabilityCTC,
    output_dir: Path,
    split_samples: dict[str, list[CsvSample]],
    max_frames: int,
    frame_size: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Path:
    cache_dir = output_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    model.eval()
    for split, samples in split_samples.items():
        split_dir = cache_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        loader = DataLoader(
            PinyinDataset(samples, max_frames, frame_size, cache_videos=False),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=num_workers,
        )
        with torch.no_grad():
            for batch in loader:
                inputs = batch["inputs"].to(device)
                lengths = batch["input_lengths"].to(device)
                features, feature_lengths = model.extract_features(inputs, lengths)
                for idx, sample in enumerate(batch["samples"]):
                    feat_len = int(feature_lengths[idx].detach().cpu())
                    feature = features[idx, :feat_len].detach().cpu().float()
                    feature_path = split_dir / f"{sample.sample_id}.pt"
                    torch.save(
                        {
                            "sample_id": sample.sample_id,
                            "split": split,
                            "features": feature,
                            "feature_length": feat_len,
                            "token_ids": sample.token_ids,
                            "reference_pinyin": sample.reference_pinyin,
                            "source_video_path": sample.video_path,
                        },
                        feature_path,
                    )
                    rows.append(
                        {
                            "sample_id": sample.sample_id,
                            "split": split,
                            "feature_path": str(feature_path.resolve()),
                            "feature_length": feat_len,
                            "token_ids": " ".join(str(item) for item in sample.token_ids),
                            "reference_pinyin": sample.reference_pinyin,
                            "source_video_path": sample.video_path,
                        }
                    )
    manifest_path = cache_dir / "feature_cache_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["sample_id", "split", "feature_path", "feature_length", "token_ids", "reference_pinyin", "source_video_path"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "manifest_path": str(manifest_path),
        "sample_count": len(rows),
        "splits": {split: sum(1 for row in rows if row["split"] == split) for split in split_samples},
        "feature_dim": int(torch.load(rows[0]["feature_path"], map_location="cpu")["features"].shape[-1]) if rows else None,
    }
    (cache_dir / "feature_cache_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def infer_feature_dim(manifest_path: Path, split: str) -> int:
    dataset = FeatureDataset(manifest_path, split, limit=1)
    if not dataset:
        raise SystemExit(f"No cached features for split {split} in {manifest_path}")
    payload = torch.load(dataset.rows[0].feature_path, map_location="cpu")
    return int(payload["features"].shape[-1])


def build_loaders(
    args: argparse.Namespace,
    paths: dict[str, Path],
    refs: dict[str, str],
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int], int | None]:
    if args.use_feature_cache:
        manifest = Path(args.feature_cache_manifest).expanduser().resolve()
        train_dataset = FeatureDataset(manifest, "train", args.max_train_samples)
        valid_dataset = FeatureDataset(manifest, "valid", args.max_valid_samples)
        test_dataset = FeatureDataset(manifest, "test", args.max_test_samples)
        feature_dim = infer_feature_dim(manifest, "train")
        loaders = (
            DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_features, num_workers=args.num_workers),
            DataLoader(valid_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_features, num_workers=args.num_workers),
            DataLoader(test_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_features, num_workers=args.num_workers),
        )
        return loaders[0], loaders[1], loaders[2], {
            "train_samples": len(train_dataset),
            "valid_samples": len(valid_dataset),
            "test_samples": len(test_dataset),
        }, feature_dim

    data_root = paths["data_root"]
    train_samples = read_cnvsrc_csv(paths["train_csv"], data_root, refs, args.max_train_samples)
    valid_samples = read_cnvsrc_csv(paths["valid_csv"], data_root, refs, args.max_valid_samples)
    test_samples = read_cnvsrc_csv(paths["test_csv"], data_root, refs, args.max_test_samples)
    loaders = (
        DataLoader(
            PinyinDataset(train_samples, args.max_frames, args.frame_size, args.cache_videos),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate,
            num_workers=args.num_workers,
        ),
        DataLoader(
            PinyinDataset(valid_samples, args.max_frames, args.frame_size, args.cache_videos),
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=args.num_workers,
        ),
        DataLoader(
            PinyinDataset(test_samples, args.max_frames, args.frame_size, args.cache_videos),
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=args.num_workers,
        ),
    )
    return loaders[0], loaders[1], loaders[2], {
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "test_samples": len(test_samples),
    }, None


def write_csv_rows(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    encoder = None
    load_audit: dict[str, object] = {"mode": "cached_features"}
    feature_dim: int | None = None
    if not args.use_feature_cache or args.write_feature_cache:
        if not args.avhubert_root or not args.checkpoint_path:
            raise SystemExit("--avhubert-root and --checkpoint-path required when extracting raw video features")
        encoder, load_audit = load_avhubert_model(
            Path(args.avhubert_root).expanduser().resolve(),
            Path(args.checkpoint_path).expanduser().resolve(),
            Path(args.fairseq_task_data_dir).expanduser().resolve() if args.fairseq_task_data_dir else output_dir / "fairseq_dummy_task",
        )
        feature_dim = int(load_audit.get("encoder_embed_dim", 0))

    if args.use_feature_cache:
        feature_dim = infer_feature_dim(Path(args.feature_cache_manifest).expanduser().resolve(), "train")
    if feature_dim is None or feature_dim <= 0:
        raise SystemExit("Could not infer feature_dim")

    model = AVHubertTrainabilityCTC(
        encoder=encoder,
        feature_dim=feature_dim,
        vocab_size=len(token_list),
        head_type=args.head_type,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.head_dropout,
        blank_bias=args.blank_bias,
        encoder_mode=args.encoder_mode if encoder is not None else "cached_features",
    ).to(device)
    init_checkpoint_audit: dict[str, object] = {
        "path": "",
        "loaded": False,
    }
    if args.init_trainability_checkpoint:
        init_path = Path(args.init_trainability_checkpoint).expanduser().resolve()
        payload = torch.load(init_path, map_location=device)
        model.ctc_head.load_state_dict(payload["ctc_head"], strict=True)
        encoder_load = None
        encoder_trainable = payload.get("encoder_trainable", {})
        if model.encoder is not None and encoder_trainable:
            incompatible = model.encoder.load_state_dict(encoder_trainable, strict=False)
            encoder_load = {
                "loaded_tensor_count": len(encoder_trainable),
                "missing_tensor_count": len(incompatible.missing_keys),
                "unexpected_tensor_count": len(incompatible.unexpected_keys),
                "missing_keys_sample": list(incompatible.missing_keys[:20]),
                "unexpected_keys_sample": list(incompatible.unexpected_keys[:20]),
            }
        init_checkpoint_audit = {
            "path": str(init_path),
            "loaded": True,
            "payload_keys": sorted(payload.keys()) if isinstance(payload, dict) else [],
            "source_args": payload.get("args", {}) if isinstance(payload, dict) else {},
            "ctc_head_load": "strict",
            "encoder_load": encoder_load,
        }
    ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    if args.write_feature_cache:
        data_root = paths["data_root"]
        split_samples = {
            "train": read_cnvsrc_csv(paths["train_csv"], data_root, refs, args.max_train_samples),
            "valid": read_cnvsrc_csv(paths["valid_csv"], data_root, refs, args.max_valid_samples),
            "test": read_cnvsrc_csv(paths["test_csv"], data_root, refs, args.max_test_samples),
        }
        manifest_path = write_feature_cache(
            model,
            Path(args.feature_cache_dir).expanduser().resolve(),
            split_samples,
            args.max_frames,
            args.frame_size,
            device,
            args.eval_batch_size,
            args.num_workers,
        )
        cache_result = {"status": "cached", "feature_cache_manifest": str(manifest_path)}
        (output_dir / "feature_cache_result.json").write_text(json.dumps(cache_result, indent=2), encoding="utf-8")
        print(json.dumps(cache_result, indent=2), flush=True)
        if args.cache_only:
            return

    train_loader, valid_loader, test_loader, sample_counts, cached_feature_dim = build_loaders(args, paths, refs)
    if cached_feature_dim:
        feature_dim = cached_feature_dim
    (output_dir / "checkpoint_load_audit.json").write_text(json.dumps(load_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    run_manifest = {
        "script": __file__,
        "timestamp_unix": time.time(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_state": git_state(repo_root),
        "paths": {key: str(value) for key, value in paths.items()},
        "load_audit": load_audit,
        "init_checkpoint_audit": init_checkpoint_audit,
        "encoder_audit": model.encoder_audit,
        "feature_dim": feature_dim,
        "odim": len(token_list),
        "blank_id": 0,
        "eos_id": eos_id,
        "baseline_per": args.baseline_per,
        "sample_counts": sample_counts,
        "args": vars(args),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.probe_only:
        batch = next(iter(train_loader))
        logits, feature_lengths = logits_for_batch(model, batch, device)
        targets = batch["targets"].to(device)
        loss = ctc_loss(
            logits.log_softmax(dim=-1).transpose(0, 1),
            flatten_targets(targets),
            feature_lengths,
            batch["target_lengths"].to(device),
        )
        probe = {
            "status": "pass" if torch.isfinite(loss).item() else "fail",
            "loss": float(loss.detach().cpu()),
            "logits_shape": list(logits.shape),
            "feature_lengths": feature_lengths.detach().cpu().tolist(),
            "target_lengths": batch["target_lengths"].tolist(),
        }
        (output_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
        return

    head_params = list(model.ctc_head.parameters())
    encoder_params = [param for param in model.encoder.parameters() if param.requires_grad] if model.encoder is not None else []
    param_groups: list[dict[str, object]] = [{"params": head_params, "lr": args.head_lr if args.head_lr else args.lr}]
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    best_valid_per: float | None = None
    best_valid_epoch: int | None = None
    best_checkpoint_path = output_dir / "best_trainability_checkpoint.pt"
    log_rows: list[dict[str, object]] = []
    log_fieldnames = [
        "epoch",
        "batch_idx",
        "loss",
        "feature_length_mean",
        "target_length_mean",
        "valid_per",
        "valid_short_hypothesis_rate",
        "valid_blank_hypothesis_rate",
        "valid_blank_argmax_frac",
        "valid_mean_hyp_ref_ratio",
    ]
    early_stop_reason = ""

    for epoch in range(args.epochs):
        model.train()
        if model.encoder is not None and model.encoder_mode == "frozen":
            model.encoder.eval()
        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            logits, feature_lengths = logits_for_batch(model, batch, device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            loss = ctc_loss(
                logits.log_softmax(dim=-1).transpose(0, 1),
                flatten_targets(targets),
                feature_lengths,
                target_lengths,
            )
            if not torch.isfinite(loss).item():
                early_stop_reason = f"non_finite_loss_epoch_{epoch}_batch_{batch_idx}"
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([param for group in param_groups for param in group["params"]], args.grad_clip)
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
                    "valid_blank_argmax_frac": "",
                    "valid_mean_hyp_ref_ratio": "",
                }
            )
            if args.max_train_batches and batch_idx + 1 >= args.max_train_batches:
                break
        if early_stop_reason:
            break
        valid_metrics, _ = evaluate(
            model,
            valid_loader,
            device,
            id_to_token,
            eos_id,
            args.max_eval_batches,
            args.eval_encoder_mode,
        )
        valid_per = finite_float(valid_metrics["per"])
        if log_rows:
            log_rows[-1]["valid_per"] = valid_per
            log_rows[-1]["valid_short_hypothesis_rate"] = valid_metrics["short_hypothesis_rate"]
            log_rows[-1]["valid_blank_hypothesis_rate"] = valid_metrics["blank_hypothesis_rate"]
            log_rows[-1]["valid_blank_argmax_frac"] = valid_metrics["blank_argmax_frac"]
            log_rows[-1]["valid_mean_hyp_ref_ratio"] = valid_metrics["mean_hyp_ref_ratio"]
        if valid_per is not None and (best_valid_per is None or valid_per < best_valid_per):
            best_valid_per = valid_per
            best_valid_epoch = epoch
            if args.save_best_checkpoint:
                encoder_trainable = {}
                if model.encoder is not None:
                    encoder_trainable = {
                        name: param.detach().cpu()
                        for name, param in model.encoder.named_parameters()
                        if param.requires_grad
                    }
                torch.save(
                    {
                        "ctc_head": model.ctc_head.state_dict(),
                        "encoder_trainable": encoder_trainable,
                        "args": vars(args),
                    },
                    best_checkpoint_path,
                )
        write_csv_rows(output_dir / "training_log.csv", log_rows, log_fieldnames)
        print(json.dumps({"epoch": epoch, "last_train": log_rows[-1] if log_rows else None, "valid": valid_metrics}, ensure_ascii=False), flush=True)
        short_rate = valid_metrics.get("short_hypothesis_rate")
        if (
            not args.disable_collapse_stop
            and epoch + 1 >= args.collapse_check_epoch
            and short_rate is not None
            and float(short_rate) > args.stop_short_hyp_rate
        ):
            early_stop_reason = f"collapse_short_hypothesis_rate_{short_rate}"
            break
    write_csv_rows(output_dir / "training_log.csv", log_rows, log_fieldnames)

    if args.test_best_checkpoint and best_checkpoint_path.exists():
        payload = torch.load(best_checkpoint_path, map_location=device)
        model.ctc_head.load_state_dict(payload["ctc_head"], strict=True)
        if model.encoder is not None:
            model.encoder.load_state_dict(payload.get("encoder_trainable", {}), strict=False)

    test_metrics, prediction_rows = evaluate(
        model,
        test_loader,
        device,
        id_to_token,
        eos_id,
        args.max_eval_batches,
        args.eval_encoder_mode,
    )
    test_per = finite_float(test_metrics["per"])
    short_rate = finite_float(test_metrics["short_hypothesis_rate"])
    if test_per is None:
        verdict = "blocked"
    elif test_per < args.success_per and short_rate is not None and short_rate < args.success_short_hyp_rate:
        verdict = "pass"
    else:
        verdict = "fail"
    test_metrics.update(
        {
            "epochs_requested": args.epochs,
            "epochs_completed": max([int(row["epoch"]) for row in log_rows], default=-1) + 1,
            "early_stop_reason": early_stop_reason,
            "best_valid_per": best_valid_per,
            "best_valid_epoch": best_valid_epoch,
            "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path.exists() else "",
            "tested_best_checkpoint": bool(args.test_best_checkpoint and best_checkpoint_path.exists()),
            "init_trainability_checkpoint": str(
                Path(args.init_trainability_checkpoint).expanduser().resolve()
                if args.init_trainability_checkpoint
                else ""
            ),
            "baseline_per": args.baseline_per,
            "success_per": args.success_per,
            "success_short_hyp_rate": args.success_short_hyp_rate,
            "head_type": args.head_type,
            "encoder_mode": args.encoder_mode,
            "eval_encoder_mode": args.eval_encoder_mode,
            "verdict": verdict,
            **sample_counts,
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--avhubert-root")
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--manifest-root")
    parser.add_argument("--units-path")
    parser.add_argument("--data-root")
    parser.add_argument("--train-csv")
    parser.add_argument("--valid-csv")
    parser.add_argument("--test-csv")
    parser.add_argument("--refs-csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fairseq-task-data-dir")
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=20260621)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--head-lr", type=float, default=0.0)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--head-type", choices=("linear", "mlp", "temporal_conv", "bigru"), default="linear")
    parser.add_argument("--head-hidden-dim", type=int, default=1024)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--blank-bias", type=float, default=0.0)
    parser.add_argument("--encoder-mode", choices=("frozen", "unfreeze_last_2", "unfreeze_last_4"), default="frozen")
    parser.add_argument("--eval-encoder-mode", choices=("train", "eval"), default="train")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-valid-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=220)
    parser.add_argument("--frame-size", type=int, default=88)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-videos", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--write-feature-cache", action="store_true")
    parser.add_argument("--feature-cache-dir", default="")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--use-feature-cache", action="store_true")
    parser.add_argument("--feature-cache-manifest", default="")
    parser.add_argument("--init-trainability-checkpoint", default="")
    parser.add_argument("--save-best-checkpoint", action="store_true")
    parser.add_argument("--test-best-checkpoint", action="store_true")
    parser.add_argument("--disable-collapse-stop", action="store_true")
    parser.add_argument("--collapse-check-epoch", type=int, default=2)
    parser.add_argument("--stop-short-hyp-rate", type=float, default=0.95)
    parser.add_argument("--baseline-per", type=float, default=0.7646658980800884)
    parser.add_argument("--success-per", type=float, default=0.50)
    parser.add_argument("--success-short-hyp-rate", type=float, default=0.50)
    args = parser.parse_args()
    if args.write_feature_cache and not args.feature_cache_dir:
        raise SystemExit("--feature-cache-dir required with --write-feature-cache")
    if args.use_feature_cache and not args.feature_cache_manifest:
        raise SystemExit("--feature-cache-manifest required with --use-feature-cache")
    return args


if __name__ == "__main__":
    main()
