#!/usr/bin/env python3
"""Train/evaluate a frozen AV-HuBERT visual encoder with a pinyin CTC head."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


DATASET_NAME = "chinese_lips_pinyin"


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

    return {
        "commit": run_git("rev-parse", "HEAD"),
        "status_short": run_git("status", "--short"),
    }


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
    id_to_token = {idx: token for idx, token in enumerate(token_list)}
    return token_list, id_to_token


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
            token_ids = [int(item) for item in token_id_text.split() if item]
            video_path = data_root / dataset_name / rel_path
            samples.append(
                CsvSample(
                    sample_id=sample_id,
                    dataset_name=dataset_name,
                    rel_path=rel_path,
                    video_path=str(video_path),
                    frame_count=int(frame_count),
                    token_ids=token_ids,
                    reference_pinyin=refs.get(sample_id, ""),
                )
            )
            if limit and len(samples) >= limit:
                break
    return samples


def load_video(path: Path, max_frames: int, frame_size: int) -> torch.Tensor:
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless required.") from exc

    cap = cv2.VideoCapture(str(path))
    frames: list[torch.Tensor] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        crop = min(h, w)
        top = max((h - crop) // 2, 0)
        left = max((w - crop) // 2, 0)
        gray = gray[top : top + crop, left : left + crop]
        if gray.shape[0] != frame_size or gray.shape[1] != frame_size:
            gray = cv2.resize(gray, (frame_size, frame_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(gray).float().div_(255.0).sub_(0.421).div_(0.165).unsqueeze(0)
        frames.append(tensor)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"No frames read from {path}")
    return torch.stack(frames, dim=0)


class PinyinDataset(Dataset):
    def __init__(self, samples: list[CsvSample], max_frames: int, frame_size: int, cache_videos: bool) -> None:
        self.samples = samples
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.cache_videos = cache_videos
        self.cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        video = self.cache.get(sample.video_path)
        if video is None:
            video = load_video(Path(sample.video_path), self.max_frames, self.frame_size)
            if self.cache_videos:
                self.cache[sample.video_path] = video
        return {
            "sample": sample,
            "input": video,
            "target": torch.tensor(sample.token_ids, dtype=torch.long),
        }


def collate(batch: list[dict[str, object]]) -> dict[str, object]:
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


def add_avhubert_to_path(avhubert_root: Path) -> None:
    root = avhubert_root.resolve()
    for item in (root / "fairseq", root / "avhubert", root):
        text = str(item)
        if text not in sys.path:
            sys.path.insert(0, text)
    try:
        import numpy as np  # type: ignore

        for name, value in {
            "bool": bool,
            "complex": complex,
            "float": float,
            "int": int,
            "object": object,
        }.items():
            if not hasattr(np, name):
                setattr(np, name, value)
    except Exception:
        pass


def set_omegaconf_value(container: Any, key: str, value: Any) -> None:
    try:
        from omegaconf import OmegaConf, open_dict  # type: ignore

        OmegaConf.set_struct(container, False)
        with open_dict(container):
            setattr(container, key, value)
    except Exception:
        setattr(container, key, value)


def write_dummy_fairseq_dicts(task_cfg: Any, state_dict: dict[str, torch.Tensor], task_data_dir: Path) -> dict[str, object]:
    task_data_dir.mkdir(parents=True, exist_ok=True)
    labels = list(getattr(task_cfg, "labels", None) or ["ltr"])
    label_emb = state_dict.get("label_embs_concat")
    total_classes = int(label_emb.shape[0]) if torch.is_tensor(label_emb) and label_emb.ndim >= 1 else 8
    if len(labels) == 1:
        class_counts = [total_classes]
    else:
        base = max(total_classes // len(labels), 4)
        class_counts = [base] * len(labels)
        class_counts[-1] += max(total_classes - sum(class_counts), 0)

    files: list[dict[str, object]] = []
    for label, count in zip(labels, class_counts):
        path = task_data_dir / f"dict.{label}.txt"
        # Fairseq Dictionary adds four special symbols before file tokens.
        token_count = max(int(count) - 4, 1)
        with path.open("w", encoding="utf-8") as handle:
            for idx in range(token_count):
                handle.write(f"dummy_{label}_{idx} 1\n")
        files.append({"label": label, "path": str(path), "target_dictionary_size": int(count)})
    return {"task_data_dir": str(task_data_dir), "labels": labels, "dict_files": files}


def load_matching_state(model: torch.nn.Module, source: dict[str, torch.Tensor]) -> dict[str, object]:
    target = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    skipped_shape: list[dict[str, object]] = []
    unexpected: list[str] = []
    for key, value in source.items():
        if key not in target:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            skipped_shape.append(
                {"key": key, "source_shape": list(value.shape), "target_shape": list(target[key].shape)}
            )
            continue
        matched[key] = value
    missing = sorted(set(target) - set(matched))
    model.load_state_dict(matched, strict=False)
    return {
        "source_tensor_count": len(source),
        "target_tensor_count": len(target),
        "loaded_tensor_count": len(matched),
        "missing_tensor_count": len(missing),
        "unexpected_tensor_count": len(unexpected),
        "shape_mismatch_count": len(skipped_shape),
        "missing_keys_sample": missing[:40],
        "unexpected_keys_sample": unexpected[:40],
        "shape_mismatch_sample": skipped_shape[:40],
    }


def load_avhubert_model(
    avhubert_root: Path,
    checkpoint_path: Path,
    task_data_dir: Path,
) -> tuple[torch.nn.Module, dict[str, object]]:
    add_avhubert_to_path(avhubert_root)

    # Imports register AV-HuBERT model/task with fairseq. The encoder-only
    # path skips hubert_asr to avoid duplicate av_hubert registration.
    os.environ["AVHUBERT_ENCODER_ONLY"] = "1"
    import avhubert.hubert  # type: ignore  # noqa: F401
    import avhubert.hubert_pretraining  # type: ignore  # noqa: F401
    from fairseq import checkpoint_utils, tasks  # type: ignore
    from fairseq.dataclass.utils import convert_namespace_to_omegaconf  # type: ignore
    try:
        import omegaconf._utils as omegaconf_utils  # type: ignore

        if not hasattr(omegaconf_utils, "is_primitive_type"):
            omegaconf_utils.is_primitive_type = lambda value: isinstance(  # type: ignore[attr-defined]
                value, (str, int, float, bool, type(None))
            )
    except Exception:
        pass

    state = checkpoint_utils.load_checkpoint_to_cpu(str(checkpoint_path))
    cfg = state.get("cfg")
    if cfg is None:
        cfg = convert_namespace_to_omegaconf(state["args"])
    source = state["model"]
    if not isinstance(source, dict):
        raise TypeError(f"Unsupported AV-HuBERT checkpoint model payload: {type(source)}")

    dict_audit = write_dummy_fairseq_dicts(cfg.task, source, task_data_dir)
    set_omegaconf_value(cfg.task, "data", str(task_data_dir))
    set_omegaconf_value(cfg.task, "label_dir", str(task_data_dir))

    task = tasks.setup_task(cfg.task)
    model = task.build_model(cfg.model)
    load_audit = load_matching_state(model, source)
    model.remove_pretraining_modules()
    model.eval()
    return model, {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "avhubert_root": str(avhubert_root),
        "dummy_dictionary": dict_audit,
        "state_load": load_audit,
        "encoder_embed_dim": int(getattr(model, "encoder_embed_dim", 0)),
    }


def make_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    steps = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return steps >= lengths.unsqueeze(1)


class AVHubertFrozenCTC(nn.Module):
    def __init__(self, encoder: torch.nn.Module, vocab_size: int, dropout: float, blank_bias: float) -> None:
        super().__init__()
        self.encoder = encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        embed_dim = int(getattr(self.encoder, "encoder_embed_dim", 0))
        if embed_dim <= 0:
            raise ValueError("AV-HuBERT encoder does not expose encoder_embed_dim")
        self.dropout = nn.Dropout(dropout)
        self.ctc_head = nn.Linear(embed_dim, vocab_size)
        if blank_bias:
            nn.init.zeros_(self.ctc_head.bias)
            with torch.no_grad():
                self.ctc_head.bias[0] = blank_bias

    def extract_features(self, videos_bthw: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        video = videos_bthw.transpose(1, 2).contiguous()
        padding_mask = make_padding_mask(lengths, videos_bthw.shape[1])
        source = {"audio": None, "video": video}
        with torch.no_grad():
            features, feature_padding_mask = self.encoder.extract_finetune(
                source,
                padding_mask=padding_mask,
                mask=False,
            )
        return features, feature_padding_mask

    def forward(self, videos_bthw: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features, feature_padding_mask = self.extract_features(videos_bthw, lengths)
        logits = self.ctc_head(self.dropout(features))
        if feature_padding_mask is None:
            feature_lengths = torch.full(
                (features.shape[0],),
                features.shape[1],
                dtype=torch.long,
                device=features.device,
            )
        else:
            feature_lengths = (~feature_padding_mask).sum(dim=1).to(torch.long)
        return logits, feature_lengths


def flatten_targets(targets: torch.Tensor) -> torch.Tensor:
    return torch.cat([row[row >= 0] for row in targets], dim=0)


def evaluate(
    model: AVHubertFrozenCTC,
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
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            logits, _feature_lengths = model(inputs, lengths)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            for sample, seq in zip(batch["samples"], pred_ids):
                collapsed = collapse_ctc(seq)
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
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "reference_pinyin": " ".join(ref_tokens),
                        "prediction_pinyin": " ".join(hyp_tokens),
                        "edits": edits,
                        "ref_tokens": len(ref_tokens),
                        "hyp_tokens": len(hyp_tokens),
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


def finite_float(value: object) -> float | None:
    return float(value) if value is not None else None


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
    avhubert_model, load_audit = load_avhubert_model(
        Path(args.avhubert_root).expanduser().resolve(),
        Path(args.checkpoint_path).expanduser().resolve(),
        Path(args.fairseq_task_data_dir).expanduser().resolve() if args.fairseq_task_data_dir else output_dir / "fairseq_dummy_task",
    )
    model = AVHubertFrozenCTC(avhubert_model, len(token_list), args.head_dropout, args.blank_bias).to(device)
    ctc_loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    (output_dir / "checkpoint_load_audit.json").write_text(
        json.dumps(load_audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    run_manifest = {
        "script": __file__,
        "timestamp_unix": time.time(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_state": git_state(repo_root),
        "avhubert_root": args.avhubert_root,
        "checkpoint_path": args.checkpoint_path,
        "paths": {key: str(value) for key, value in paths.items()},
        "odim": len(token_list),
        "blank_id": 0,
        "eos_id": eos_id,
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "test_samples": len(test_samples),
        "baseline_per": args.baseline_per,
        "args": vars(args),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    train_loader = DataLoader(
        PinyinDataset(train_samples, args.max_frames, args.frame_size, args.cache_videos),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.num_workers,
    )
    valid_loader = DataLoader(
        PinyinDataset(valid_samples, args.max_frames, args.frame_size, args.cache_videos),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        PinyinDataset(test_samples, args.max_frames, args.frame_size, args.cache_videos),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=args.num_workers,
    )

    if args.probe_only:
        batch = next(iter(train_loader))
        inputs = batch["inputs"].to(device)
        lengths = batch["input_lengths"].to(device)
        targets = batch["targets"].to(device)
        logits, feature_lengths = model(inputs, lengths)
        flat_targets = flatten_targets(targets)
        loss = ctc_loss(
            logits.log_softmax(dim=-1).transpose(0, 1),
            flat_targets,
            feature_lengths,
            batch["target_lengths"].to(device),
        )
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
        return

    optimizer = torch.optim.AdamW(model.ctc_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_valid_per: float | None = None
    best_valid_epoch: int | None = None
    best_checkpoint_path = output_dir / "best_head.pt"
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
    ]
    early_stop_reason = ""

    for epoch in range(args.epochs):
        model.train()
        model.encoder.eval()
        for batch_idx, batch in enumerate(train_loader):
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, feature_lengths = model(inputs, lengths)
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
            torch.nn.utils.clip_grad_norm_(model.ctc_head.parameters(), args.grad_clip)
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
                torch.save(model.ctc_head.state_dict(), best_checkpoint_path)
        with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)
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

    with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)

    if args.test_best_checkpoint and best_checkpoint_path.exists():
        model.ctc_head.load_state_dict(torch.load(best_checkpoint_path, map_location=device), strict=True)

    test_metrics, prediction_rows = evaluate(model, test_loader, device, id_to_token, eos_id, args.max_eval_batches)
    test_per = finite_float(test_metrics["per"])
    if test_per is None:
        verdict = "blocked"
    elif test_per < args.success_per or (args.baseline_per - test_per) >= args.success_delta:
        verdict = "pass"
    else:
        verdict = "fail"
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
            "baseline_per": args.baseline_per,
            "success_per": args.success_per,
            "success_delta": args.success_delta,
            "verdict": verdict,
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--avhubert-root", required=True)
    parser.add_argument("--checkpoint-path", required=True)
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
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--blank-bias", type=float, default=0.0)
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
    parser.add_argument("--save-best-checkpoint", action="store_true")
    parser.add_argument("--test-best-checkpoint", action="store_true")
    parser.add_argument("--disable-collapse-stop", action="store_true")
    parser.add_argument("--collapse-check-epoch", type=int, default=2)
    parser.add_argument("--stop-short-hyp-rate", type=float, default=0.50)
    parser.add_argument("--baseline-per", type=float, default=0.7646658980800884)
    parser.add_argument("--success-per", type=float, default=0.60)
    parser.add_argument("--success-delta", type=float, default=0.15)
    return parser.parse_args()


if __name__ == "__main__":
    main()
