#!/usr/bin/env python3
"""R10 custom Chinese-LiPS character-only VSR baseline.

This runner trains a visual-only character CTC model on Chinese-LiPS processed
lip videos. It is intentionally simple, but unlike R03 it evaluates held-out
splits and writes comparison artifacts for the campaign.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import nn


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
SPLIT_FILES = {
    "train": ("meta_train.csv", "processed_train.zip", "processed_train"),
    "valid": ("meta_valid.csv", "processed_val.zip", "processed_val"),
    "test": ("meta_test.csv", "processed_test.zip", "processed_test"),
}


@dataclass
class Sample:
    sample_id: str
    split: str
    text: str
    cjk_text: str
    video_zip_member: str
    text_len: int


@dataclass
class TensorSample:
    meta: Sample
    frames: torch.Tensor
    input_len: int
    target: torch.Tensor


class VisualCTC(nn.Module):
    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        hidden_dim: int,
        temporal_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.frame_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.temporal = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=temporal_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if temporal_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.frame_encoder(x)
        contextual, _ = self.temporal(encoded)
        return self.classifier(contextual)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def serializable_args(args: argparse.Namespace) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def cjk_only(text: str) -> str:
    return "".join(CJK_RE.findall(text))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def split_limit(args: argparse.Namespace, split: str) -> int:
    return {
        "train": args.train_limit,
        "valid": args.valid_limit,
        "test": args.test_limit,
    }[split]


def select_samples(
    dataset_root: Path,
    split: str,
    limit: int,
    min_chars: int,
    max_chars: int,
    seed: int,
) -> list[Sample]:
    meta_name, _, prefix = SPLIT_FILES[split]
    rows = read_rows(dataset_root / meta_name)
    eligible: list[Sample] = []
    for row in rows:
        cjk_text = cjk_only(row.get("TEXT", ""))
        if min_chars <= len(cjk_text) <= max_chars:
            sample_id = row["ID"]
            eligible.append(
                Sample(
                    sample_id=sample_id,
                    split=split,
                    text=row.get("TEXT", ""),
                    cjk_text=cjk_text,
                    video_zip_member=f"{prefix}/{sample_id}.mp4",
                    text_len=len(cjk_text),
                )
            )
    rng = random.Random(seed + {"train": 0, "valid": 1, "test": 2}[split])
    rng.shuffle(eligible)
    selected = eligible[:limit]
    if len(selected) < limit:
        raise SystemExit(f"{split}: only found {len(selected)} eligible samples; requested {limit}")
    return selected


def build_vocab(dataset_root: Path, vocab_source: str, selected: dict[str, list[Sample]]) -> tuple[dict[str, int], dict[int, str]]:
    if vocab_source == "selected":
        texts = [sample.cjk_text for samples in selected.values() for sample in samples]
    elif vocab_source == "train":
        texts = [cjk_only(row.get("TEXT", "")) for row in read_rows(dataset_root / "meta_train.csv")]
    elif vocab_source == "all_metadata":
        texts = []
        for split in ("train", "valid", "test"):
            meta_name, _, _ = SPLIT_FILES[split]
            texts.extend(cjk_only(row.get("TEXT", "")) for row in read_rows(dataset_root / meta_name))
    else:
        raise ValueError(f"unknown vocab_source: {vocab_source}")
    chars = sorted({char for text in texts for char in text})
    char_to_idx = {char: idx + 1 for idx, char in enumerate(chars)}
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}
    idx_to_char[0] = "<blank>"
    return char_to_idx, idx_to_char


def extract_video_member(zip_path: Path, archive: zipfile.ZipFile, member: str, dst_dir: Path) -> Path:
    if member not in archive.namelist():
        raise FileNotFoundError(f"{member} not found in {zip_path}")
    out_path = dst_dir / Path(member).name
    with archive.open(member) as src, out_path.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return out_path


def video_to_frames(video_path: Path, frame_size: int, max_frames: int, fps: int) -> tuple[torch.Tensor, int]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale={frame_size}:{frame_size},format=gray",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_area = frame_size * frame_size
    raw = proc.stdout
    actual_frames = len(raw) // frame_area
    if actual_frames == 0:
        raise RuntimeError(f"ffmpeg produced no frames for {video_path}")
    usable = raw[: actual_frames * frame_area]
    tensor = torch.frombuffer(bytearray(usable), dtype=torch.uint8).float()
    tensor = tensor.reshape(actual_frames, frame_area) / 255.0
    if actual_frames >= max_frames:
        tensor = tensor[:max_frames]
        actual_frames = max_frames
    else:
        pad = torch.zeros(max_frames - actual_frames, frame_area)
        tensor = torch.cat([tensor, pad], dim=0)
    return tensor, actual_frames


def materialize_split(
    dataset_root: Path,
    split: str,
    samples: list[Sample],
    char_to_idx: dict[str, int],
    args: argparse.Namespace,
    tmp_dir: Path,
) -> tuple[list[TensorSample], list[dict[str, object]]]:
    _, zip_name, _ = SPLIT_FILES[split]
    tensor_samples: list[TensorSample] = []
    skipped: list[dict[str, object]] = []
    with zipfile.ZipFile(dataset_root / zip_name) as archive:
        names = set(archive.namelist())
        for sample in samples:
            missing_chars = sorted({char for char in sample.cjk_text if char not in char_to_idx})
            if missing_chars:
                skipped.append({"id": sample.sample_id, "split": split, "reason": "oov_chars", "chars": missing_chars})
                continue
            if len(sample.cjk_text) > args.max_frames:
                skipped.append(
                    {
                        "id": sample.sample_id,
                        "split": split,
                        "reason": "target_longer_than_max_frames",
                        "target_chars": len(sample.cjk_text),
                        "max_frames": args.max_frames,
                    }
                )
                continue
            if sample.video_zip_member not in names:
                skipped.append({"id": sample.sample_id, "split": split, "reason": "missing_video"})
                continue
            video = extract_video_member(dataset_root / zip_name, archive, sample.video_zip_member, tmp_dir)
            frames, input_len = video_to_frames(video, args.frame_size, args.max_frames, args.fps)
            video.unlink(missing_ok=True)
            target = torch.tensor([char_to_idx[char] for char in sample.cjk_text], dtype=torch.long)
            tensor_samples.append(TensorSample(sample, frames, input_len, target))
    return tensor_samples, skipped


def batch_iter(samples: list[TensorSample], batch_size: int, shuffle: bool, seed: int, epoch: int) -> Iterable[list[TensorSample]]:
    indices = list(range(len(samples)))
    if shuffle:
        rng = random.Random(seed + epoch)
        rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [samples[idx] for idx in indices[start : start + batch_size]]


def collate_batch(batch: list[TensorSample], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    frames = torch.stack([item.frames for item in batch]).to(device)
    input_lengths = torch.tensor([item.input_len for item in batch], dtype=torch.long).to(device)
    targets = torch.cat([item.target for item in batch]).to(device)
    target_lengths = torch.tensor([len(item.target) for item in batch], dtype=torch.long).to(device)
    input_lengths = torch.maximum(input_lengths, target_lengths)
    return frames, input_lengths, targets, target_lengths


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_item in enumerate(ref, start=1):
        curr = [i]
        for j, hyp_item in enumerate(hyp, start=1):
            cost = 0 if ref_item == hyp_item else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def error_rate(ref: Iterable[str], hyp: Iterable[str]) -> float:
    ref_list = list(ref)
    hyp_list = list(hyp)
    if not ref_list:
        return 0.0 if not hyp_list else 1.0
    return edit_distance(ref_list, hyp_list) / len(ref_list)


def greedy_decode(logits: torch.Tensor, idx_to_char: dict[int, str]) -> list[str]:
    predictions = logits.argmax(dim=-1).cpu().tolist()
    decoded: list[str] = []
    for sequence in predictions:
        chars: list[str] = []
        prev = 0
        for idx in sequence:
            if idx != 0 and idx != prev:
                chars.append(idx_to_char[idx])
            prev = idx
        decoded.append("".join(chars))
    return decoded


def evaluate(
    model: nn.Module,
    samples: list[TensorSample],
    idx_to_char: dict[int, str],
    batch_size: int,
    device: torch.device,
    split: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    model.eval()
    rows: list[dict[str, object]] = []
    total_edits = 0
    total_chars = 0
    with torch.no_grad():
        for batch in batch_iter(samples, batch_size, shuffle=False, seed=0, epoch=0):
            frames, _, _, _ = collate_batch(batch, device)
            decoded = greedy_decode(model(frames), idx_to_char)
            for item, prediction in zip(batch, decoded):
                ref = item.meta.cjk_text
                edits = edit_distance(list(ref), list(prediction))
                total_edits += edits
                total_chars += len(ref)
                rows.append(
                    {
                        "split": split,
                        "id": item.meta.sample_id,
                        "reference": ref,
                        "prediction": prediction,
                        "edits": edits,
                        "ref_chars": len(ref),
                        "cer": edits / len(ref) if ref else 0.0,
                    }
                )
    metrics = {
        "split": split,
        "sample_count": len(samples),
        "total_edits": total_edits,
        "total_ref_chars": total_chars,
        "cer": total_edits / total_chars if total_chars else None,
    }
    return metrics, rows


def snapshot_environment() -> dict[str, object]:
    torch_info: dict[str, object] = {
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        torch_info["gpu0"] = torch.cuda.get_device_name(0)
    return {
        "timestamp_unix": time.time(),
        "host": socket.gethostname(),
        "user": os.environ.get("USER"),
        "cwd": os.getcwd(),
        "python": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch": torch_info,
    }


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, object]:
    run_dir = args.output_root / "R10_char_only_baseline"
    ensure_dir(run_dir)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    selected = {
        split: select_samples(
            args.dataset_root,
            split,
            split_limit(args, split),
            args.min_chars,
            args.max_chars,
            args.seed,
        )
        for split in ("train", "valid", "test")
    }
    char_to_idx, idx_to_char = build_vocab(args.dataset_root, args.vocab_source, selected)
    write_json(run_dir / "selected_samples.json", {split: [asdict(item) for item in items] for split, items in selected.items()})
    write_json(run_dir / "vocab.json", {"blank": 0, "vocab_source": args.vocab_source, "char_to_idx": char_to_idx, "idx_to_char": idx_to_char})
    write_json(run_dir / "config.json", serializable_args(args))

    skipped: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="r10_chinese_lips_") as tmp:
        tmp_dir = Path(tmp)
        train_samples, train_skipped = materialize_split(args.dataset_root, "train", selected["train"], char_to_idx, args, tmp_dir)
        valid_samples, valid_skipped = materialize_split(args.dataset_root, "valid", selected["valid"], char_to_idx, args, tmp_dir)
        test_samples, test_skipped = materialize_split(args.dataset_root, "test", selected["test"], char_to_idx, args, tmp_dir)
        skipped.extend(train_skipped + valid_skipped + test_skipped)

    if not train_samples or not valid_samples or not test_samples:
        raise SystemExit("materialized split is empty; cannot train/evaluate")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = VisualCTC(
        input_dim=args.frame_size * args.frame_size,
        vocab_size=len(char_to_idx) + 1,
        hidden_dim=args.hidden_dim,
        temporal_layers=args.temporal_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    log_rows: list[dict[str, object]] = []
    start = time.time()
    initial_loss: float | None = None
    final_loss: float | None = None
    best_valid_cer: float | None = None
    best_epoch: int | None = None
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        for batch in batch_iter(train_samples, args.batch_size, shuffle=True, seed=args.seed, epoch=epoch):
            frames, input_lengths, targets, target_lengths = collate_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(frames)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = loss_fn(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            loss_value = float(loss.detach().cpu().item())
            epoch_loss += loss_value
            batch_count += 1
        mean_loss = epoch_loss / max(batch_count, 1)
        if initial_loss is None:
            initial_loss = mean_loss
        final_loss = mean_loss

        should_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs
        valid_cer = None
        if should_eval:
            valid_metrics, _ = evaluate(model, valid_samples, idx_to_char, args.eval_batch_size, device, "valid")
            valid_cer = valid_metrics["cer"]
            if isinstance(valid_cer, float) and (best_valid_cer is None or valid_cer < best_valid_cer):
                best_valid_cer = valid_cer
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs or should_eval:
            log_rows.append(
                {
                    "epoch": epoch,
                    "mean_train_loss": mean_loss,
                    "valid_cer": valid_cer,
                    "batch_count": batch_count,
                    "grad_norm_last": float(grad_norm.detach().cpu().item())
                    if isinstance(grad_norm, torch.Tensor)
                    else float(grad_norm),
                }
            )

    if best_state is not None and args.restore_best_valid:
        model.load_state_dict(best_state)

    split_metrics: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for split, split_samples in (("train", train_samples), ("valid", valid_samples), ("test", test_samples)):
        metrics, rows = evaluate(model, split_samples, idx_to_char, args.eval_batch_size, device, split)
        split_metrics.append(metrics)
        prediction_rows.extend(rows)

    checkpoint_path = run_dir / "char_only_ctc_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "char_to_idx": char_to_idx,
            "idx_to_char": idx_to_char,
            "args": serializable_args(args),
            "best_epoch": best_epoch,
            "best_valid_cer": best_valid_cer,
        },
        checkpoint_path,
    )

    write_csv(run_dir / "training_log.csv", log_rows, ["epoch", "mean_train_loss", "valid_cer", "batch_count", "grad_norm_last"])
    write_csv(run_dir / "predictions.csv", prediction_rows, ["split", "id", "reference", "prediction", "edits", "ref_chars", "cer"])
    write_csv(run_dir / "metrics.csv", split_metrics, ["split", "sample_count", "total_edits", "total_ref_chars", "cer"])
    write_json(run_dir / "predictions.json", prediction_rows)
    write_json(run_dir / "skipped_samples.json", skipped)
    write_json(run_dir / "environment_snapshot.json", snapshot_environment())

    elapsed = time.time() - start
    loss_decrease = (initial_loss - final_loss) if initial_loss is not None and final_loss is not None else None
    loss_decrease_ratio = (loss_decrease / initial_loss) if loss_decrease is not None and initial_loss else None
    metrics_json = {
        "run_id": "R10_char_only_baseline",
        "variant": "custom_chinese_lips_character_only_ctc",
        "dataset": "BAAI/Chinese-LiPS",
        "split_policy": "official split with deterministic capped sample selection",
        "limits": {
            "train": args.train_limit,
            "valid": args.valid_limit,
            "test": args.test_limit,
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
        },
        "seed": args.seed,
        "device": str(device),
        "vocab_size_including_blank": len(char_to_idx) + 1,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_decrease": loss_decrease,
        "loss_decrease_ratio": loss_decrease_ratio,
        "best_valid_cer": best_valid_cer,
        "best_epoch": best_epoch,
        "split_metrics": split_metrics,
        "skipped_count": len(skipped),
        "elapsed_sec": elapsed,
        "checkpoint_path": str(checkpoint_path),
        "metrics_csv": str(run_dir / "metrics.csv"),
        "predictions_csv": str(run_dir / "predictions.csv"),
        "training_log_path": str(run_dir / "training_log.csv"),
        "verdict": "pass" if len(skipped) == 0 and best_valid_cer is not None else "review",
        "claim_boundary": "Custom Chinese-LiPS character-only baseline for the exact capped split. Do not compare against full-dataset baselines unless rerun without caps.",
    }
    write_json(run_dir / "metrics.json", metrics_json)

    command = " ".join([Path(sys.executable).name, *sys.argv])
    execution_log = [
        "# R10 Character-Only Baseline Execution Log",
        "",
        "- run_id: R10_char_only_baseline",
        "- variant: custom_chinese_lips_character_only_ctc",
        f"- command: `{command}`",
        f"- dataset_root: `{args.dataset_root}`",
        f"- output_dir: `{run_dir}`",
        f"- device: {device}",
        f"- train/valid/test limits: {args.train_limit}/{args.valid_limit}/{args.test_limit}",
        f"- epochs: {args.epochs}",
        f"- initial_loss: {initial_loss}",
        f"- final_loss: {final_loss}",
        f"- best_valid_cer: {best_valid_cer}",
        f"- best_epoch: {best_epoch}",
        f"- verdict: {metrics_json['verdict']}",
        "",
        "## Boundary",
        "",
        "This run is comparison-ready only for the recorded capped split and evaluator. For full Chinese-LiPS claims, rerun with full train/valid/test or an explicit full-data protocol.",
        "",
    ]
    (run_dir / "execution_log.md").write_text("\n".join(execution_log), encoding="utf-8")
    return metrics_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--valid-limit", type=int, default=128)
    parser.add_argument("--test-limit", type=int, default=128)
    parser.add_argument("--min-chars", type=int, default=3)
    parser.add_argument("--max-chars", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--vocab-source", choices=["selected", "train", "all_metadata"], default="train")
    parser.add_argument("--frame-size", type=int, default=32)
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--temporal-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--restore-best-valid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = run(args)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
