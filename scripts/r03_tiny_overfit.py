#!/usr/bin/env python3
"""R03 tiny-overfit smoke runner for Chinese-LiPS.

This is a deliberately small character-only visual CTC baseline used only to
test the training path. It is not a comparison-ready baseline and must not be
used as performance evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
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


@dataclass
class Sample:
    sample_id: str
    split: str
    text: str
    cjk_text: str
    video_zip_member: str
    text_len: int


class TinyVisualCTC(nn.Module):
    def __init__(self, input_dim: int, vocab_size: int, hidden_dim: int) -> None:
        super().__init__()
        self.frame_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.temporal = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.classifier = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.frame_encoder(x)
        contextual, _ = self.temporal(encoded)
        return self.classifier(contextual)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cjk_only(text: str) -> str:
    return "".join(CJK_RE.findall(text))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select_samples(dataset_root: Path, count: int, min_chars: int, max_chars: int) -> list[Sample]:
    rows = read_rows(dataset_root / "meta_train.csv")
    selected: list[Sample] = []
    for row in rows:
        text = row.get("TEXT", "")
        cjk_text = cjk_only(text)
        if min_chars <= len(cjk_text) <= max_chars:
            sample_id = row["ID"]
            selected.append(
                Sample(
                    sample_id=sample_id,
                    split="train",
                    text=text,
                    cjk_text=cjk_text,
                    video_zip_member=f"processed_train/{sample_id}.mp4",
                    text_len=len(cjk_text),
                )
            )
        if len(selected) >= count:
            break
    if len(selected) < count:
        raise SystemExit(f"Only found {len(selected)} eligible samples; requested {count}")
    return selected


def extract_video_member(zip_path: Path, member: str, dst_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path) as archive:
        if member not in archive.namelist():
            raise FileNotFoundError(member)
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


def build_vocab(samples: list[Sample]) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted({char for sample in samples for char in sample.cjk_text})
    char_to_idx = {char: idx + 1 for idx, char in enumerate(chars)}
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}
    idx_to_char[0] = "<blank>"
    return char_to_idx, idx_to_char


def encode_targets(samples: list[Sample], char_to_idx: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    labels: list[int] = []
    lengths: list[int] = []
    for sample in samples:
        encoded = [char_to_idx[char] for char in sample.cjk_text]
        labels.extend(encoded)
        lengths.append(len(encoded))
    return torch.tensor(labels, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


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


def train(args: argparse.Namespace) -> dict[str, object]:
    output_root = args.output_root
    ensure_dir(output_root)
    run_dir = output_root / "R03_tiny_overfit"
    ensure_dir(run_dir)

    samples = select_samples(args.dataset_root, args.sample_count, args.min_chars, args.max_chars)
    char_to_idx, idx_to_char = build_vocab(samples)
    write_json(run_dir / "selected_samples.json", [asdict(sample) for sample in samples])
    write_json(run_dir / "vocab.json", {"blank": 0, "char_to_idx": char_to_idx, "idx_to_char": idx_to_char})

    frames: list[torch.Tensor] = []
    input_lengths: list[int] = []
    with tempfile.TemporaryDirectory(prefix="r03_chinese_lips_") as tmp:
        tmp_dir = Path(tmp)
        for sample in samples:
            video = extract_video_member(args.dataset_root / "processed_train.zip", sample.video_zip_member, tmp_dir)
            frame_tensor, actual_frames = video_to_frames(video, args.frame_size, args.max_frames, args.fps)
            frames.append(frame_tensor)
            input_lengths.append(actual_frames)

    x = torch.stack(frames)
    targets, target_lengths = encode_targets(samples, char_to_idx)
    input_lengths_tensor = torch.tensor(input_lengths, dtype=torch.long).clamp(min=target_lengths.max().item())

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = TinyVisualCTC(args.frame_size * args.frame_size, len(char_to_idx) + 1, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    x = x.to(device)
    targets = targets.to(device)
    input_lengths_tensor = input_lengths_tensor.to(device)
    target_lengths = target_lengths.to(device)

    log_rows: list[dict[str, object]] = []
    initial_loss: float | None = None
    final_loss = 0.0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
        loss = loss_fn(log_probs, targets, input_lengths_tensor, target_lengths)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        loss_value = float(loss.detach().cpu().item())
        if initial_loss is None:
            initial_loss = loss_value
        final_loss = loss_value
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            log_rows.append(
                {
                    "epoch": epoch,
                    "loss": loss_value,
                    "grad_norm": float(grad_norm.detach().cpu().item())
                    if isinstance(grad_norm, torch.Tensor)
                    else float(grad_norm),
                }
            )

    model.eval()
    with torch.no_grad():
        logits = model(x)
        decoded = greedy_decode(logits, idx_to_char)
    prediction_rows = []
    cers = []
    for sample, prediction in zip(samples, decoded):
        cer = error_rate(sample.cjk_text, prediction)
        cers.append(cer)
        prediction_rows.append(
            {
                "id": sample.sample_id,
                "reference": sample.cjk_text,
                "prediction": prediction,
                "cer": cer,
            }
        )

    checkpoint_path = run_dir / "tiny_ctc_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "char_to_idx": char_to_idx,
            "idx_to_char": idx_to_char,
            "args": vars(args),
        },
        checkpoint_path,
    )

    with (run_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "loss", "grad_norm"])
        writer.writeheader()
        writer.writerows(log_rows)

    write_json(run_dir / "predictions.json", prediction_rows)
    elapsed = time.time() - start
    loss_decrease = (initial_loss - final_loss) if initial_loss is not None else 0.0
    loss_decrease_ratio = (loss_decrease / initial_loss) if initial_loss else 0.0
    metrics = {
        "run_id": "R03_tiny_overfit",
        "variant": "custom_minimal_chinese_lips_character_ctc_smoke",
        "dataset": "BAAI/Chinese-LiPS",
        "split": "tiny train subset only",
        "sample_count": len(samples),
        "epochs": args.epochs,
        "device": str(device),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_decrease": loss_decrease,
        "loss_decrease_ratio": loss_decrease_ratio,
        "mean_train_cer": sum(cers) / len(cers),
        "min_train_cer": min(cers),
        "max_train_cer": max(cers),
        "elapsed_sec": elapsed,
        "checkpoint_path": str(checkpoint_path),
        "predictions_path": str(run_dir / "predictions.json"),
        "training_log_path": str(run_dir / "training_log.csv"),
        "verdict": "pass" if loss_decrease_ratio >= args.min_loss_decrease_ratio else "review",
        "claim_boundary": "Smoke only. This is not a comparison-ready baseline and not performance evidence.",
    }
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "environment_snapshot.json", snapshot_environment())

    command = " ".join([Path(sys.executable).name, *sys.argv])
    execution_log = [
        "# R03 Tiny Overfit Execution Log",
        "",
        f"- run_id: R03_tiny_overfit",
        f"- variant: custom_minimal_chinese_lips_character_ctc_smoke",
        f"- command: `{command}`",
        f"- dataset_root: `{args.dataset_root}`",
        f"- output_dir: `{run_dir}`",
        f"- device: {device}",
        f"- sample_count: {len(samples)}",
        f"- initial_loss: {initial_loss}",
        f"- final_loss: {final_loss}",
        f"- loss_decrease_ratio: {loss_decrease_ratio}",
        f"- mean_train_cer: {metrics['mean_train_cer']}",
        f"- verdict: {metrics['verdict']}",
        "",
        "## Boundary",
        "",
        "This run proves only that a tiny visual character CTC training path can load Chinese-LiPS frames, optimize, save a checkpoint, and export predictions. It is not R10 baseline evidence.",
        "",
    ]
    (run_dir / "execution_log.md").write_text("\n".join(execution_log), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--min-chars", type=int, default=3)
    parser.add_argument("--max-chars", type=int, default=10)
    parser.add_argument("--frame-size", type=int, default=32)
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--min-loss-decrease-ratio", type=float, default=0.20)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = train(args)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
