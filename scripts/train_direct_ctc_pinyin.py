#!/usr/bin/env python3
"""Train a small direct CTC pinyin recognizer on Chinese-LiPS face videos."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from score_pinyin_predictions import edit_distance


VIDEO_SUBDIR = Path("chinese_lips_pinyin") / "chinese_lips_video_seg24s"


@dataclass
class Sample:
    sample_id: str
    split: str
    video_path: str
    reference_pinyin: str
    token_ids: list[int]
    frame_count: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_refs(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_vocab(rows: list[dict[str, str]], train_split: str, vocab_source: str) -> tuple[dict[str, int], list[str]]:
    if vocab_source == "train":
        vocab_rows = [row for row in rows if row["split"] == train_split]
    elif vocab_source == "all":
        vocab_rows = rows
    else:
        raise ValueError(f"unknown vocab_source: {vocab_source}")
    vocab = sorted(
        {
            token
            for row in vocab_rows
            for token in row["reference_pinyin"].split()
        }
    )
    token_to_id = {token: idx + 1 for idx, token in enumerate(vocab)}
    id_to_token = ["<blank>"] + vocab
    return token_to_id, id_to_token


def load_video(path: Path, frame_size: int, max_frames: int) -> torch.Tensor:
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless required. Run with uv --with opencv-python-headless.") from exc

    cap = cv2.VideoCapture(str(path))
    frames: list[torch.Tensor] = []
    ok = True
    while ok:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] != frame_size or gray.shape[1] != frame_size:
            gray = cv2.resize(gray, (frame_size, frame_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(gray).float().div_(255.0).sub_(0.5).div_(0.5).unsqueeze(0)
        frames.append(tensor)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"No frames read from {path}")
    return torch.stack(frames, dim=0)


def make_samples(
    rows: list[dict[str, str]],
    data_root: Path,
    token_to_id: dict[str, int],
    splits: set[str],
) -> list[Sample]:
    samples: list[Sample] = []
    for row in rows:
        if row["split"] not in splits:
            continue
        tokens = row["reference_pinyin"].split()
        missing = [token for token in tokens if token not in token_to_id]
        if missing:
            raise ValueError(
                f"{row['sample_id']} has {len(missing)} tokens outside train vocab: {sorted(set(missing))[:8]}"
            )
        video_path = data_root / VIDEO_SUBDIR / f"{row['sample_id']}.mp4"
        if not video_path.exists():
            raise FileNotFoundError(video_path)
        samples.append(
            Sample(
                sample_id=row["sample_id"],
                split=row["split"],
                video_path=str(video_path),
                reference_pinyin=row["reference_pinyin"],
                token_ids=[token_to_id[token] for token in tokens],
                frame_count=0,
            )
        )
    return samples


class VideoPinyinDataset(Dataset):
    def __init__(self, samples: list[Sample], frame_size: int, max_frames: int) -> None:
        self.samples = samples
        self.frame_size = frame_size
        self.max_frames = max_frames
        self.cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        sample = self.samples[idx]
        video = self.cache.get(sample.sample_id)
        if video is None:
            video = load_video(Path(sample.video_path), self.frame_size, self.max_frames)
            self.cache[sample.sample_id] = video
        return {
            "sample": sample,
            "video": video,
            "target": torch.tensor(sample.token_ids, dtype=torch.long),
        }


def collate(batch: list[dict[str, object]]) -> dict[str, object]:
    videos = [item["video"] for item in batch]
    targets = [item["target"] for item in batch]
    samples = [item["sample"] for item in batch]
    input_lengths = torch.tensor([video.shape[0] for video in videos], dtype=torch.long)
    target_lengths = torch.tensor([target.shape[0] for target in targets], dtype=torch.long)
    padded = pad_sequence(videos, batch_first=True)
    flat_targets = torch.cat(targets)
    return {
        "samples": samples,
        "videos": padded,
        "input_lengths": input_lengths,
        "targets": flat_targets,
        "target_lengths": target_lengths,
    }


class DirectCtcModel(nn.Module):
    def __init__(self, vocab_size: int, feature_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(96, feature_dim)
        self.rnn = nn.GRU(
            input_size=feature_dim + 2,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = videos.shape
        x = videos.reshape(batch * frames, channels, height, width)
        x = self.frontend(x).flatten(1)
        x = self.proj(x).reshape(batch, frames, -1)
        pos = torch.linspace(-1.0, 1.0, frames, device=videos.device, dtype=x.dtype)
        pos = pos[None, :, None].expand(batch, frames, 1)
        x = torch.cat([x, pos, pos.square()], dim=-1)
        x, _ = self.rnn(x)
        return self.classifier(x)


def collapse_ctc(ids: list[int], blank_id: int = 0) -> list[int]:
    out: list[int] = []
    last = None
    for token in ids:
        if token != blank_id and token != last:
            out.append(token)
        last = token
    return out


def decode_batch(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    id_to_token: list[str],
    blank_penalty: float = 0.0,
) -> list[str]:
    if blank_penalty:
        logits = logits.clone()
        logits[:, :, 0] -= blank_penalty
    pred_ids = logits.argmax(dim=-1).detach().cpu()
    outputs: list[str] = []
    for row, length in zip(pred_ids, lengths.tolist(), strict=True):
        collapsed = collapse_ctc([int(token) for token in row[:length].tolist()])
        outputs.append(" ".join(id_to_token[token] for token in collapsed if token < len(id_to_token)))
    return outputs


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    id_to_token: list[str],
    blank_penalty: float = 0.0,
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, object]]:
    model.eval()
    total_edits = 0
    total_ref = 0
    exact = 0
    rows: list[dict[str, object]] = []
    blank_frames = 0
    total_frames = 0
    with torch.no_grad():
        for batch in loader:
            videos = batch["videos"].to(device)
            lengths = batch["input_lengths"]
            logits = model(videos)
            predictions = decode_batch(logits, lengths, id_to_token, blank_penalty)
            if blank_penalty:
                logits_for_argmax = logits.clone()
                logits_for_argmax[:, :, 0] -= blank_penalty
            else:
                logits_for_argmax = logits
            argmax = logits_for_argmax.argmax(dim=-1).detach().cpu()
            for row, length in zip(argmax, lengths.tolist(), strict=True):
                blank_frames += int((row[:length] == 0).sum().item())
                total_frames += int(length)
            for sample, prediction in zip(batch["samples"], predictions, strict=True):
                ref_tokens = sample.reference_pinyin.split()
                hyp_tokens = prediction.split()
                edits = edit_distance(ref_tokens, hyp_tokens)
                total_edits += edits
                total_ref += len(ref_tokens)
                exact += int(ref_tokens == hyp_tokens)
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "split": sample.split,
                        "reference_pinyin": sample.reference_pinyin,
                        "prediction_pinyin": prediction,
                        "edits": edits,
                        "ref_tokens": len(ref_tokens),
                        "hyp_tokens": len(hyp_tokens),
                        "per": edits / len(ref_tokens) if ref_tokens else 0.0,
                        "sequence_exact": ref_tokens == hyp_tokens,
                    }
                )
    metrics = {
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref,
        "per": total_edits / total_ref if total_ref else None,
        "syllable_accuracy": 1.0 - (total_edits / total_ref) if total_ref else None,
        "sequence_exact_rate": exact / len(rows) if rows else None,
    }
    diagnostics = {
        "blank_argmax_frac": blank_frames / total_frames if total_frames else None,
        "total_frames": total_frames,
        "mean_ref_len": total_ref / len(rows) if rows else None,
        "mean_hyp_len": sum(int(row["hyp_tokens"]) for row in rows) / len(rows) if rows else None,
    }
    return metrics, rows, diagnostics


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(rows[0].keys()) if rows else ["sample_id"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--refs-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="train")
    parser.add_argument("--vocab-source", choices=["train", "all"], default="train")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--frame-size", type=int, default=64)
    parser.add_argument("--max-frames", type=int, default=1200)
    parser.add_argument("--feature-dim", type=int, default=192)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--blank-bias", type=float, default=-2.0)
    parser.add_argument("--decode-blank-penalty", type=float, default=0.0)
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_refs(Path(args.refs_csv))
    token_to_id, id_to_token = build_vocab(rows, args.train_split, args.vocab_source)
    samples = make_samples(rows, Path(args.data_root), token_to_id, {args.train_split, args.eval_split})
    train_samples = [sample for sample in samples if sample.split == args.train_split]
    eval_samples = [sample for sample in samples if sample.split == args.eval_split]
    if not train_samples or not eval_samples:
        raise SystemExit("No train/eval samples selected")

    train_set = VideoPinyinDataset(train_samples, args.frame_size, args.max_frames)
    eval_set = VideoPinyinDataset(eval_samples, args.frame_size, args.max_frames)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    eval_loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model = DirectCtcModel(
        vocab_size=len(id_to_token),
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    with torch.no_grad():
        model.classifier.bias[0] = args.blank_bias
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = vars(args) | {
        "vocab_size_with_blank": len(id_to_token),
        "train_sample_count": len(train_samples),
        "eval_sample_count": len(eval_samples),
        "train_token_count": sum(len(sample.token_ids) for sample in train_samples),
        "train_unique_syllables": len(id_to_token) - 1,
        "model_parameters": sum(param.numel() for param in model.parameters()),
        "device_resolved": str(device),
        "init_checkpoint": args.init_checkpoint,
        "decode_blank_penalty": args.decode_blank_penalty,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "vocab.json").write_text(
        json.dumps({"token_to_id": token_to_id, "id_to_token": id_to_token}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for sample in train_samples + eval_samples:
            handle.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")

    if args.eval_only:
        metrics, pred_rows, diagnostics = evaluate(model, eval_loader, device, id_to_token, args.decode_blank_penalty)
        metrics.update(
            {
                "checkpoint": args.init_checkpoint,
                "seed": args.seed,
                "train_split": args.train_split,
                "eval_split": args.eval_split,
                "vocab_size_with_blank": len(id_to_token),
                "train_unique_syllables": len(id_to_token) - 1,
                "model_parameters": config["model_parameters"],
                "decode_blank_penalty": args.decode_blank_penalty,
                **diagnostics,
            }
        )
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        write_csv(output_dir / "pinyin_predictions.csv", pred_rows)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return

    best_per = float("inf")
    best_epoch = -1
    log_rows: list[dict[str, object]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            videos = batch["videos"].to(device)
            targets = batch["targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(videos)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics, _, diagnostics = evaluate(model, eval_loader, device, id_to_token, args.decode_blank_penalty)
        epoch_row = {
            "epoch": epoch,
            "loss": sum(losses) / len(losses),
            "eval_per": metrics["per"],
            "sequence_exact_rate": metrics["sequence_exact_rate"],
            "blank_argmax_frac": diagnostics["blank_argmax_frac"],
            "mean_hyp_len": diagnostics["mean_hyp_len"],
        }
        log_rows.append(epoch_row)
        if metrics["per"] is not None and float(metrics["per"]) < best_per:
            best_per = float(metrics["per"])
            best_epoch = epoch
            torch.save({"model_state": model.state_dict(), "config": config, "epoch": epoch}, output_dir / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps(epoch_row, ensure_ascii=False), flush=True)

    torch.save({"model_state": model.state_dict(), "config": config, "epoch": args.epochs}, output_dir / "last.pt")
    write_csv(output_dir / "training_log.csv", log_rows)
    if (output_dir / "best.pt").exists():
        checkpoint = torch.load(output_dir / "best.pt", map_location=device)
        model.load_state_dict(checkpoint["model_state"])
    metrics, pred_rows, diagnostics = evaluate(model, eval_loader, device, id_to_token, args.decode_blank_penalty)
    metrics.update(
        {
            "best_epoch": best_epoch,
            "best_per": best_per,
            "checkpoint": "best.pt",
            "seed": args.seed,
            "train_split": args.train_split,
            "eval_split": args.eval_split,
            "vocab_size_with_blank": len(id_to_token),
            "train_unique_syllables": len(id_to_token) - 1,
            "model_parameters": config["model_parameters"],
            "decode_blank_penalty": args.decode_blank_penalty,
            **diagnostics,
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(output_dir / "pinyin_predictions.csv", pred_rows)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
