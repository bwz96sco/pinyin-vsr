#!/usr/bin/env python3
"""R20/R30 custom Chinese-LiPS dual-decoder VSR runner.

Runs on the capped R10 sample protocol. R20 trains character + toneless-pinyin
CTC heads. R30 uses the same runner with pinyin loss weight set to 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import socket
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import nn

import r10_char_baseline as base


@dataclass
class DualTensorSample:
    meta: base.Sample
    frames: torch.Tensor
    input_len: int
    char_target: torch.Tensor
    pinyin_target: torch.Tensor
    pinyin_ref: list[str]


class DualVisualCTC(nn.Module):
    def __init__(
        self,
        input_dim: int,
        char_vocab_size: int,
        pinyin_vocab_size: int,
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
        self.char_classifier = nn.Linear(hidden_dim * 2, char_vocab_size)
        self.pinyin_classifier = nn.Linear(hidden_dim * 2, pinyin_vocab_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.frame_encoder(x)
        contextual, _ = self.temporal(encoded)
        return self.char_classifier(contextual), self.pinyin_classifier(contextual)


def import_pypinyin():
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin python scripts/r20_dual_decoder.py ...") from exc
    return Style, lazy_pinyin


def text_to_toneless_pinyin(text: str) -> list[str]:
    Style, lazy_pinyin = import_pypinyin()
    chars = base.cjk_only(text)
    syllables = lazy_pinyin(list(chars), style=Style.NORMAL, strict=False, errors=lambda item: [item])
    return [item.lower().replace("ü", "v").replace("u:", "v") for item in syllables]


def load_selected_samples(path: Path) -> dict[str, list[base.Sample]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    selected: dict[str, list[base.Sample]] = {}
    for split, rows in data.items():
        selected[split] = [base.Sample(**row) for row in rows]
    return selected


def load_char_vocab(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    char_to_idx = {str(k): int(v) for k, v in data["char_to_idx"].items()}
    idx_to_char = {int(k): str(v) for k, v in data["idx_to_char"].items()}
    return char_to_idx, idx_to_char


def build_pinyin_vocab(selected: dict[str, list[base.Sample]]) -> tuple[dict[str, int], dict[int, str]]:
    tokens = sorted({token for samples in selected.values() for sample in samples for token in text_to_toneless_pinyin(sample.cjk_text)})
    token_to_idx = {token: idx + 1 for idx, token in enumerate(tokens)}
    idx_to_token = {idx: token for token, idx in token_to_idx.items()}
    idx_to_token[0] = "<blank>"
    return token_to_idx, idx_to_token


def materialize_split(
    dataset_root: Path,
    split: str,
    samples: list[base.Sample],
    char_to_idx: dict[str, int],
    pinyin_to_idx: dict[str, int],
    args: argparse.Namespace,
    tmp_dir: Path,
) -> tuple[list[DualTensorSample], list[dict[str, object]]]:
    _, zip_name, _ = base.SPLIT_FILES[split]
    tensor_samples: list[DualTensorSample] = []
    skipped: list[dict[str, object]] = []
    with zipfile.ZipFile(dataset_root / zip_name) as archive:
        names = set(archive.namelist())
        for sample in samples:
            pinyin_ref = text_to_toneless_pinyin(sample.cjk_text)
            missing_chars = sorted({char for char in sample.cjk_text if char not in char_to_idx})
            missing_pinyin = sorted({token for token in pinyin_ref if token not in pinyin_to_idx})
            if missing_chars or missing_pinyin:
                skipped.append(
                    {
                        "id": sample.sample_id,
                        "split": split,
                        "reason": "oov",
                        "chars": missing_chars,
                        "pinyin": missing_pinyin,
                    }
                )
                continue
            if len(sample.cjk_text) > args.max_frames or len(pinyin_ref) > args.max_frames:
                skipped.append(
                    {
                        "id": sample.sample_id,
                        "split": split,
                        "reason": "target_longer_than_max_frames",
                        "target_chars": len(sample.cjk_text),
                        "target_pinyin": len(pinyin_ref),
                        "max_frames": args.max_frames,
                    }
                )
                continue
            if sample.video_zip_member not in names:
                skipped.append({"id": sample.sample_id, "split": split, "reason": "missing_video"})
                continue
            video = base.extract_video_member(dataset_root / zip_name, archive, sample.video_zip_member, tmp_dir)
            frames, input_len = base.video_to_frames(video, args.frame_size, args.max_frames, args.fps)
            video.unlink(missing_ok=True)
            char_target = torch.tensor([char_to_idx[char] for char in sample.cjk_text], dtype=torch.long)
            pinyin_target = torch.tensor([pinyin_to_idx[token] for token in pinyin_ref], dtype=torch.long)
            tensor_samples.append(DualTensorSample(sample, frames, input_len, char_target, pinyin_target, pinyin_ref))
    return tensor_samples, skipped


def collate_batch(
    batch: list[DualTensorSample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    frames = torch.stack([item.frames for item in batch]).to(device)
    input_lengths = torch.tensor([item.input_len for item in batch], dtype=torch.long).to(device)
    char_targets = torch.cat([item.char_target for item in batch]).to(device)
    char_lengths = torch.tensor([len(item.char_target) for item in batch], dtype=torch.long).to(device)
    pinyin_targets = torch.cat([item.pinyin_target for item in batch]).to(device)
    pinyin_lengths = torch.tensor([len(item.pinyin_target) for item in batch], dtype=torch.long).to(device)
    input_lengths = torch.maximum(input_lengths, torch.maximum(char_lengths, pinyin_lengths))
    return frames, input_lengths, char_targets, char_lengths, pinyin_targets, pinyin_lengths


def decode_tokens(logits: torch.Tensor, idx_to_token: dict[int, str]) -> list[list[str]]:
    predictions = logits.argmax(dim=-1).cpu().tolist()
    decoded: list[list[str]] = []
    for sequence in predictions:
        tokens: list[str] = []
        prev = 0
        for idx in sequence:
            if idx != 0 and idx != prev:
                tokens.append(idx_to_token[idx])
            prev = idx
        decoded.append(tokens)
    return decoded


def evaluate(
    model: nn.Module,
    samples: list[DualTensorSample],
    idx_to_char: dict[int, str],
    idx_to_pinyin: dict[int, str],
    batch_size: int,
    device: torch.device,
    split: str,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    model.eval()
    char_rows: list[dict[str, object]] = []
    pinyin_rows: list[dict[str, object]] = []
    total_char_edits = 0
    total_chars = 0
    total_pinyin_edits = 0
    total_pinyin = 0
    with torch.no_grad():
        for batch in base.batch_iter(samples, batch_size, shuffle=False, seed=0, epoch=0):
            frames, *_ = collate_batch(batch, device)
            char_logits, pinyin_logits = model(frames)
            char_decoded = base.greedy_decode(char_logits, idx_to_char)
            pinyin_decoded = decode_tokens(pinyin_logits, idx_to_pinyin)
            for item, char_prediction, pinyin_prediction in zip(batch, char_decoded, pinyin_decoded):
                ref = item.meta.cjk_text
                char_edits = base.edit_distance(list(ref), list(char_prediction))
                pinyin_edits = base.edit_distance(item.pinyin_ref, pinyin_prediction)
                total_char_edits += char_edits
                total_chars += len(ref)
                total_pinyin_edits += pinyin_edits
                total_pinyin += len(item.pinyin_ref)
                char_rows.append(
                    {
                        "split": split,
                        "id": item.meta.sample_id,
                        "reference": ref,
                        "prediction": char_prediction,
                        "edits": char_edits,
                        "ref_chars": len(ref),
                        "cer": char_edits / len(ref) if ref else 0.0,
                    }
                )
                pinyin_rows.append(
                    {
                        "split": split,
                        "id": item.meta.sample_id,
                        "reference_pinyin": " ".join(item.pinyin_ref),
                        "prediction_pinyin": " ".join(pinyin_prediction),
                        "edits": pinyin_edits,
                        "ref_tokens": len(item.pinyin_ref),
                        "per": pinyin_edits / len(item.pinyin_ref) if item.pinyin_ref else 0.0,
                    }
                )
    metrics = {
        "split": split,
        "sample_count": len(samples),
        "total_char_edits": total_char_edits,
        "total_ref_chars": total_chars,
        "cer": total_char_edits / total_chars if total_chars else None,
        "total_pinyin_edits": total_pinyin_edits,
        "total_ref_pinyin": total_pinyin,
        "per": total_pinyin_edits / total_pinyin if total_pinyin else None,
    }
    return metrics, char_rows, pinyin_rows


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


def serializable_args(args: argparse.Namespace) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    base.ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, object]:
    run_dir = args.output_root / args.run_id
    base.ensure_dir(run_dir)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    selected = load_selected_samples(args.selected_samples_json)
    if args.train_sample_limit is not None:
        selected["train"] = selected["train"][: args.train_sample_limit]
    if args.valid_sample_limit is not None:
        selected["valid"] = selected["valid"][: args.valid_sample_limit]
    if args.test_sample_limit is not None:
        selected["test"] = selected["test"][: args.test_sample_limit]
    char_to_idx, idx_to_char = load_char_vocab(args.char_vocab_json)
    pinyin_to_idx, idx_to_pinyin = build_pinyin_vocab(selected)
    base.write_json(run_dir / "selected_samples.json", {split: [asdict(item) for item in items] for split, items in selected.items()})
    base.write_json(
        run_dir / "vocab.json",
        {
            "blank": 0,
            "char_to_idx": char_to_idx,
            "idx_to_char": idx_to_char,
            "pinyin_to_idx": pinyin_to_idx,
            "idx_to_pinyin": idx_to_pinyin,
        },
    )
    base.write_json(run_dir / "config.json", serializable_args(args))

    skipped: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix=f"{args.run_id.lower()}_chinese_lips_") as tmp:
        tmp_dir = Path(tmp)
        train_samples, train_skipped = materialize_split(args.dataset_root, "train", selected["train"], char_to_idx, pinyin_to_idx, args, tmp_dir)
        valid_samples, valid_skipped = materialize_split(args.dataset_root, "valid", selected["valid"], char_to_idx, pinyin_to_idx, args, tmp_dir)
        test_samples, test_skipped = materialize_split(args.dataset_root, "test", selected["test"], char_to_idx, pinyin_to_idx, args, tmp_dir)
        skipped.extend(train_skipped + valid_skipped + test_skipped)

    if not train_samples or not valid_samples or not test_samples:
        raise SystemExit("materialized split is empty; cannot train/evaluate")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = DualVisualCTC(
        input_dim=args.frame_size * args.frame_size,
        char_vocab_size=len(char_to_idx) + 1,
        pinyin_vocab_size=len(pinyin_to_idx) + 1,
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
    best_valid_per: float | None = None
    best_epoch: int | None = None
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_char_loss = 0.0
        epoch_pinyin_loss = 0.0
        batch_count = 0
        grad_norm_value = 0.0
        for batch in base.batch_iter(train_samples, args.batch_size, shuffle=True, seed=args.seed, epoch=epoch):
            frames, input_lengths, char_targets, char_lengths, pinyin_targets, pinyin_lengths = collate_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            char_logits, pinyin_logits = model(frames)
            char_log_probs = char_logits.log_softmax(dim=-1).transpose(0, 1)
            pinyin_log_probs = pinyin_logits.log_softmax(dim=-1).transpose(0, 1)
            char_loss = loss_fn(char_log_probs, char_targets, input_lengths, char_lengths)
            pinyin_loss = loss_fn(pinyin_log_probs, pinyin_targets, input_lengths, pinyin_lengths)
            loss = char_loss + args.pinyin_loss_weight * pinyin_loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu().item())
            epoch_char_loss += float(char_loss.detach().cpu().item())
            epoch_pinyin_loss += float(pinyin_loss.detach().cpu().item())
            grad_norm_value = float(grad_norm.detach().cpu().item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
            batch_count += 1

        mean_loss = epoch_loss / max(batch_count, 1)
        mean_char_loss = epoch_char_loss / max(batch_count, 1)
        mean_pinyin_loss = epoch_pinyin_loss / max(batch_count, 1)
        if initial_loss is None:
            initial_loss = mean_loss
        final_loss = mean_loss

        should_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs
        valid_cer = None
        valid_per = None
        if should_eval:
            valid_metrics, _, _ = evaluate(model, valid_samples, idx_to_char, idx_to_pinyin, args.eval_batch_size, device, "valid")
            valid_cer = valid_metrics["cer"]
            valid_per = valid_metrics["per"]
            if isinstance(valid_cer, float) and (best_valid_cer is None or valid_cer < best_valid_cer):
                best_valid_cer = valid_cer
                best_valid_per = valid_per if isinstance(valid_per, float) else None
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs or should_eval:
            log_rows.append(
                {
                    "epoch": epoch,
                    "mean_loss": mean_loss,
                    "mean_char_loss": mean_char_loss,
                    "mean_pinyin_loss": mean_pinyin_loss,
                    "valid_cer": valid_cer,
                    "valid_per": valid_per,
                    "batch_count": batch_count,
                    "grad_norm_last": grad_norm_value,
                }
            )

    if best_state is not None and args.restore_best_valid:
        model.load_state_dict(best_state)

    split_metrics: list[dict[str, object]] = []
    char_rows: list[dict[str, object]] = []
    pinyin_rows: list[dict[str, object]] = []
    for split, split_samples in (("train", train_samples), ("valid", valid_samples), ("test", test_samples)):
        metrics, split_char_rows, split_pinyin_rows = evaluate(model, split_samples, idx_to_char, idx_to_pinyin, args.eval_batch_size, device, split)
        split_metrics.append(metrics)
        char_rows.extend(split_char_rows)
        pinyin_rows.extend(split_pinyin_rows)

    checkpoint_path = run_dir / "dual_decoder_ctc_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "char_to_idx": char_to_idx,
            "idx_to_char": idx_to_char,
            "pinyin_to_idx": pinyin_to_idx,
            "idx_to_pinyin": idx_to_pinyin,
            "args": serializable_args(args),
            "best_epoch": best_epoch,
            "best_valid_cer": best_valid_cer,
            "best_valid_per": best_valid_per,
        },
        checkpoint_path,
    )

    write_csv(
        run_dir / "training_log.csv",
        log_rows,
        ["epoch", "mean_loss", "mean_char_loss", "mean_pinyin_loss", "valid_cer", "valid_per", "batch_count", "grad_norm_last"],
    )
    write_csv(
        run_dir / "metrics.csv",
        split_metrics,
        ["split", "sample_count", "total_char_edits", "total_ref_chars", "cer", "total_pinyin_edits", "total_ref_pinyin", "per"],
    )
    write_csv(run_dir / "char_predictions.csv", char_rows, ["split", "id", "reference", "prediction", "edits", "ref_chars", "cer"])
    write_csv(run_dir / "pinyin_predictions.csv", pinyin_rows, ["split", "id", "reference_pinyin", "prediction_pinyin", "edits", "ref_tokens", "per"])
    base.write_json(run_dir / "char_predictions.json", char_rows)
    base.write_json(run_dir / "pinyin_predictions.json", pinyin_rows)
    base.write_json(run_dir / "skipped_samples.json", skipped)
    base.write_json(run_dir / "environment_snapshot.json", snapshot_environment())

    elapsed = time.time() - start
    loss_decrease = (initial_loss - final_loss) if initial_loss is not None and final_loss is not None else None
    loss_decrease_ratio = (loss_decrease / initial_loss) if loss_decrease is not None and initial_loss else None
    metrics_json = {
        "run_id": args.run_id,
        "variant": args.variant,
        "dataset": "BAAI/Chinese-LiPS",
        "split_policy": "R10 selected capped samples reused exactly",
        "seed": args.seed,
        "device": str(device),
        "pinyin_loss_weight": args.pinyin_loss_weight,
        "char_vocab_size_including_blank": len(char_to_idx) + 1,
        "pinyin_vocab_size_including_blank": len(pinyin_to_idx) + 1,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_decrease": loss_decrease,
        "loss_decrease_ratio": loss_decrease_ratio,
        "best_valid_cer": best_valid_cer,
        "best_valid_per": best_valid_per,
        "best_epoch": best_epoch,
        "split_metrics": split_metrics,
        "skipped_count": len(skipped),
        "elapsed_sec": elapsed,
        "checkpoint_path": str(checkpoint_path),
        "metrics_csv": str(run_dir / "metrics.csv"),
        "char_predictions_csv": str(run_dir / "char_predictions.csv"),
        "pinyin_predictions_csv": str(run_dir / "pinyin_predictions.csv"),
        "training_log_path": str(run_dir / "training_log.csv"),
        "verdict": "pass" if len(skipped) == 0 and best_valid_cer is not None else "review",
        "claim_boundary": "Capped same-protocol evidence only. No full Chinese-LiPS or external benchmark claim.",
    }
    base.write_json(run_dir / "metrics.json", metrics_json)

    command = " ".join([Path(sys.executable).name, *sys.argv])
    execution_log = [
        f"# {args.run_id} Execution Log",
        "",
        f"- run_id: {args.run_id}",
        f"- variant: {args.variant}",
        f"- command: `{command}`",
        f"- dataset_root: `{args.dataset_root}`",
        f"- output_dir: `{run_dir}`",
        f"- device: {device}",
        f"- pinyin_loss_weight: {args.pinyin_loss_weight}",
        f"- epochs: {args.epochs}",
        f"- initial_loss: {initial_loss}",
        f"- final_loss: {final_loss}",
        f"- best_valid_cer: {best_valid_cer}",
        f"- best_valid_per: {best_valid_per}",
        f"- best_epoch: {best_epoch}",
        f"- verdict: {metrics_json['verdict']}",
        "",
        "## Boundary",
        "",
        "This run reuses R10 capped selected samples. It cannot support full-data or external-benchmark claims.",
        "",
    ]
    (run_dir / "execution_log.md").write_text("\n".join(execution_log), encoding="utf-8")
    return metrics_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", default="R20_dual_decoder_no_llm")
    parser.add_argument("--variant", default="dual_decoder_lite_without_llm")
    parser.add_argument("--selected-samples-json", type=Path, required=True)
    parser.add_argument("--char-vocab-json", type=Path, required=True)
    parser.add_argument("--train-sample-limit", type=int)
    parser.add_argument("--valid-sample-limit", type=int)
    parser.add_argument("--test-sample-limit", type=int)
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--frame-size", type=int, default=32)
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--temporal-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--pinyin-loss-weight", type=float, default=0.3)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=10)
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
