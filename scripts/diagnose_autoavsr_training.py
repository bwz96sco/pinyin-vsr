#!/usr/bin/env python3
"""Compute fixed-batch AutoAVSR train diagnostics for pinyin campaign."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch


def import_autoavsr(autoavsr_root: Path, sp_model_path: Path, dict_path: Path) -> tuple[Any, Any]:
    os.environ["AUTOAVSR_SP_MODEL_PATH"] = str(sp_model_path)
    os.environ["AUTOAVSR_DICT_PATH"] = str(dict_path)
    sys.path.insert(0, str(autoavsr_root))
    from datamodule.data_module import DataModule  # type: ignore
    from lightning import ModelModule  # type: ignore

    return DataModule, ModelModule


def load_checkpoint(module: torch.nn.Module, checkpoint_path: Path) -> str:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        module.load_state_dict(ckpt["state_dict"])
        return "lightning_state_dict"
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        module.model.load_state_dict(ckpt["model_state_dict"])
        return "model_state_dict"
    module.model.load_state_dict(ckpt)
    return "plain_model_state_dict"


def parse_checkpoint(spec: str) -> tuple[str, Path | None]:
    if "=" not in spec:
        return Path(spec).stem, Path(spec)
    name, value = spec.split("=", 1)
    if value.lower() in {"none", "random", "init"}:
        return name, None
    return name, Path(value)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def set_probe_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def flatten_targets(targets: torch.Tensor, ignore_id: int = -1) -> list[list[int]]:
    return [[int(tok) for tok in sample[sample != ignore_id].reshape(-1).tolist()] for sample in targets.cpu()]


def compute_dataset_diagnostics(
    dataloader: Any,
    text_transform: Any,
    max_batches: int,
) -> dict[str, Any]:
    batches: list[dict[str, Any]] = []
    sample_count = 0
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        decoded = [text_transform.post_process(torch.tensor(tokens)) for tokens in flatten_targets(batch["targets"])]
        sample_count += int(batch["inputs"].shape[0])
        batches.append(
            {
                "batch_idx": batch_idx,
                "inputs_shape": list(batch["inputs"].shape),
                "input_lengths": [int(x) for x in batch["input_lengths"].tolist()],
                "targets_shape": list(batch["targets"].shape),
                "target_lengths": [len(tokens) for tokens in flatten_targets(batch["targets"])],
                "decoded_targets": decoded,
            }
        )
    return {"batch_count": len(batches), "sample_count": sample_count, "batches": batches}


def compute_loss_diagnostics(
    ModelModule: Any,
    model_args: argparse.Namespace,
    dataloader: Any,
    checkpoint_name: str,
    checkpoint_path: Path | None,
    device: torch.device,
    max_batches: int,
) -> dict[str, Any]:
    module = ModelModule(model_args)
    checkpoint_format = "random_init"
    if checkpoint_path is not None:
        checkpoint_format = load_checkpoint(module, checkpoint_path)
    module.to(device)
    module.eval()

    total_loss = 0.0
    total_ctc = 0.0
    total_att = 0.0
    total_acc = 0.0
    total_samples = 0
    batch_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            batch = move_batch(batch, device)
            loss, loss_ctc, loss_att, acc = module.model(
                batch["inputs"], batch["input_lengths"], batch["targets"]
            )
            batch_size = int(batch["inputs"].shape[0])
            total_samples += batch_size
            total_loss += float(loss.detach().cpu()) * batch_size
            total_ctc += float(loss_ctc.detach().cpu()) * batch_size
            total_att += float(loss_att.detach().cpu()) * batch_size
            total_acc += float(acc) * batch_size
            batch_rows.append(
                {
                    "batch_idx": batch_idx,
                    "batch_size": batch_size,
                    "loss": float(loss.detach().cpu()),
                    "loss_ctc": float(loss_ctc.detach().cpu()),
                    "loss_att": float(loss_att.detach().cpu()),
                    "decoder_acc": float(acc),
                }
            )
    denom = max(total_samples, 1)
    return {
        "name": checkpoint_name,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_format": checkpoint_format,
        "sample_count": total_samples,
        "mean_loss": total_loss / denom,
        "mean_loss_ctc": total_ctc / denom,
        "mean_loss_att": total_att / denom,
        "mean_decoder_acc": total_acc / denom,
        "batches": batch_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--autoavsr-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--sp-model-path", required=True)
    parser.add_argument("--dict-path", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--max-frames", type=int, default=1600)
    parser.add_argument("--max-batches", type=int, default=9999)
    parser.add_argument("--ctc-weight", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=20260616)
    args = parser.parse_args()

    autoavsr_root = Path(args.autoavsr_root).resolve()
    data_root = Path(args.data_root).resolve()
    sp_model_path = Path(args.sp_model_path).resolve()
    dict_path = Path(args.dict_path).resolve()
    DataModule, ModelModule = import_autoavsr(autoavsr_root, sp_model_path, dict_path)

    model_args = argparse.Namespace(
        modality="video",
        root_dir=str(data_root),
        train_file=args.train_file,
        val_file=args.train_file,
        test_file=args.train_file,
        decode_snr_target=999999,
        max_frames=args.max_frames,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=5,
        max_epochs=1,
        num_nodes=1,
        gpus=1,
        ctc_weight=args.ctc_weight,
        pretrained_model_path=None,
        transfer_frontend=False,
        transfer_encoder=False,
    )
    set_probe_seed(args.seed)
    datamodule = DataModule(model_args, train_shuffle=False, num_workers=0)
    dataloader = datamodule.train_dataloader()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_specs = args.checkpoint or ["random=random"]
    checkpoints = [parse_checkpoint(spec) for spec in checkpoint_specs]
    dataset_probe = compute_dataset_diagnostics(dataloader, ModelModule(model_args).text_transform, args.max_batches)

    # Recreate dataloader for each pass because video transforms include random crop for train.
    loss_rows = []
    for name, checkpoint_path in checkpoints:
        set_probe_seed(args.seed)
        dataloader = DataModule(model_args, train_shuffle=False, num_workers=0).train_dataloader()
        loss_rows.append(
            compute_loss_diagnostics(
                ModelModule,
                model_args,
                dataloader,
                name,
                checkpoint_path.resolve() if checkpoint_path else None,
                device,
                args.max_batches,
            )
        )

    if loss_rows and loss_rows[0]["mean_loss"]:
        base = loss_rows[0]["mean_loss"]
        for row in loss_rows:
            row["loss_drop_vs_first"] = (base - row["mean_loss"]) / base

    output = {
        "device": str(device),
        "data_root": str(data_root),
        "train_file": args.train_file,
        "sp_model_path": str(sp_model_path),
        "dict_path": str(dict_path),
        "max_frames": args.max_frames,
        "max_batches": args.max_batches,
        "ctc_weight": args.ctc_weight,
        "seed": args.seed,
        "dataset_probe": dataset_probe,
        "loss_diagnostics": loss_rows,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
