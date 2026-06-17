#!/usr/bin/env python3
"""Train/evaluate CNVSRC E2E model on Chinese-LiPS pinyin labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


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


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_tok in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_tok in enumerate(hyp, start=1):
            cost = 0 if ref_tok == hyp_tok else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: to_namespace(val) for key, val in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("PyYAML required.") from exc
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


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


def add_cnvsrc_to_path(cnvsrc_root: Path) -> None:
    root = str(cnvsrc_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def build_model(cnvsrc_root: Path, config_path: Path, odim: int, mtlalpha: float | None = None):
    add_cnvsrc_to_path(cnvsrc_root)
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # type: ignore

    cfg = load_yaml(config_path)
    args = to_namespace(cfg["model"]["visual_backbone"])
    if mtlalpha is not None:
        args.mtlalpha = mtlalpha
    return E2E(odim, args)


def normalize_state_dict(raw: object) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
        raw = raw["model_state_dict"]
    elif isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)}")
    out: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if not torch.is_tensor(value):
            continue
        clean = key[6:] if key.startswith("model.") else key
        out[clean] = value
    return out


def load_matching_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> dict[str, object]:
    raw = torch.load(checkpoint_path, map_location="cpu")
    source = normalize_state_dict(raw)
    target = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    shape_mismatch: list[dict[str, object]] = []
    unexpected: list[str] = []
    for key, value in source.items():
        if key not in target:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            shape_mismatch.append(
                {
                    "key": key,
                    "source_shape": list(value.shape),
                    "target_shape": list(target[key].shape),
                }
            )
            continue
        matched[key] = value
    missing = sorted(set(target) - set(matched))
    model.load_state_dict(matched, strict=False)
    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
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


def set_encoder_trainable(model: torch.nn.Module, trainable: bool) -> None:
    for param in model.encoder.parameters():
        param.requires_grad = trainable


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    id_to_token: dict[int, str],
    token_list: list[str],
    eos_id: int,
    decode_mode: str,
    beam_size: int,
    ctc_weight: float,
    length_bonus: float,
    max_batches: int = 0,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask  # type: ignore

    model.eval()
    beam_search = None
    if decode_mode == "beam":
        beam_search = build_beam_search(model, token_list, ctc_weight, length_bonus, beam_size)
    rows: list[dict[str, object]] = []
    total_edits = 0
    total_ref = 0
    exact = 0
    short_hyp = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            mask = make_non_pad_mask(lengths).to(device).unsqueeze(-2)
            encoded, encoded_mask = model.encoder(inputs, mask)
            ctc_pred_ids = model.ctc.argmax(encoded).cpu().tolist()
            for sample_idx, (sample, seq) in enumerate(zip(batch["samples"], ctc_pred_ids)):
                if decode_mode == "beam":
                    assert beam_search is not None
                    if encoded_mask is not None:
                        enc_len = int(encoded_mask[sample_idx].squeeze(0).sum().item())
                    else:
                        enc_len = encoded[sample_idx].shape[0]
                    enc_feat = encoded[sample_idx, :enc_len]
                    nbest = beam_search(enc_feat)
                    yseq = nbest[0].yseq.detach().cpu().tolist() if nbest else []
                    collapsed = [idx for idx in yseq[1:] if idx not in (0, eos_id)]
                else:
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
                        "decode_mode": decode_mode,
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
    }
    return metrics, rows


def build_beam_search(
    model: torch.nn.Module,
    token_list: list[str],
    ctc_weight: float,
    length_bonus: float,
    beam_size: int,
):
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.batch_beam_search import BatchBeamSearch  # type: ignore
    from espnet.nets.scorers.length_bonus import LengthBonus  # type: ignore

    scorers = model.scorers()
    scorers["lm"] = None
    scorers["length_bonus"] = LengthBonus(len(token_list))
    weights = {
        "decoder": 1.0 - ctc_weight,
        "ctc": ctc_weight,
        "lm": 0.0,
        "length_bonus": length_bonus,
    }
    return BatchBeamSearch(
        beam_size=beam_size,
        vocab_size=len(token_list),
        weights=weights,
        scorers=scorers,
        sos=model.odim - 1,
        eos=model.odim - 1,
        token_list=token_list,
        pre_beam_score_key=None if ctc_weight == 1.0 else "decoder",
    )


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


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cnvsrc_root = Path(args.cnvsrc_root).expanduser().resolve()
    os.environ["CNVSRC_ROOT"] = str(cnvsrc_root)
    token_list, id_to_token = load_units(Path(args.units_path).expanduser().resolve())
    eos_id = len(token_list) - 1
    model = build_model(cnvsrc_root, Path(args.config_path).expanduser().resolve(), len(token_list), args.mtlalpha)
    if args.init_mode == "pretrained":
        if not args.checkpoint_path:
            raise SystemExit("--checkpoint-path required when --init-mode pretrained")
        load_audit = load_matching_checkpoint(model, Path(args.checkpoint_path).expanduser().resolve())
    else:
        load_audit = {
            "init_mode": "random",
            "checkpoint_path": "",
            "checkpoint_sha256": "",
            "source_tensor_count": 0,
            "target_tensor_count": len(model.state_dict()),
            "loaded_tensor_count": 0,
            "missing_tensor_count": len(model.state_dict()),
            "unexpected_tensor_count": 0,
            "shape_mismatch_count": 0,
            "missing_keys_sample": sorted(model.state_dict().keys())[:40],
            "unexpected_keys_sample": [],
            "shape_mismatch_sample": [],
        }
    (output_dir / "checkpoint_load_audit.json").write_text(
        json.dumps(load_audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    refs = read_refs(Path(args.refs_csv).expanduser().resolve()) if args.refs_csv else {}
    data_root = Path(args.data_root).expanduser().resolve()
    train_samples = read_cnvsrc_csv(Path(args.train_csv).expanduser().resolve(), data_root, refs, args.max_train_samples)
    valid_samples = read_cnvsrc_csv(Path(args.valid_csv).expanduser().resolve(), data_root, refs, args.max_valid_samples)
    test_samples = read_cnvsrc_csv(Path(args.test_csv).expanduser().resolve(), data_root, refs, args.max_test_samples)

    run_manifest = {
        "script": __file__,
        "timestamp_unix": time.time(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cnvsrc_root": str(cnvsrc_root),
        "data_root": str(data_root),
        "train_csv": args.train_csv,
        "valid_csv": args.valid_csv,
        "test_csv": args.test_csv,
        "units_path": args.units_path,
        "init_mode": args.init_mode,
        "odim": len(token_list),
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "test_samples": len(test_samples),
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
        model.train()
        batch = next(iter(train_loader))
        inputs = batch["inputs"].to(device)
        lengths = batch["input_lengths"].to(device)
        targets = batch["targets"].to(device)
        loss, loss_ctc, loss_att, acc = model(inputs, lengths, targets)
        loss.backward()
        probe = {
            "status": "pass" if torch.isfinite(loss).item() else "fail",
            "loss": float(loss.detach().cpu()),
            "loss_ctc": float(loss_ctc.detach().cpu()),
            "loss_att": float(loss_att.detach().cpu()),
            "decoder_acc": float(acc),
            "batch_shape": list(inputs.shape),
            "input_lengths": lengths.detach().cpu().tolist(),
            "target_shape": list(targets.shape),
        }
        (output_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
        return

    if args.eval_only:
        test_metrics, prediction_rows = evaluate(
            model,
            test_loader,
            device,
            id_to_token,
            token_list,
            eos_id,
            args.decode_mode,
            args.beam_size,
            args.ctc_weight,
            args.length_bonus,
            args.max_eval_batches,
        )
        test_metrics.update(
            {
                "epochs": 0,
                "train_sample_count": len(train_samples),
                "valid_sample_count": len(valid_samples),
                "test_sample_count": len(test_samples),
                "checkpoint_load": load_audit,
                "decode_mode": args.decode_mode,
                "beam_size": args.beam_size,
                "ctc_weight": args.ctc_weight,
                "length_bonus": args.length_bonus,
            }
        )
        (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
        print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)
        return

    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    log_rows: list[dict[str, object]] = []
    log_fieldnames = ["epoch", "batch_idx", "loss", "loss_ctc", "loss_att", "decoder_acc", "encoder_trainable", "valid_per"]
    best_valid_per: float | None = None
    best_valid_epoch: int | None = None
    best_checkpoint_path = output_dir / "best_valid_checkpoint.pt"
    for epoch in range(args.epochs):
        set_encoder_trainable(model, epoch >= args.freeze_encoder_epochs)
        model.train()
        for batch_idx, batch in enumerate(train_loader):
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            targets = batch["targets"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, loss_ctc, loss_att, acc = model(inputs, lengths, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            log_rows.append(
                {
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "loss": float(loss.detach().cpu()),
                    "loss_ctc": float(loss_ctc.detach().cpu()),
                    "loss_att": float(loss_att.detach().cpu()),
                    "decoder_acc": float(acc),
                    "encoder_trainable": epoch >= args.freeze_encoder_epochs,
                }
            )
            if args.max_train_batches and batch_idx + 1 >= args.max_train_batches:
                break
        should_eval = args.eval_every_epochs <= 1 or (epoch + 1) % args.eval_every_epochs == 0 or epoch + 1 == args.epochs
        if should_eval:
            valid_metrics, _ = evaluate(
                model,
                valid_loader,
                device,
                id_to_token,
                token_list,
                eos_id,
                args.decode_mode,
                args.beam_size,
                args.ctc_weight,
                args.length_bonus,
                args.max_eval_batches,
            )
            valid_per = valid_metrics["per"]
            log_rows[-1]["valid_per"] = valid_per
            if args.save_best_checkpoint and valid_per is not None:
                if best_valid_per is None or float(valid_per) < best_valid_per:
                    best_valid_per = float(valid_per)
                    best_valid_epoch = epoch
                    torch.save(model.state_dict(), best_checkpoint_path)
            print(json.dumps({"epoch": epoch, "last_train": log_rows[-1], "valid": valid_metrics}, ensure_ascii=False), flush=True)
        else:
            log_rows[-1]["valid_per"] = None
            print(json.dumps({"epoch": epoch, "last_train": log_rows[-1], "valid": None}, ensure_ascii=False), flush=True)

        with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)

    with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)

    if args.test_best_checkpoint:
        if not best_checkpoint_path.exists():
            raise SystemExit("--test-best-checkpoint requested but no best checkpoint was saved")
        best_state = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(best_state, strict=True)

    test_metrics, prediction_rows = evaluate(
        model,
        test_loader,
        device,
        id_to_token,
        token_list,
        eos_id,
        args.decode_mode,
        args.beam_size,
        args.ctc_weight,
        args.length_bonus,
        args.max_eval_batches,
    )
    test_metrics.update(
        {
            "epochs": args.epochs,
            "train_sample_count": len(train_samples),
            "valid_sample_count": len(valid_samples),
            "test_sample_count": len(test_samples),
            "checkpoint_load": load_audit,
            "decode_mode": args.decode_mode,
            "beam_size": args.beam_size,
            "ctc_weight": args.ctc_weight,
            "length_bonus": args.length_bonus,
            "best_valid_per": best_valid_per,
            "best_valid_epoch": best_valid_epoch,
            "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path.exists() else "",
            "tested_best_checkpoint": bool(args.test_best_checkpoint),
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
    if args.save_checkpoint:
        torch.save(model.state_dict(), output_dir / "cnvsrc_pinyin_checkpoint.pt")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnvsrc-root", required=True)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--units-path", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--valid-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--refs-csv")
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--init-mode", choices=("pretrained", "random"), default="pretrained")
    parser.add_argument("--mtlalpha", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-valid-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--frame-size", type=int, default=88)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-videos", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-every-epochs", type=int, default=1)
    parser.add_argument("--decode-mode", choices=("ctc_greedy", "beam"), default="ctc_greedy")
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--length-bonus", type=float, default=0.0)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--save-best-checkpoint", action="store_true")
    parser.add_argument("--test-best-checkpoint", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
