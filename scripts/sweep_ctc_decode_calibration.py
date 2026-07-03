#!/usr/bin/env python3
"""Sweep CTC greedy decode calibration for CNVSRC pinyin checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_cnvsrc_pinyin import (  # noqa: E402
    PinyinDataset,
    build_model,
    collapse_ctc,
    collate,
    edit_operation_counts,
    encode_with_route,
    ids_to_pinyin,
    load_matching_checkpoint,
    load_units,
    read_cnvsrc_csv,
    read_refs,
    sha256_file,
)


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def encode_dataset(
    args: argparse.Namespace,
    checkpoint_name: str,
    checkpoint_path: Path,
    cache_path: Path,
) -> dict[str, Any]:
    if args.reuse_cache and cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    cnvsrc_root = Path(args.cnvsrc_root).expanduser().resolve()
    os.environ["CNVSRC_ROOT"] = str(cnvsrc_root)
    token_list, id_to_token = load_units(Path(args.units_path).expanduser().resolve())
    refs = read_refs(Path(args.refs_csv).expanduser().resolve()) if args.refs_csv else {}
    samples = read_cnvsrc_csv(
        Path(args.eval_csv).expanduser().resolve(),
        Path(args.data_root).expanduser().resolve(),
        refs,
        args.max_samples,
    )
    loader = DataLoader(
        PinyinDataset(samples, args.max_frames, args.frame_size, False, args.video_reader),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=args.num_workers,
    )
    model = build_model(
        cnvsrc_root,
        Path(args.config_path).expanduser().resolve() if args.config_path else None,
        Path(args.model_json).expanduser().resolve() if args.model_json else None,
        len(token_list),
        args.mtlalpha,
    )
    load_audit = load_matching_checkpoint(model, checkpoint_path)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    model.eval()

    entries: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            encoded, encoded_mask, _ = encode_with_route(model, inputs, lengths, "a")
            logits = model.ctc.ctc_lo(encoded).detach().cpu()
            for sample_idx, sample in enumerate(batch["samples"]):
                sample_mask = encoded_mask[sample_idx] if encoded_mask is not None else None
                enc_len = int(sample_mask.squeeze(0).sum().item()) if sample_mask is not None else encoded.shape[1]
                ref_tokens = sample.reference_pinyin.split() if sample.reference_pinyin else [
                    id_to_token[idx] for idx in sample.token_ids if idx in id_to_token
                ]
                entries.append(
                    {
                        "sample_id": sample.sample_id,
                        "frame_count": sample.frame_count,
                        "ref_tokens": ref_tokens,
                        "logits": logits[sample_idx, :enc_len].contiguous(),
                    }
                )
            if args.progress_every and (batch_idx + 1) % args.progress_every == 0:
                print(
                    json.dumps(
                        {
                            "event": "encode_progress",
                            "checkpoint": checkpoint_name,
                            "batch_idx": batch_idx,
                            "sample_count": len(entries),
                        }
                    ),
                    flush=True,
                )

    payload = {
        "checkpoint_name": checkpoint_name,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "created_at_unix": time.time(),
        "token_list": token_list,
        "id_to_token": id_to_token,
        "eos_id": len(token_list) - 1,
        "entries": entries,
        "load_audit": load_audit,
        "args": vars(args),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


def score_entries(
    payload: dict[str, Any],
    temperature: float,
    blank_penalty: float,
    pinyin_bonus: float,
    eos_penalty: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    id_to_token = {int(key): value for key, value in payload["id_to_token"].items()}
    token_list = payload["token_list"]
    eos_id = int(payload["eos_id"])
    legal_tokens = {token for token in token_list if token not in {"<blank>", "<eos>"}}
    total_edits = total_substitutions = total_deletions = total_insertions = 0
    total_ref = total_hyp = exact = short_hyp = invalid_count = invalid_samples = 0
    rows: list[dict[str, Any]] = []
    for entry in payload["entries"]:
        logits = entry["logits"].float() / max(float(temperature), 1e-6)
        if blank_penalty:
            logits[:, 0] -= float(blank_penalty)
        if pinyin_bonus:
            logits[:, 1:eos_id] += float(pinyin_bonus)
        if eos_penalty and eos_id < logits.shape[-1]:
            logits[:, eos_id] -= float(eos_penalty)
        seq = torch.argmax(logits, dim=-1).tolist()
        collapsed = collapse_ctc(seq)
        hyp_tokens = ids_to_pinyin(collapsed, id_to_token, eos_id)
        ref_tokens = list(entry["ref_tokens"])
        edits, substitutions, deletions, insertions = edit_operation_counts(ref_tokens, hyp_tokens)
        invalid_tokens = [token for token in hyp_tokens if token not in legal_tokens]
        total_edits += edits
        total_substitutions += substitutions
        total_deletions += deletions
        total_insertions += insertions
        total_ref += len(ref_tokens)
        total_hyp += len(hyp_tokens)
        exact += int(ref_tokens == hyp_tokens)
        short_hyp += int(len(hyp_tokens) < max(1, int(0.5 * len(ref_tokens))))
        invalid_count += len(invalid_tokens)
        invalid_samples += int(bool(invalid_tokens))
        rows.append(
            {
                "sample_id": entry["sample_id"],
                "reference_pinyin": " ".join(ref_tokens),
                "prediction_pinyin": " ".join(hyp_tokens),
                "edits": edits,
                "substitutions": substitutions,
                "deletions": deletions,
                "insertions": insertions,
                "ref_tokens": len(ref_tokens),
                "hyp_tokens": len(hyp_tokens),
                "per": edits / len(ref_tokens) if ref_tokens else 0.0,
            }
        )
    metrics = {
        "checkpoint_name": payload["checkpoint_name"],
        "temperature": temperature,
        "blank_penalty": blank_penalty,
        "pinyin_bonus": pinyin_bonus,
        "eos_penalty": eos_penalty,
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_substitutions": total_substitutions,
        "total_deletions": total_deletions,
        "total_insertions": total_insertions,
        "total_ref_tokens": total_ref,
        "total_hyp_tokens": total_hyp,
        "per": total_edits / total_ref if total_ref else None,
        "substitution_rate": total_substitutions / total_ref if total_ref else None,
        "deletion_rate": total_deletions / total_ref if total_ref else None,
        "insertion_rate": total_insertions / total_ref if total_ref else None,
        "sequence_exact_rate": exact / len(rows) if rows else None,
        "short_hypothesis_rate": short_hyp / len(rows) if rows else None,
        "hyp_ref_length_ratio": total_hyp / total_ref if total_ref else None,
        "invalid_pinyin_token_rate": invalid_count / total_hyp if total_hyp else 0.0,
        "invalid_pinyin_sample_rate": invalid_samples / len(rows) if rows else None,
    }
    return metrics, rows


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "reference_pinyin",
        "prediction_pinyin",
        "edits",
        "substitutions",
        "deletions",
        "insertions",
        "ref_tokens",
        "hyp_tokens",
        "per",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_checkpoint_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed = []
    for spec in specs:
        if "=" in spec:
            name, path_text = spec.split("=", 1)
        else:
            path_text = spec
            digest = hashlib.sha1(path_text.encode("utf-8")).hexdigest()[:8]
            name = f"checkpoint_{digest}"
        parsed.append((safe_slug(name), Path(path_text).expanduser().resolve()))
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnvsrc-root", required=True)
    parser.add_argument("--config-path")
    parser.add_argument("--model-json")
    parser.add_argument("--checkpoint", action="append", required=True, help="name=path or path")
    parser.add_argument("--units-path", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--eval-csv", required=True)
    parser.add_argument("--refs-csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=520)
    parser.add_argument("--frame-size", type=int, default=88)
    parser.add_argument("--video-reader", choices=("auto", "opencv", "torchvision"), default="opencv")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--mtlalpha", type=float, default=1.0)
    parser.add_argument("--blank-penalties", default="0,0.5,1.0,1.5,2.0,3.0,5.0")
    parser.add_argument("--temperatures", default="0.8,1.0,1.2")
    parser.add_argument("--pinyin-bonuses", default="0,0.3,0.5,1.0")
    parser.add_argument("--eos-penalties", default="0")
    parser.add_argument("--expected-identity-per", type=float)
    parser.add_argument("--identity-tolerance", type=float, default=1e-12)
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--progress-every", type=int, default=250)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []
    all_best: list[dict[str, Any]] = []
    for checkpoint_name, checkpoint_path in parse_checkpoint_specs(args.checkpoint):
        if not checkpoint_path.exists():
            raise SystemExit(f"Missing checkpoint: {checkpoint_path}")
        cache_path = output_dir / checkpoint_name / "logit_cache.pt"
        payload = encode_dataset(args, checkpoint_name, checkpoint_path, cache_path)
        checkpoint_results: list[dict[str, Any]] = []
        best_metrics: dict[str, Any] | None = None
        best_rows: list[dict[str, Any]] = []
        identity_metrics: dict[str, Any] | None = None
        identity_rows: list[dict[str, Any]] = []
        for blank_penalty in parse_float_list(args.blank_penalties):
            for temperature in parse_float_list(args.temperatures):
                for pinyin_bonus in parse_float_list(args.pinyin_bonuses):
                    for eos_penalty in parse_float_list(args.eos_penalties):
                        metrics, rows = score_entries(
                            payload,
                            temperature,
                            blank_penalty,
                            pinyin_bonus,
                            eos_penalty,
                        )
                        checkpoint_results.append(metrics)
                        if (
                            blank_penalty == 0
                            and temperature == 1.0
                            and pinyin_bonus == 0
                            and eos_penalty == 0
                        ):
                            identity_metrics = metrics
                            identity_rows = rows
                        if best_metrics is None or float(metrics["per"]) < float(best_metrics["per"]):
                            best_metrics = metrics
                            best_rows = rows
        checkpoint_dir = output_dir / checkpoint_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with (checkpoint_dir / "sweep_results.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(checkpoint_results[0].keys()))
            writer.writeheader()
            writer.writerows(checkpoint_results)
        (checkpoint_dir / "sweep_results.json").write_text(
            json.dumps(checkpoint_results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        assert best_metrics is not None
        write_predictions(checkpoint_dir / "best_predictions.csv", best_rows)
        if identity_metrics is not None:
            write_predictions(checkpoint_dir / "identity_predictions.csv", identity_rows)
        identity_status = "not_found"
        identity_delta = None
        if identity_metrics is not None and args.expected_identity_per is not None:
            identity_delta = abs(float(identity_metrics["per"]) - args.expected_identity_per)
            identity_status = "pass" if identity_delta <= args.identity_tolerance else "fail"
        elif identity_metrics is not None:
            identity_status = "recorded"
        identity = {
            "status": identity_status,
            "expected_identity_per": args.expected_identity_per,
            "identity_tolerance": args.identity_tolerance,
            "identity_delta": identity_delta,
            "identity_metrics": identity_metrics,
        }
        (checkpoint_dir / "identity_check.json").write_text(
            json.dumps(identity, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (checkpoint_dir / "best.json").write_text(
            json.dumps(best_metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        all_results.extend(checkpoint_results)
        all_best.append(best_metrics)
        print(json.dumps({"checkpoint": checkpoint_name, "best": best_metrics, "identity": identity}, indent=2), flush=True)

    summary = {
        "status": "pass" if all_best else "empty",
        "created_at_unix": time.time(),
        "best_by_checkpoint": all_best,
        "global_best": min(all_best, key=lambda row: float(row["per"])) if all_best else None,
        "args": vars(args),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
