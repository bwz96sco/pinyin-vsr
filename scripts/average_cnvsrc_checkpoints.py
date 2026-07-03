#!/usr/bin/env python3
"""Average CNVSRC checkpoint state dicts selected from eval checkpoint indexes."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch


def load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload and isinstance(payload["state_dict"], dict):
        return payload["state_dict"]
    if isinstance(payload, dict) and "model" in payload and isinstance(payload["model"], dict):
        return payload["model"]
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Unsupported checkpoint payload from {path}: {type(payload)}")


def load_candidates(run_dir: Path, epochs: set[int] | None = None) -> list[dict[str, Any]]:
    index_path = run_dir / "eval_checkpoint_index.json"
    if not index_path.exists():
        return []
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = []
    for row in rows:
        raw_path = Path(str(row["path"]))
        checkpoint_path = raw_path if raw_path.is_absolute() else run_dir / raw_path
        if not checkpoint_path.exists() and raw_path.is_absolute():
            checkpoint_path = run_dir / raw_path.name
        score = row.get("checkpoint_score", row.get("valid_per"))
        if score is None or not checkpoint_path.exists():
            continue
        epoch = row.get("epoch")
        if epochs is not None and int(epoch) not in epochs:
            continue
        candidates.append(
            {
                "run_dir": str(run_dir),
                "epoch": epoch,
                "checkpoint_score": float(score),
                "valid_per": row.get("valid_per"),
                "path": str(checkpoint_path),
            }
        )
    return candidates


def average_state_dicts(paths: list[Path]) -> dict[str, torch.Tensor]:
    states = [load_checkpoint(path) for path in paths]
    if not states:
        raise ValueError("No checkpoints supplied")
    keys = set(states[0].keys())
    for path, state in zip(paths[1:], states[1:]):
        if set(state.keys()) != keys:
            raise ValueError(f"Checkpoint key mismatch: {path}")
        for key in keys:
            if tuple(state[key].shape) != tuple(states[0][key].shape):
                raise ValueError(f"Checkpoint shape mismatch for {key}: {path}")

    averaged: dict[str, torch.Tensor] = {}
    for key, base_tensor in states[0].items():
        if torch.is_tensor(base_tensor) and torch.is_floating_point(base_tensor):
            acc = torch.zeros_like(base_tensor, dtype=torch.float32)
            for state in states:
                acc += state[key].detach().to(dtype=torch.float32)
            averaged[key] = (acc / len(states)).to(dtype=base_tensor.dtype)
        else:
            averaged[key] = copy.deepcopy(base_tensor)
    return averaged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--epoch", action="append", type=int, default=[])
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--output-audit", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    epochs = set(args.epoch) if args.epoch else None
    candidates: list[dict[str, Any]] = []
    for run_dir in args.run_dir:
        candidates.extend(load_candidates(Path(run_dir).expanduser().resolve(), epochs=epochs))
    candidates = sorted(candidates, key=lambda row: row["checkpoint_score"])
    selected = candidates[: args.top_k]
    if not selected:
        raise SystemExit("No usable eval checkpoints found")

    output_checkpoint = Path(args.output_checkpoint).expanduser().resolve()
    output_audit = Path(args.output_audit).expanduser().resolve()
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    output_audit.parent.mkdir(parents=True, exist_ok=True)

    selected_paths = [Path(row["path"]) for row in selected]
    averaged = average_state_dicts(selected_paths)
    torch.save(averaged, output_checkpoint)
    audit = {
        "status": "pass",
        "top_k": args.top_k,
        "epochs": sorted(epochs) if epochs is not None else [],
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "selected": selected,
        "output_checkpoint": str(output_checkpoint),
    }
    output_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
