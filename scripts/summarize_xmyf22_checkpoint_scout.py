#!/usr/bin/env python3
"""Summarize xmyf22 checkpoint-scout route gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(value: object, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="runs/experiments/pinyin-vsr-xmyf22-checkpoint-scout-2026",
        help="Campaign output root.",
    )
    parser.add_argument("--format", choices=("tsv", "markdown"), default="markdown")
    args = parser.parse_args()

    root = Path(args.root)
    rows = []
    for summary_path in sorted(root.glob("*/gate_summary.json")):
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        trainfit = payload.get("same64_trainfit", {})
        load = payload.get("checkpoint_load", {})
        checkpoint = payload.get("checkpoint", {})
        rows.append(
            {
                "run_id": payload.get("run_id", summary_path.parent.name),
                "route": payload.get("route_id", ""),
                "status": payload.get("status", ""),
                "load_ratio": load.get("load_ratio"),
                "loaded": load.get("loaded_tensor_count"),
                "shape_mismatch": load.get("shape_mismatch_count"),
                "valid_per": trainfit.get("best_valid_per"),
                "epoch": trainfit.get("best_valid_epoch"),
                "short_rate": trainfit.get("short_hypothesis_rate"),
                "len_ratio": trainfit.get("mean_hyp_ref_length_ratio"),
                "invalid_rate": trainfit.get("invalid_pinyin_token_rate"),
                "checkpoint": checkpoint.get("checkpoint_path", ""),
                "next_action": payload.get("next_action", ""),
            }
        )

    headers = [
        "run_id",
        "route",
        "status",
        "load_ratio",
        "loaded",
        "shape_mismatch",
        "valid_per",
        "epoch",
        "short_rate",
        "len_ratio",
        "invalid_rate",
        "next_action",
    ]
    if args.format == "tsv":
        print("\t".join(headers))
        for row in rows:
            print("\t".join(fmt(row.get(header)) for header in headers))
        return

    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(fmt(row.get(header)) for header in headers) + " |")


if __name__ == "__main__":
    main()
