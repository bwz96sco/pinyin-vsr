#!/usr/bin/env python3
"""Create data-level controls for pinyin VSR trainfit checks."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Row:
    dataset: str
    rel_path: str
    frame_count: str
    token_ids: str


def read_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            dataset, rel_path, frame_count, token_ids = line.split(",", maxsplit=3)
            rows.append(Row(dataset, rel_path, frame_count, token_ids))
    if len(rows) < 2:
        raise SystemExit("At least two rows are required for a shuffled-label control.")
    return rows


def write_rows(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for row in rows:
            writer.writerow([row.dataset, row.rel_path, row.frame_count, row.token_ids])


def deranged_indices(count: int, seed: int) -> list[int]:
    order = list(range(count))
    rng = random.Random(seed)
    for _ in range(1000):
        rng.shuffle(order)
        if all(src != dst for src, dst in enumerate(order)):
            return order
    return order[1:] + order[:1]


def make_shuffled_labels(rows: list[Row], seed: int) -> list[Row]:
    order = deranged_indices(len(rows), seed)
    return [
        Row(row.dataset, row.rel_path, row.frame_count, rows[label_idx].token_ids)
        for row, label_idx in zip(rows, order, strict=True)
    ]


def make_masked_videos(rows: list[Row], data_root: Path, output_root: Path, max_frames: int) -> dict[str, object]:
    try:
        import cv2  # type: ignore
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless and numpy are required for masked-video controls.") from exc

    written: list[dict[str, object]] = []
    for row in rows:
        src = data_root / row.dataset / row.rel_path
        dst = output_root / row.dataset / row.rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise SystemExit(f"Could not open source video: {src}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 88
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 88
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(row.frame_count)
        frame_count = min(source_frames, max_frames) if max_frames else source_frames
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dst), fourcc, fps, (width, height), True)
        if not writer.isOpened():
            cap.release()
            raise SystemExit(f"Could not open masked-video writer: {dst}")
        black = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(frame_count):
            writer.write(black)
        writer.release()
        cap.release()
        written.append(
            {
                "sample_id": Path(row.rel_path).stem,
                "source": str(src),
                "masked": str(dst),
                "frames_written": frame_count,
                "width": width,
                "height": height,
                "fps": fps,
            }
        )
    return {"masked_video_count": len(written), "videos": written}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--max-frames", type=int, default=160)
    args = parser.parse_args()

    input_csv = Path(args.input_csv).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    rows = read_rows(input_csv)

    shuffled_rows = make_shuffled_labels(rows, args.seed)
    shuffled_csv = output_dir / "shuffled_labels_same64.csv"
    write_rows(shuffled_csv, shuffled_rows)

    masked_root = output_dir / "masked_cnvsrc_data"
    masked_audit = make_masked_videos(rows, data_root, masked_root, args.max_frames)
    manifest = {
        "input_csv": str(input_csv),
        "data_root": str(data_root),
        "shuffled_csv": str(shuffled_csv),
        "masked_data_root": str(masked_root),
        "seed": args.seed,
        "max_frames": args.max_frames,
        "sample_count": len(rows),
        "deranged": all(row.token_ids != shuffled.token_ids for row, shuffled in zip(rows, shuffled_rows, strict=True)),
        **masked_audit,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "control_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
