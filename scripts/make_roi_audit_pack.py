#!/usr/bin/env python3
"""Build visual ROI audit contact sheets for Chinese-LiPS VSR runs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ManifestSample:
    split: str
    sample_id: str
    dataset_name: str
    rel_path: str
    video_path: Path
    frame_count: int


def read_manifest(path: Path, data_root: Path, split: str) -> list[ManifestSample]:
    samples: list[ManifestSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            dataset_name, rel_path, frame_count, _token_text = line.split(",", maxsplit=3)
            sample_id = Path(rel_path).stem
            samples.append(
                ManifestSample(
                    split=split,
                    sample_id=sample_id,
                    dataset_name=dataset_name,
                    rel_path=rel_path,
                    video_path=data_root / dataset_name / rel_path,
                    frame_count=int(frame_count),
                )
            )
    return samples


def read_predictions(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["sample_id"]: row for row in csv.DictReader(handle)}


def speaker_id(sample_id: str) -> str:
    return sample_id.split("_", maxsplit=1)[0]


def choose_samples(
    train: list[ManifestSample],
    valid: list[ManifestSample],
    predictions: dict[str, dict[str, str]],
    train_count: int,
    valid_count: int,
    per_extreme_count: int,
    speaker_sample_count: int,
    seed: int,
) -> list[tuple[str, ManifestSample]]:
    rng = random.Random(seed)
    chosen: list[tuple[str, ManifestSample]] = []
    chosen_ids: set[str] = set()
    by_id = {sample.sample_id: sample for sample in train + valid}

    def add(reason: str, samples: list[ManifestSample]) -> None:
        for sample in samples:
            if sample.sample_id in chosen_ids:
                continue
            chosen_ids.add(sample.sample_id)
            chosen.append((reason, sample))

    add("random_train", rng.sample(train, min(train_count, len(train))))
    add("random_valid", rng.sample(valid, min(valid_count, len(valid))))

    valid_pred_rows = [
        (float(row.get("per") or 0.0), sample_id)
        for sample_id, row in predictions.items()
        if sample_id in by_id
    ]
    valid_pred_rows.sort()
    add("lowest_per_valid", [by_id[sample_id] for _per, sample_id in valid_pred_rows[:per_extreme_count]])
    add("highest_per_valid", [by_id[sample_id] for _per, sample_id in valid_pred_rows[-per_extreme_count:]])

    by_speaker: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for per, sample_id in valid_pred_rows:
        by_speaker[speaker_id(sample_id)].append((per, sample_id))
    speaker_scores = [
        (sum(per for per, _sid in rows) / len(rows), speaker, rows)
        for speaker, rows in by_speaker.items()
        if rows
    ]
    speaker_scores.sort()
    for reason, buckets in (
        ("best_speaker_bucket", speaker_scores[:2]),
        ("worst_speaker_bucket", speaker_scores[-2:]),
    ):
        for _mean_per, _speaker, rows in buckets:
            rows = sorted(rows, reverse=(reason == "worst_speaker_bucket"))
            add(reason, [by_id[sample_id] for _per, sample_id in rows[:speaker_sample_count]])
    return chosen


def frame_indices(frame_count: int, frames_per_clip: int) -> list[int]:
    if frame_count <= 0:
        return [0]
    if frames_per_clip <= 1:
        return [frame_count // 2]
    return sorted({int(round(i * (frame_count - 1) / (frames_per_clip - 1))) for i in range(frames_per_clip)})


def read_frames(video_path: Path, indices: list[int], tile_size: int) -> tuple[list[np.ndarray], dict[str, object]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], {"read_status": "open_failed"}
    frames: list[np.ndarray] = []
    stats: list[dict[str, float]] = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR))
        stats.append(
            {
                "frame_index": float(index),
                "mean": float(np.mean(gray)),
                "std": float(np.std(gray)),
                "height": float(gray.shape[0]),
                "width": float(gray.shape[1]),
            }
        )
    cap.release()
    return frames, {"read_status": "ok" if frames else "no_frames", "frame_stats": stats}


def make_contact_sheet(frames: list[np.ndarray], title: str, tile_size: int) -> np.ndarray:
    label_h = 54
    if not frames:
        sheet = np.full((tile_size + label_h, tile_size, 3), 240, dtype=np.uint8)
        cv2.putText(sheet, "NO FRAMES", (8, tile_size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 180), 2)
    else:
        sheet = np.hstack(frames)
        top = np.full((label_h, sheet.shape[1], 3), 255, dtype=np.uint8)
        sheet = np.vstack([top, sheet])
    cv2.putText(sheet, title[:96], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
    return sheet


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "reason",
        "split",
        "sample_id",
        "speaker",
        "video_path",
        "frame_count",
        "per",
        "ref_tokens",
        "hyp_tokens",
        "read_status",
        "contact_sheet",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--train-count", type=int, default=100)
    parser.add_argument("--valid-count", type=int, default=50)
    parser.add_argument("--per-extreme-count", type=int, default=30)
    parser.add_argument("--speaker-sample-count", type=int, default=8)
    parser.add_argument("--frames-per-clip", type=int, default=5)
    parser.add_argument("--tile-size", type=int, default=112)
    args = parser.parse_args()

    split_root = Path(args.split_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    sheet_dir = output_dir / "contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)

    train = read_manifest(split_root / "train30341.csv", data_root, "train")
    valid = read_manifest(split_root / "valid1959.csv", data_root, "valid")
    predictions = read_predictions(Path(args.predictions_csv).expanduser().resolve())
    selected = choose_samples(
        train,
        valid,
        predictions,
        args.train_count,
        args.valid_count,
        args.per_extreme_count,
        args.speaker_sample_count,
        args.seed,
    )

    rows: list[dict[str, object]] = []
    read_counts: dict[str, int] = defaultdict(int)
    for reason, sample in selected:
        pred = predictions.get(sample.sample_id, {})
        indices = frame_indices(sample.frame_count, args.frames_per_clip)
        frames, frame_info = read_frames(sample.video_path, indices, args.tile_size)
        read_status = str(frame_info.get("read_status"))
        read_counts[read_status] += 1
        sheet_name = f"{reason}__{sample.sample_id}.jpg"
        sheet_path = sheet_dir / sheet_name
        title = f"{reason} {sample.split} {sample.sample_id} per={pred.get('per', '')}"
        cv2.imwrite(str(sheet_path), make_contact_sheet(frames, title, args.tile_size))
        rows.append(
            {
                "reason": reason,
                "split": sample.split,
                "sample_id": sample.sample_id,
                "speaker": speaker_id(sample.sample_id),
                "video_path": str(sample.video_path),
                "frame_count": sample.frame_count,
                "per": pred.get("per", ""),
                "ref_tokens": pred.get("ref_tokens", ""),
                "hyp_tokens": pred.get("hyp_tokens", ""),
                "read_status": read_status,
                "contact_sheet": str(sheet_path),
            }
        )

    write_csv(output_dir / "roi_audit_samples.csv", rows)
    summary = {
        "status": "complete",
        "selected_count": len(rows),
        "read_counts": dict(sorted(read_counts.items())),
        "train_count": len(train),
        "valid_count": len(valid),
        "predictions_count": len(predictions),
        "output_dir": str(output_dir),
    }
    (output_dir / "roi_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = [
        "# C68D ROI Audit Pack",
        "",
        f"selected clips: `{len(rows)}`",
        f"read counts: `{json.dumps(summary['read_counts'], sort_keys=True)}`",
        "",
        "Manual review checklist:",
        "",
        "- mouth centered and visible",
        "- crop scale consistent across train/valid",
        "- no chin-only, nose-only, profile-only, or off-face crops",
        "- no severe blur or frame-rate instability",
        "- high-PER samples not systematically worse crop than low-PER samples",
        "",
        "Primary files:",
        "",
        "- `roi_audit_samples.csv`",
        "- `roi_audit_summary.json`",
        "- `contact_sheets/`",
        "",
        "Verdict: pending human visual review.",
        "",
    ]
    (output_dir / "roi_audit_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
