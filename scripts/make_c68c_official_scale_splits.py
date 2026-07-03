#!/usr/bin/env python3
"""Create C68C nested official Chinese-LiPS scale splits and controls."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class Row:
    dataset: str
    rel_path: str
    frame_count: int
    token_ids: list[int]
    line_no: int

    @property
    def sample_id(self) -> str:
        return Path(self.rel_path).stem

    def csv_row(self) -> list[str]:
        return [self.dataset, self.rel_path, str(self.frame_count), " ".join(str(item) for item in self.token_ids)]


def read_cnvsrc_csv(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for line_no, parts in enumerate(reader, start=1):
            if len(parts) != 4:
                raise SystemExit(f"Malformed row in {path}:{line_no}")
            dataset, rel_path, frame_text, token_text = parts
            token_ids = [int(item) for item in token_text.split() if item]
            if not frame_text.isdigit() or not token_ids:
                raise SystemExit(f"Bad frame/token values in {path}:{line_no}")
            rows.append(Row(dataset, rel_path, int(frame_text), token_ids, line_no))
    return rows


def read_refs(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["sample_id"]: row for row in csv.DictReader(handle)}


def write_rows(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for row in rows:
            writer.writerow(row.csv_row())


def write_refs(path: Path, rows_by_split: list[tuple[str, list[Row]]], refs: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "split", "hanzi_text", "reference_pinyin"]
    seen: set[str] = set()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for split, rows in rows_by_split:
            for row in rows:
                if row.sample_id in seen:
                    continue
                seen.add(row.sample_id)
                ref = refs.get(row.sample_id, {})
                writer.writerow(
                    {
                        "sample_id": row.sample_id,
                        "split": split,
                        "hanzi_text": ref.get("hanzi_text", ""),
                        "reference_pinyin": ref.get("reference_pinyin", ""),
                    }
                )


def write_shuffled_refs(
    path: Path,
    label_rows: list[Row],
    donor_rows: list[Row],
    refs: dict[str, dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "split", "hanzi_text", "reference_pinyin"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for label_row, donor_row in zip(label_rows, donor_rows, strict=True):
            ref = refs.get(label_row.sample_id, {})
            writer.writerow(
                {
                    "sample_id": donor_row.sample_id,
                    "split": "valid_shuffled_video",
                    "hanzi_text": ref.get("hanzi_text", ""),
                    "reference_pinyin": ref.get("reference_pinyin", ""),
                }
            )


def describe(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    sorted_values = sorted(values)
    p95_idx = min(len(sorted_values) - 1, int(round((len(sorted_values) - 1) * 0.95)))
    return {
        "count": len(sorted_values),
        "min": sorted_values[0],
        "mean": statistics.mean(sorted_values),
        "p50": statistics.median(sorted_values),
        "p95": sorted_values[p95_idx],
        "max": sorted_values[-1],
    }


def missing_video_count(rows: list[Row], data_root: Path | None) -> int | None:
    if data_root is None:
        return None
    return sum(1 for row in rows if not (data_root / row.dataset / row.rel_path).exists())


def split_summary(rows: list[Row], refs: dict[str, dict[str, str]], data_root: Path | None) -> dict[str, object]:
    sample_ids = [row.sample_id for row in rows]
    dupes = sorted(sample_id for sample_id, count in Counter(sample_ids).items() if count > 1)
    missing_refs = [sample_id for sample_id in sample_ids if sample_id not in refs]
    return {
        "rows": len(rows),
        "sample_id_count": len(set(sample_ids)),
        "duplicate_sample_id_count": len(dupes),
        "duplicate_sample_ids": dupes[:20],
        "missing_ref_count": len(missing_refs),
        "missing_ref_examples": missing_refs[:20],
        "missing_video_count": missing_video_count(rows, data_root),
        "token_length": describe([len(row.token_ids) for row in rows]),
        "frame_count": describe([row.frame_count for row in rows]),
    }


def make_shuffled_control(valid_rows: list[Row], seed: int) -> tuple[list[Row], list[Row]]:
    rng = random.Random(seed)
    donor_rows: list[Row] | None = None
    for _ in range(1000):
        candidate = list(valid_rows)
        rng.shuffle(candidate)
        if all(label.sample_id != donor.sample_id for label, donor in zip(valid_rows, candidate, strict=True)):
            donor_rows = candidate
            break
    if donor_rows is None:
        if len(valid_rows) <= 1:
            raise SystemExit("Need at least two rows for shuffled-video control")
        donor_rows = valid_rows[1:] + valid_rows[:1]
    shuffled_rows = [
        Row(donor.dataset, donor.rel_path, donor.frame_count, label.token_ids, label.line_no)
        for label, donor in zip(valid_rows, donor_rows, strict=True)
    ]
    return shuffled_rows, donor_rows


def write_markdown(path: Path, audit: dict[str, object]) -> None:
    lines = [
        "# C68C Official Scale Split Audit",
        "",
        f"- verdict: `{audit['verdict']}`",
        f"- seed: `{audit['seed']}`",
        f"- selection_policy: `{audit['selection_policy']}`",
        f"- shuffled_video_fixed_point_count: `{audit['shuffled_video_fixed_point_count']}`",
        "",
        "| Split | Rows | Missing Refs | Missing Videos | Frame Max | Token Mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    summaries = audit["split_summaries"]  # type: ignore[index]
    for split_name, summary in summaries.items():  # type: ignore[union-attr]
        missing_videos = summary["missing_video_count"]
        lines.append(
            "| {split} | {rows} | {missing_refs} | {missing_videos} | {frame_max} | {tok_mean:.2f} |".format(
                split=split_name,
                rows=summary["rows"],
                missing_refs=summary["missing_ref_count"],
                missing_videos="not_checked" if missing_videos is None else missing_videos,
                frame_max=summary["frame_count"]["max"],
                tok_mean=summary["token_length"]["mean"] or 0.0,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", default="chinese_lips_pinyin")
    parser.add_argument("--data-root")
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--train-sizes", nargs="+", type=int, default=[2000, 8000, 16000, 30341])
    parser.add_argument("--expected-train", type=int, default=30341)
    parser.add_argument("--expected-valid", type=int, default=1959)
    parser.add_argument("--expected-test", type=int, default=3908)
    args = parser.parse_args()

    manifest_root = Path(args.manifest_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    label_dir = manifest_root / "cnvsrc_data" / args.dataset_name
    refs_path = manifest_root / "pinyin_refs.csv"
    data_root = Path(args.data_root).expanduser().resolve() if args.data_root else None
    rows = {split: read_cnvsrc_csv(label_dir / f"{split}.csv") for split in SPLITS}
    refs = read_refs(refs_path)

    expected = {"train": args.expected_train, "valid": args.expected_valid, "test": args.expected_test}
    count_errors = {
        split: {"expected": expected[split], "actual": len(rows[split])}
        for split in SPLITS
        if len(rows[split]) != expected[split]
    }
    for size in args.train_sizes:
        if size > len(rows["train"]):
            raise SystemExit(f"Requested train size {size}, only {len(rows['train'])} rows")

    train_rows = list(rows["train"])
    random.Random(args.seed).shuffle(train_rows)
    data_dir = output_dir / "data"
    train_outputs: dict[str, str] = {}
    rows_by_split_for_refs: list[tuple[str, list[Row]]] = []
    for size in sorted(args.train_sizes):
        subset = train_rows[:size]
        path = data_dir / f"train{size}.csv"
        write_rows(path, subset)
        train_outputs[f"train{size}"] = str(path)
        rows_by_split_for_refs.append((f"train{size}", subset))
    valid_path = data_dir / f"valid{len(rows['valid'])}.csv"
    test_path = data_dir / f"test{len(rows['test'])}.csv"
    write_rows(valid_path, rows["valid"])
    write_rows(test_path, rows["test"])
    rows_by_split_for_refs.extend([("valid", rows["valid"]), ("test", rows["test"])])
    write_refs(data_dir / "pinyin_refs_c68c.csv", rows_by_split_for_refs, refs)

    shuffled_rows, donor_rows = make_shuffled_control(rows["valid"], args.seed + 99)
    shuffled_path = data_dir / f"valid{len(rows['valid'])}_shuffled_video.csv"
    shuffled_refs_path = data_dir / "pinyin_refs_valid_shuffled_video.csv"
    write_rows(shuffled_path, shuffled_rows)
    write_shuffled_refs(shuffled_refs_path, rows["valid"], donor_rows, refs)

    split_summaries = {
        **{name: split_summary(read_cnvsrc_csv(Path(path)), refs, data_root) for name, path in train_outputs.items()},
        "valid1959": split_summary(rows["valid"], refs, data_root),
        "test3908": split_summary(rows["test"], refs, data_root),
        "valid1959_shuffled_video": split_summary(shuffled_rows, refs, data_root),
    }
    sample_overlap = {
        "train_valid": len({row.sample_id for row in train_rows} & {row.sample_id for row in rows["valid"]}),
        "train_test": len({row.sample_id for row in train_rows} & {row.sample_id for row in rows["test"]}),
        "valid_test": len({row.sample_id for row in rows["valid"]} & {row.sample_id for row in rows["test"]}),
    }
    fixed_points = sum(
        1 for label, donor in zip(rows["valid"], donor_rows, strict=True) if label.sample_id == donor.sample_id
    )
    bad_summary = any(
        summary["missing_ref_count"]
        or summary["duplicate_sample_id_count"]
        or (summary["missing_video_count"] not in (None, 0))
        for summary in split_summaries.values()
    )
    verdict = "pass"
    if count_errors or any(sample_overlap.values()) or fixed_points or bad_summary:
        verdict = "fail"
    audit = {
        "verdict": verdict,
        "manifest_root": str(manifest_root),
        "dataset_name": args.dataset_name,
        "data_root": str(data_root) if data_root else "",
        "seed": args.seed,
        "train_sizes": sorted(args.train_sizes),
        "selection_policy": "seeded shuffle of official train, nested prefixes; official valid/test unchanged",
        "expected_counts": expected,
        "count_errors": count_errors,
        "output_csvs": {
            **train_outputs,
            "valid1959": str(valid_path),
            "test3908": str(test_path),
            "valid1959_shuffled_video": str(shuffled_path),
            "refs": str(data_dir / "pinyin_refs_c68c.csv"),
            "shuffled_refs": str(shuffled_refs_path),
        },
        "split_summaries": split_summaries,
        "sample_overlap_counts": sample_overlap,
        "shuffled_video_fixed_point_count": fixed_points,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(output_dir / "split_audit.md", audit)
    print(json.dumps({"output_dir": str(output_dir), "verdict": verdict}, indent=2), flush=True)
    return 0 if verdict == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
