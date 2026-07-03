#!/usr/bin/env python3
"""Build seeded disjoint CNVSRC-style Chinese-LiPS pinyin subsets."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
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

    @property
    def speaker_id(self) -> str:
        return self.sample_id.rsplit("_", 1)[0]

    def csv_row(self) -> list[str]:
        return [
            self.dataset,
            self.rel_path,
            str(self.frame_count),
            " ".join(str(item) for item in self.token_ids),
        ]


def read_units(path: Path) -> set[int]:
    token_ids: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            parts = raw.strip().split()
            if len(parts) == 2 and parts[1].isdigit():
                token_ids.add(int(parts[1]))
    return token_ids


def read_refs(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["sample_id"]: row for row in csv.DictReader(handle)}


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


def sample_rows(rows: list[Row], count: int, seed: int) -> list[Row]:
    if count > len(rows):
        raise SystemExit(f"Requested {count} rows, only {len(rows)} available")
    rng = random.Random(seed)
    selected = list(rows)
    rng.shuffle(selected)
    return selected[:count]


def write_rows(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for row in rows:
            writer.writerow(row.csv_row())


def describe(values: list[float]) -> dict[str, float | int | None]:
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


def summarize_split(rows: list[Row], refs: dict[str, dict[str, str]], valid_unit_ids: set[int]) -> dict[str, object]:
    missing_refs = [row.sample_id for row in rows if row.sample_id not in refs]
    invalid_token_ids = sorted(
        {
            token_id
            for row in rows
            for token_id in row.token_ids
            if token_id not in valid_unit_ids
        }
    )
    token_lengths = [len(row.token_ids) for row in rows]
    frame_counts = [row.frame_count for row in rows]
    frame_token_ratios = [row.frame_count / max(1, len(row.token_ids)) for row in rows]
    return {
        "rows": len(rows),
        "speakers": len({row.speaker_id for row in rows}),
        "sample_id_count": len({row.sample_id for row in rows}),
        "missing_ref_count": len(missing_refs),
        "missing_ref_examples": missing_refs[:20],
        "invalid_token_id_count": len(invalid_token_ids),
        "invalid_token_ids": invalid_token_ids[:50],
        "token_length": describe([float(value) for value in token_lengths]),
        "frame_count": describe([float(value) for value in frame_counts]),
        "frame_token_ratio": describe([float(value) for value in frame_token_ratios]),
    }


def write_subset_refs(path: Path, selected: dict[str, list[Row]], refs: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "split", "hanzi_text", "reference_pinyin"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for split in SPLITS:
            for row in selected[split]:
                ref = refs.get(row.sample_id, {})
                writer.writerow(
                    {
                        "sample_id": row.sample_id,
                        "split": split,
                        "hanzi_text": ref.get("hanzi_text", ""),
                        "reference_pinyin": ref.get("reference_pinyin", ""),
                    }
                )


def audit_selection(
    selected: dict[str, list[Row]],
    refs: dict[str, dict[str, str]],
    valid_unit_ids: set[int],
    args: argparse.Namespace,
) -> dict[str, object]:
    sample_ids_by_split = {split: {row.sample_id for row in rows} for split, rows in selected.items()}
    speakers_by_split = {split: {row.speaker_id for row in rows} for split, rows in selected.items()}
    all_sample_ids = [row.sample_id for rows in selected.values() for row in rows]
    duplicate_sample_ids = sorted(sample_id for sample_id, count in Counter(all_sample_ids).items() if count > 1)
    sample_overlap = {
        "train_valid": sorted(sample_ids_by_split["train"] & sample_ids_by_split["valid"])[:50],
        "train_test": sorted(sample_ids_by_split["train"] & sample_ids_by_split["test"])[:50],
        "valid_test": sorted(sample_ids_by_split["valid"] & sample_ids_by_split["test"])[:50],
    }
    speaker_overlap = {
        "train_valid": sorted(speakers_by_split["train"] & speakers_by_split["valid"])[:50],
        "train_test": sorted(speakers_by_split["train"] & speakers_by_split["test"])[:50],
        "valid_test": sorted(speakers_by_split["valid"] & speakers_by_split["test"])[:50],
    }
    split_summaries = {
        split: summarize_split(rows, refs, valid_unit_ids)
        for split, rows in selected.items()
    }
    bad_ref = any(summary["missing_ref_count"] for summary in split_summaries.values())
    bad_tokens = any(summary["invalid_token_id_count"] for summary in split_summaries.values())
    has_sample_overlap = any(sample_overlap[key] for key in sample_overlap)
    has_speaker_overlap = any(speaker_overlap[key] for key in speaker_overlap)
    verdict = "pass"
    if duplicate_sample_ids or has_sample_overlap or has_speaker_overlap or bad_ref or bad_tokens:
        verdict = "fail"
    return {
        "verdict": verdict,
        "manifest_root": str(Path(args.manifest_root).expanduser().resolve()),
        "seed": args.seed,
        "sizes": {"train": args.train_size, "valid": args.valid_size, "test": args.test_size},
        "source_csvs": {
            split: str(Path(args.manifest_root).expanduser().resolve() / "cnvsrc_data" / args.dataset_name / f"{split}.csv")
            for split in SPLITS
        },
        "output_csvs": {
            split: str(Path(args.output_dir).expanduser().resolve() / "data" / f"{split}{args.train_size if split == 'train' else args.valid_size if split == 'valid' else args.test_size}.csv")
            for split in SPLITS
        },
        "split_summaries": split_summaries,
        "duplicate_sample_ids": duplicate_sample_ids[:50],
        "duplicate_sample_id_count": len(duplicate_sample_ids),
        "sample_overlap": sample_overlap,
        "sample_overlap_present": has_sample_overlap,
        "speaker_overlap": speaker_overlap,
        "speaker_overlap_present": has_speaker_overlap,
        "selection_policy": "seeded random without replacement inside official split",
    }


def write_markdown(path: Path, audit: dict[str, object]) -> None:
    summaries = audit["split_summaries"]  # type: ignore[index]
    lines = [
        "# Disjoint CNVSRC Subset Audit",
        "",
        f"- verdict: `{audit['verdict']}`",
        f"- seed: `{audit['seed']}`",
        f"- selection_policy: `{audit['selection_policy']}`",
        f"- duplicate_sample_id_count: `{audit['duplicate_sample_id_count']}`",
        f"- sample_overlap_present: `{audit['sample_overlap_present']}`",
        f"- speaker_overlap_present: `{audit['speaker_overlap_present']}`",
        "",
        "| Split | Rows | Speakers | Token Mean | Frame Mean | Frame/Token Mean | Missing Refs | Invalid IDs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        summary = summaries[split]  # type: ignore[index]
        lines.append(
            "| {split} | {rows} | {speakers} | {tok:.2f} | {frames:.2f} | {ratio:.2f} | {missing} | {invalid} |".format(
                split=split,
                rows=summary["rows"],
                speakers=summary["speakers"],
                tok=summary["token_length"]["mean"] or 0.0,
                frames=summary["frame_count"]["mean"] or 0.0,
                ratio=summary["frame_token_ratio"]["mean"] or 0.0,
                missing=summary["missing_ref_count"],
                invalid=summary["invalid_token_id_count"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", default="chinese_lips_pinyin")
    parser.add_argument("--train-size", type=int, required=True)
    parser.add_argument("--valid-size", type=int, required=True)
    parser.add_argument("--test-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260625)
    args = parser.parse_args()

    manifest_root = Path(args.manifest_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    label_dir = manifest_root / "cnvsrc_data" / args.dataset_name
    units_path = manifest_root / "tokenizer" / "pinyin_units.txt"
    refs_path = manifest_root / "pinyin_refs.csv"
    valid_unit_ids = read_units(units_path)
    refs = read_refs(refs_path)

    all_rows = {split: read_cnvsrc_csv(label_dir / f"{split}.csv") for split in SPLITS}
    selected = {
        "train": sample_rows(all_rows["train"], args.train_size, args.seed + 11),
        "valid": sample_rows(all_rows["valid"], args.valid_size, args.seed + 17),
        "test": sample_rows(all_rows["test"], args.test_size, args.seed + 23),
    }

    data_dir = output_dir / "data"
    write_rows(data_dir / f"train{args.train_size}.csv", selected["train"])
    write_rows(data_dir / f"valid{args.valid_size}.csv", selected["valid"])
    write_rows(data_dir / f"test{args.test_size}.csv", selected["test"])
    write_subset_refs(data_dir / "pinyin_refs_subset.csv", selected, refs)

    audit = audit_selection(selected, refs, valid_unit_ids, args)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(output_dir / "split_audit.md", audit)
    print(json.dumps({"output_dir": str(output_dir), "verdict": audit["verdict"]}, indent=2), flush=True)
    return 0 if audit["verdict"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
