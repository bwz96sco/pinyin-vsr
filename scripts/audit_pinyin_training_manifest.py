#!/usr/bin/env python3
"""Audit current CNVSRC-style Chinese-LiPS pinyin training manifest."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_units(path: Path) -> dict[int, str]:
    id_to_token: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        token, idx = parts
        if idx.isdigit():
            id_to_token[int(idx)] = token
    return id_to_token


def sample_id_from_rel_path(rel_path: str) -> str:
    return Path(rel_path).stem


def speaker_id(sample_id: str) -> str:
    return sample_id.rsplit("_", 1)[0]


def read_split_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for line_no, parts in enumerate(reader, start=1):
            if len(parts) < 4:
                rows.append(
                    {
                        "line_no": line_no,
                        "status": "malformed",
                        "sample_id": "",
                        "speaker_id": "",
                        "frame_count": 0,
                        "token_ids": [],
                    }
                )
                continue
            _, rel_path, frame_text, token_text = parts[0], parts[1], parts[2], parts[3]
            token_ids = [int(item) for item in token_text.split() if item.isdigit()]
            sample_id = sample_id_from_rel_path(rel_path)
            rows.append(
                {
                    "line_no": line_no,
                    "status": "ok" if frame_text.isdigit() and token_ids else "bad_values",
                    "sample_id": sample_id,
                    "speaker_id": speaker_id(sample_id),
                    "frame_count": int(frame_text) if frame_text.isdigit() else 0,
                    "token_ids": token_ids,
                }
            )
    return rows


def read_refs(path: Path) -> dict[str, dict[str, str]]:
    refs: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            refs[row["sample_id"]] = row
    return refs


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    sorted_values = sorted(values)
    p50 = statistics.median(sorted_values)
    p95 = sorted_values[min(len(sorted_values) - 1, int(round((len(sorted_values) - 1) * 0.95)))]
    return {
        "count": len(values),
        "min": sorted_values[0],
        "mean": statistics.mean(sorted_values),
        "p50": p50,
        "p95": p95,
        "max": sorted_values[-1],
    }


def summarize_split(rows: list[dict[str, object]], id_to_token: dict[int, str], refs: dict[str, dict[str, str]]) -> dict[str, object]:
    ok_rows = [row for row in rows if row["status"] == "ok"]
    token_lengths = [len(row["token_ids"]) for row in ok_rows]  # type: ignore[arg-type]
    frame_counts = [int(row["frame_count"]) for row in ok_rows]
    frame_token_ratios = [
        int(row["frame_count"]) / max(1, len(row["token_ids"]))  # type: ignore[arg-type]
        for row in ok_rows
    ]
    unknown_token_ids = sorted(
        {
            token_id
            for row in ok_rows
            for token_id in row["token_ids"]  # type: ignore[union-attr]
            if token_id not in id_to_token
        }
    )
    missing_refs = [row["sample_id"] for row in ok_rows if row["sample_id"] not in refs]
    ref_split_mismatch = [
        row["sample_id"]
        for row in ok_rows
        if row["sample_id"] in refs and refs[str(row["sample_id"])].get("split") not in {"train", "valid", "test"}
    ]
    top_tokens = Counter(
        id_to_token[token_id]
        for row in ok_rows
        for token_id in row["token_ids"]  # type: ignore[union-attr]
        if token_id in id_to_token
    ).most_common(20)
    return {
        "rows": len(rows),
        "ok_rows": len(ok_rows),
        "malformed_rows": sum(1 for row in rows if row["status"] == "malformed"),
        "bad_value_rows": sum(1 for row in rows if row["status"] == "bad_values"),
        "speakers": len({row["speaker_id"] for row in ok_rows}),
        "token_length": describe([float(value) for value in token_lengths]),
        "frame_count": describe([float(value) for value in frame_counts]),
        "frame_token_ratio": describe([float(value) for value in frame_token_ratios]),
        "unknown_token_ids": unknown_token_ids[:50],
        "unknown_token_id_count": len(unknown_token_ids),
        "missing_ref_count": len(missing_refs),
        "missing_ref_examples": missing_refs[:20],
        "ref_split_mismatch_count": len(ref_split_mismatch),
        "top_tokens": [{"token": token, "count": count} for token, count in top_tokens],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--dataset-name", default="chinese_lips_pinyin")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    manifest_root = Path(args.manifest_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    label_dir = manifest_root / "cnvsrc_data" / args.dataset_name
    units_path = manifest_root / "tokenizer" / "pinyin_units.txt"
    refs_path = manifest_root / "pinyin_refs.csv"
    ensure_dir(output_dir)

    id_to_token = read_units(units_path)
    refs = read_refs(refs_path)
    split_rows = {
        split: read_split_rows(label_dir / f"{split}.csv")
        for split in ("train", "valid", "test")
    }
    summaries = {
        split: summarize_split(rows, id_to_token, refs)
        for split, rows in split_rows.items()
    }
    sample_ids = [
        str(row["sample_id"])
        for rows in split_rows.values()
        for row in rows
        if row["sample_id"]
    ]
    duplicate_sample_ids = sorted(
        sample_id for sample_id, count in Counter(sample_ids).items() if count > 1
    )
    speakers_by_split = {
        split: {str(row["speaker_id"]) for row in rows if row["speaker_id"]}
        for split, rows in split_rows.items()
    }
    speaker_overlap = {
        "train_valid": sorted(speakers_by_split["train"] & speakers_by_split["valid"])[:50],
        "train_test": sorted(speakers_by_split["train"] & speakers_by_split["test"])[:50],
        "valid_test": sorted(speakers_by_split["valid"] & speakers_by_split["test"])[:50],
    }
    has_overlap = any(speaker_overlap[key] for key in speaker_overlap)
    bad_counts = any(
        summaries[split]["malformed_rows"] or summaries[split]["bad_value_rows"]
        for split in summaries
    )
    unknown_tokens = any(summaries[split]["unknown_token_id_count"] for split in summaries)
    missing_refs = any(summaries[split]["missing_ref_count"] for split in summaries)
    verdict = "pass"
    if duplicate_sample_ids or bad_counts or unknown_tokens or missing_refs:
        verdict = "fail"

    report = {
        "manifest_root": str(manifest_root),
        "label_dir": str(label_dir),
        "units_path": str(units_path),
        "refs_path": str(refs_path),
        "vocab_size_without_blank_eos": len(id_to_token),
        "splits": summaries,
        "duplicate_sample_ids": duplicate_sample_ids[:50],
        "duplicate_sample_id_count": len(duplicate_sample_ids),
        "speaker_overlap": speaker_overlap,
        "speaker_overlap_present": has_overlap,
        "speaker_overlap_note": "Speaker overlap is informational; campaign gates still use official split.",
        "verdict": verdict,
    }
    (output_dir / "manifest_training_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Pinyin Training Manifest Audit",
        "",
        f"- verdict: `{verdict}`",
        f"- vocab_size_without_blank_eos: `{len(id_to_token)}`",
        f"- duplicate_sample_id_count: `{len(duplicate_sample_ids)}`",
        f"- speaker_overlap_present: `{has_overlap}`",
        "",
        "| Split | Rows | OK | Speakers | Token Mean | Frame Mean | Frame/Token Mean | Unknown IDs | Missing Refs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, summary in summaries.items():
        lines.append(
            "| {split} | {rows} | {ok_rows} | {speakers} | {tok:.2f} | {frames:.2f} | {ratio:.2f} | {unknown} | {missing} |".format(
                split=split,
                rows=summary["rows"],
                ok_rows=summary["ok_rows"],
                speakers=summary["speakers"],
                tok=summary["token_length"]["mean"] or 0.0,  # type: ignore[index]
                frames=summary["frame_count"]["mean"] or 0.0,  # type: ignore[index]
                ratio=summary["frame_token_ratio"]["mean"] or 0.0,  # type: ignore[index]
                unknown=summary["unknown_token_id_count"],
                missing=summary["missing_ref_count"],
            )
        )
    (output_dir / "manifest_training_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_dir), "verdict": verdict}, indent=2, ensure_ascii=False))
    return 0 if verdict == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
