#!/usr/bin/env python3
"""Prepare direct-CTC pinyin refs/data from prior capped selected samples."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path


SPLIT_ARCHIVES = {
    "train": "processed_train.zip",
    "valid": "processed_val.zip",
    "test": "processed_test.zip",
}

VIDEO_SUBDIR = Path("autoavsr_data") / "chinese_lips_pinyin" / "chinese_lips_video_seg24s"


def to_toneless_pinyin(text: str) -> list[str]:
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin ...") from exc

    chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    tokens = lazy_pinyin(chars, style=Style.NORMAL, strict=False, errors=lambda item: [item])
    return [tok.lower().replace("u:", "v").replace("ü", "v") for tok in tokens if tok]


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--selected-samples-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    selected_path = Path(args.selected_samples_json).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    video_dir = output_dir / VIDEO_SUBDIR
    video_dir.mkdir(parents=True, exist_ok=True)

    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    manifest_rows: list[dict[str, object]] = []
    ref_rows: list[dict[str, object]] = []
    missing: list[str] = []

    for split in ("train", "valid", "test"):
        rows = selected.get(split, [])
        archive_path = dataset_root / SPLIT_ARCHIVES[split]
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            for row in rows:
                sample_id = row["sample_id"]
                member = row["video_zip_member"]
                cjk_text = row.get("cjk_text") or "".join(
                    ch for ch in row.get("text", "") if "\u4e00" <= ch <= "\u9fff"
                )
                pinyin = to_toneless_pinyin(cjk_text)
                out_video = video_dir / f"{sample_id}.mp4"
                status = "ok"
                notes = ""
                if member not in names:
                    status = "missing_video_member"
                    notes = member
                    missing.append(f"{split}:{member}")
                else:
                    if args.overwrite or not out_video.exists():
                        with archive.open(member) as src, out_video.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                manifest_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split,
                        "source_archive": archive_path.name,
                        "video_member": member,
                        "extracted_video_path": str(out_video),
                        "hanzi_text": cjk_text,
                        "reference_pinyin": " ".join(pinyin),
                        "status": status,
                        "notes": notes,
                    }
                )
                ref_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split,
                        "hanzi_text": cjk_text,
                        "reference_pinyin": " ".join(pinyin),
                        "reference_unit_tokens": " ".join(pinyin),
                    }
                )

    write_csv(
        output_dir / "manifest.csv",
        manifest_rows,
        [
            "sample_id",
            "split",
            "source_archive",
            "video_member",
            "extracted_video_path",
            "hanzi_text",
            "reference_pinyin",
            "status",
            "notes",
        ],
    )
    write_csv(
        output_dir / "pinyin_refs.csv",
        ref_rows,
        ["sample_id", "split", "hanzi_text", "reference_pinyin", "reference_unit_tokens"],
    )
    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    split_counts = {
        split: {
            "rows": sum(1 for row in manifest_rows if row["split"] == split),
            "ok": sum(1 for row in manifest_rows if row["split"] == split and row["status"] == "ok"),
        }
        for split in ("train", "valid", "test")
    }
    train_tokens = {
        token
        for row in ref_rows
        if row["split"] == "train"
        for token in str(row["reference_pinyin"]).split()
    }
    all_tokens = {token for row in ref_rows for token in str(row["reference_pinyin"]).split()}
    summary = {
        "dataset_root": str(dataset_root),
        "selected_samples_json": str(selected_path),
        "output_dir": str(output_dir),
        "data_root": str(output_dir / "autoavsr_data"),
        "refs_csv": str(output_dir / "pinyin_refs.csv"),
        "split_counts": split_counts,
        "missing_member_count": len(missing),
        "status_counts": {
            status: sum(1 for row in manifest_rows if row["status"] == status)
            for status in sorted({str(row["status"]) for row in manifest_rows})
        },
        "train_unique_syllables": len(train_tokens),
        "all_unique_syllables": len(all_tokens),
        "test_oov_vs_train": sorted(
            {
                token
                for row in ref_rows
                if row["split"] == "test"
                for token in str(row["reference_pinyin"]).split()
            }
            - train_tokens
        ),
        "mean_syllable_tokens": (
            sum(len(str(row["reference_pinyin"]).split()) for row in ref_rows) / len(ref_rows)
            if ref_rows
            else None
        ),
    }
    (output_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
