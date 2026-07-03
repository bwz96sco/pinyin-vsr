#!/usr/bin/env python3
"""Prepare a bounded CMLR pinyin manifest for CNVSRC-style training.

The CMLR raw dataset stores videos/audio/text in per-speaker zip files. This
script extracts selected videos, converts first-line transcripts to toneless
pinyin, and writes label CSVs compatible with train_cnvsrc_pinyin.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


DATASET_NAME = "cmlr_pinyin"
SPLIT_FILES = {"train": "train.csv", "valid": "val.csv", "test": "test.csv"}


@dataclass
class ManifestRow:
    sample_id: str
    source_id: str
    split: str
    speaker: str
    date: str
    video_member: str
    text_member: str
    cnvsrc_dataset: str
    cnvsrc_rel_path: str
    extracted_video_path: str
    hanzi_text: str
    pinyin_tokens: str
    token_ids: str
    frame_count: int
    status: str
    notes: str


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def cjk_only(text: str) -> str:
    return "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")


def to_toneless_pinyin(text: str) -> list[str]:
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin ...") from exc

    chars = cjk_only(text)
    tokens = lazy_pinyin(list(chars), style=Style.NORMAL, strict=False, errors=lambda item: [item])
    return [token.lower().replace("u:", "v").replace("ü", "v") for token in tokens if token]


def read_units(path: Path) -> dict[str, int]:
    token_to_id: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].isdigit():
            token_to_id[parts[0]] = int(parts[1])
    return token_to_id


def read_split_ids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.startswith("._")
    ]


def parse_source_id(source_id: str) -> tuple[str, str, str]:
    speaker, rest = source_id.split("/", 1)
    date, section = rest.split("_", 1)
    return speaker, date, section


def flatten_id(source_id: str) -> str:
    speaker, date, section = parse_source_id(source_id)
    safe_section = section.replace(".", "p")
    return f"{speaker}__{date}__{safe_section}"


def members_for(source_id: str) -> tuple[str, str]:
    speaker, date, section = parse_source_id(source_id)
    base = f"{speaker}/{date}/{section}"
    return f"{base}.mp4", f"text/{base}.txt"


def read_transcript(text_zip: zipfile.ZipFile, text_member: str) -> str:
    raw = text_zip.read(text_member).decode("utf-8-sig", errors="replace")
    for line in raw.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def frame_count(path: Path) -> int:
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless required.") from exc
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if count <= 0:
        count = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    cap.release()
    return count


def write_rows(path: Path, rows: list[str]) -> None:
    ensure_dir(path.parent)
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def write_manifest_csv(path: Path, rows: list[ManifestRow]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_refs(path: Path, rows: list[ManifestRow]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "split", "reference_pinyin", "hanzi_text", "source_id"],
        )
        writer.writeheader()
        for row in rows:
            if row.status == "ok":
                writer.writerow(
                    {
                        "sample_id": row.sample_id,
                        "split": row.split,
                        "reference_pinyin": row.pinyin_tokens,
                        "hanzi_text": row.hanzi_text,
                        "source_id": row.source_id,
                    }
                )


def build(args: argparse.Namespace) -> dict[str, object]:
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    units_path = Path(args.units_path).expanduser().resolve()
    token_to_id = read_units(units_path)
    cnvsrc_root = output_dir / "cnvsrc_data"
    label_dir = cnvsrc_root / DATASET_NAME
    video_dir = label_dir / "video"
    ensure_dir(video_dir)

    limits = {"train": args.limit_train, "valid": args.limit_valid, "test": args.limit_test}
    split_label_lines: dict[str, list[str]] = {split: [] for split in SPLIT_FILES}
    manifest_rows: list[ManifestRow] = []
    status_counts: Counter[str] = Counter()
    token_counts: Counter[str] = Counter()

    text_zip_path = dataset_root / "text.zip"
    with zipfile.ZipFile(text_zip_path) as text_zip:
        text_names = set(text_zip.namelist())
        for split, filename in SPLIT_FILES.items():
            source_ids = read_split_ids(dataset_root / filename)
            wanted = limits[split]
            ok_count = 0
            for source_id in source_ids:
                sample_id = flatten_id(source_id)
                speaker, date, _ = parse_source_id(source_id)
                video_member, text_member = members_for(source_id)
                output_rel_path = f"video/{sample_id}.mp4"
                output_video = video_dir / f"{sample_id}.mp4"
                status = "ok"
                notes = ""
                hanzi_text = ""
                pinyin: list[str] = []
                token_ids = ""
                count = 0
                try:
                    if text_member not in text_names:
                        status = "missing_text"
                        notes = text_member
                    else:
                        hanzi_text = read_transcript(text_zip, text_member)
                        pinyin = to_toneless_pinyin(hanzi_text)
                        oov = sorted({token for token in pinyin if token not in token_to_id})
                        if not pinyin:
                            status = "empty_pinyin"
                            notes = hanzi_text
                        elif oov:
                            status = "oov_pinyin"
                            notes = " ".join(oov[:20])
                    video_zip_path = dataset_root / "video" / f"{speaker}.zip"
                    if status == "ok":
                        with zipfile.ZipFile(video_zip_path) as video_zip:
                            if video_member not in video_zip.namelist():
                                status = "missing_video"
                                notes = video_member
                            else:
                                if args.extract_video and (args.overwrite or not output_video.exists()):
                                    with video_zip.open(video_member) as src, output_video.open("wb") as dst:
                                        shutil.copyfileobj(src, dst)
                                count = frame_count(output_video) if args.extract_video else 0
                                if count <= 0:
                                    status = "bad_frame_count"
                                    notes = str(output_video)
                    if status == "ok":
                        token_ids = " ".join(str(token_to_id[token]) for token in pinyin)
                        split_label_lines[split].append(f"{DATASET_NAME},{output_rel_path},{count},{token_ids}")
                        ok_count += 1
                        token_counts.update(pinyin)
                except Exception as exc:  # noqa: BLE001
                    status = "exception"
                    notes = repr(exc)

                manifest_rows.append(
                    ManifestRow(
                        sample_id=sample_id,
                        source_id=source_id,
                        split=split,
                        speaker=speaker,
                        date=date,
                        video_member=video_member,
                        text_member=text_member,
                        cnvsrc_dataset=DATASET_NAME,
                        cnvsrc_rel_path=output_rel_path,
                        extracted_video_path=str(output_video) if output_video.exists() else "",
                        hanzi_text=hanzi_text,
                        pinyin_tokens=" ".join(pinyin),
                        token_ids=token_ids,
                        frame_count=count,
                        status=status,
                        notes=notes,
                    )
                )
                status_counts[status] += 1
                if wanted and ok_count >= wanted:
                    break

    for split, rows in split_label_lines.items():
        write_rows(label_dir / f"{split}.csv", rows)
    same64 = split_label_lines["train"][:64]
    write_rows(label_dir / "same64.csv", same64)
    write_manifest_csv(output_dir / "manifest.csv", manifest_rows)
    write_refs(output_dir / "pinyin_refs.csv", manifest_rows)
    (output_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(units_path, output_dir / "tokenizer" / "pinyin_units.txt")

    ok_rows = [row for row in manifest_rows if row.status == "ok"]
    summary = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "units_path": str(units_path),
        "cnvsrc_data_root": str(cnvsrc_root),
        "dataset_name": DATASET_NAME,
        "limits": limits,
        "status_counts": dict(status_counts),
        "split_rows": {split: len(rows) for split, rows in split_label_lines.items()},
        "same64_rows": len(same64),
        "ok_rows": len(ok_rows),
        "unique_pinyin_tokens": len(token_counts),
        "top_pinyin_tokens": token_counts.most_common(30),
        "verdict": "pass" if all(len(split_label_lines[split]) == limits[split] for split in SPLIT_FILES) and len(same64) == 64 else "fail",
    }
    (output_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# CMLR Pinyin Manifest",
        "",
        f"- verdict: `{summary['verdict']}`",
        f"- ok_rows: `{summary['ok_rows']}`",
        f"- split_rows: `{summary['split_rows']}`",
        f"- same64_rows: `{summary['same64_rows']}`",
        f"- unique_pinyin_tokens: `{summary['unique_pinyin_tokens']}`",
        "",
        "## Status Counts",
        "",
    ]
    for status, count_value in sorted(status_counts.items()):
        lines.append(f"- `{status}`: `{count_value}`")
    (output_dir / "manifest_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--units-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit-train", type=int, default=64)
    parser.add_argument("--limit-valid", type=int, default=64)
    parser.add_argument("--limit-test", type=int, default=64)
    parser.add_argument("--extract-video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    summary = build(parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["verdict"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
