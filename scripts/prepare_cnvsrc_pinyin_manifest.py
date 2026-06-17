#!/usr/bin/env python3
"""Prepare Chinese-LiPS manifests for CNVSRC-style pinyin training."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


SPLITS = {
    "train": ("meta_train.csv", "processed_train.zip", "processed_train"),
    "valid": ("meta_valid.csv", "processed_val.zip", "processed_val"),
    "test": ("meta_test.csv", "processed_test.zip", "processed_test"),
}

DATASET_NAME = "chinese_lips_pinyin"
VIDEO_RELDIR = "video"


@dataclass
class ManifestRow:
    sample_id: str
    split: str
    source_archive: str
    video_member: str
    cnvsrc_dataset: str
    cnvsrc_rel_path: str
    extracted_video_path: str
    hanzi_text: str
    pinyin_tokens: str
    token_ids: str
    frame_count: int | None
    status: str
    notes: str


def cjk_only(text: str) -> str:
    return "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")


def to_toneless_pinyin(text: str) -> list[str]:
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin ...") from exc

    chars = cjk_only(text)
    tokens = lazy_pinyin(list(chars), style=Style.NORMAL, strict=False, errors=lambda item: [item])
    return [tok.lower().replace("u:", "v").replace("ü", "v") for tok in tokens if tok]


def read_meta(dataset_root: Path, split: str, limit: int) -> list[dict[str, str]]:
    meta_name, _, _ = SPLITS[split]
    with (dataset_root / meta_name).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:limit] if limit and limit > 0 else rows


def split_limit(args: argparse.Namespace, split: str) -> int:
    specific = {
        "train": args.limit_train,
        "valid": args.limit_valid,
        "test": args.limit_test,
    }.get(split)
    return specific if specific is not None else args.limit_per_split


def probe_frame_count(video_path: Path) -> int | None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        data = json.loads(proc.stdout)
    except Exception:
        return None
    streams = data.get("streams") or []
    if not streams:
        return None
    stream = streams[0]
    for key in ("nb_read_frames", "nb_frames"):
        value = stream.get(key)
        if value and str(value).isdigit():
            return int(value)
    return None


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_units(path: Path, tokens: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for idx, token in enumerate(tokens, start=1):
            handle.write(f"{token} {idx}\n")


def build_manifest(args: argparse.Namespace) -> dict[str, object]:
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    cnvsrc_data_root = (
        Path(args.cnvsrc_data_root).expanduser().resolve()
        if args.cnvsrc_data_root
        else output_dir / "cnvsrc_data"
    )
    label_dir = cnvsrc_data_root / DATASET_NAME
    video_dir = cnvsrc_data_root / DATASET_NAME / VIDEO_RELDIR
    output_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    if args.extract_video:
        video_dir.mkdir(parents=True, exist_ok=True)

    staged: list[tuple[str, dict[str, str], str, str, list[str]]] = []
    for split in args.splits:
        _, archive_name, archive_prefix = SPLITS[split]
        limit = split_limit(args, split)
        source_rows = read_meta(
            dataset_root,
            split,
            0 if args.selection in ("shortest_pinyin", "pinyin_length_range") else limit,
        )
        split_items: list[tuple[str, dict[str, str], str, str, list[str]]] = []
        for row in source_rows:
            sample_id = row["ID"]
            member = f"{archive_prefix}/{sample_id}.mp4"
            pinyin = to_toneless_pinyin(row["TEXT"])
            if args.selection == "pinyin_length_range":
                if len(pinyin) < args.min_pinyin_tokens or len(pinyin) > args.max_pinyin_tokens:
                    continue
            split_items.append((split, row, archive_name, member, pinyin))
        if args.selection == "shortest_pinyin":
            split_items = sorted(split_items, key=lambda item: (len(item[4]), item[1]["ID"]))
        if args.selection in ("shortest_pinyin", "pinyin_length_range") and limit and limit > 0:
            split_items = split_items[:limit]
        staged.extend(split_items)

    vocab_rows: list[tuple[str, dict[str, str], str, str, list[str]]] = []
    vocab_splits = args.splits if args.vocab_source == "all" else ["train"]
    for split in vocab_splits:
        _, archive_name, archive_prefix = SPLITS[split]
        for row in read_meta(dataset_root, split, 0):
            sample_id = row["ID"]
            member = f"{archive_prefix}/{sample_id}.mp4"
            vocab_rows.append((split, row, archive_name, member, to_toneless_pinyin(row["TEXT"])))
    vocab = sorted({token for *_, pinyin in vocab_rows for token in pinyin})
    token_to_id = {token: idx + 1 for idx, token in enumerate(vocab)}

    manifest: list[ManifestRow] = []
    split_lines: dict[str, list[str]] = {split: [] for split in args.splits}
    status_counts: dict[str, int] = {}
    for split in args.splits:
        _, archive_name, _ = SPLITS[split]
        archive_path = dataset_root / archive_name
        split_items = [item for item in staged if item[0] == split]
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            for _, meta, _, member, pinyin in split_items:
                sample_id = meta["ID"]
                rel_path = f"{VIDEO_RELDIR}/{sample_id}.mp4"
                extracted = video_dir / f"{sample_id}.mp4"
                frame_count = None
                status = "ok"
                notes = ""
                oov = sorted({token for token in pinyin if token not in token_to_id})
                if oov:
                    status = "oov_pinyin"
                    notes = " ".join(oov[:10])
                elif member not in names:
                    status = "missing_video_member"
                    notes = member
                elif args.extract_video:
                    if not extracted.exists() or args.overwrite:
                        with archive.open(member) as src, extracted.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    frame_count = probe_frame_count(extracted)
                    if frame_count is None:
                        status = "frame_probe_failed"
                        notes = str(extracted)
                token_ids = " ".join(str(token_to_id[token]) for token in pinyin if token in token_to_id)
                if status == "ok" and frame_count is not None:
                    split_lines[split].append(f"{DATASET_NAME},{rel_path},{frame_count},{token_ids}")
                manifest.append(
                    ManifestRow(
                        sample_id=sample_id,
                        split=split,
                        source_archive=archive_name,
                        video_member=member,
                        cnvsrc_dataset=DATASET_NAME,
                        cnvsrc_rel_path=rel_path,
                        extracted_video_path=str(extracted) if args.extract_video else "",
                        hanzi_text=meta["TEXT"],
                        pinyin_tokens=" ".join(pinyin),
                        token_ids=token_ids,
                        frame_count=frame_count,
                        status=status,
                        notes=notes,
                    )
                )
                status_counts[status] = status_counts.get(status, 0) + 1

    manifest_jsonl = output_dir / "manifest.jsonl"
    with manifest_jsonl.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    write_csv(output_dir / "manifest.csv", [asdict(row) for row in manifest], list(asdict(manifest[0]).keys()))
    write_csv(
        output_dir / "pinyin_refs.csv",
        [
            {
                "sample_id": row.sample_id,
                "split": row.split,
                "hanzi_text": row.hanzi_text,
                "reference_pinyin": row.pinyin_tokens,
            }
            for row in manifest
        ],
        ["sample_id", "split", "hanzi_text", "reference_pinyin"],
    )

    label_files: dict[str, str] = {}
    for split, lines in split_lines.items():
        path = label_dir / f"{split}.csv"
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        label_files[split] = str(path)

    units_path = output_dir / "tokenizer" / "pinyin_units.txt"
    write_units(units_path, vocab)
    vocab_path = output_dir / "tokenizer" / "pinyin_vocab.json"
    vocab_path.write_text(
        json.dumps(
            {
                "blank_id": 0,
                "eos_id": len(vocab) + 1,
                "token_to_id": token_to_id,
                "id_to_token": {idx: token for token, idx in token_to_id.items()},
                "token_list": ["<blank>"] + vocab + ["<eos>"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    split_counts = {
        split: {
            "rows": sum(1 for row in manifest if row.split == split),
            "ok": sum(1 for row in manifest if row.split == split and row.status == "ok"),
            "labels": len(split_lines[split]),
        }
        for split in args.splits
    }
    summary = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "cnvsrc_data_root": str(cnvsrc_data_root),
        "dataset_name": DATASET_NAME,
        "label_dir": str(label_dir),
        "label_files": label_files,
        "manifest_jsonl": str(manifest_jsonl),
        "units_path": str(units_path),
        "vocab_path": str(vocab_path),
        "vocab_source": args.vocab_source,
        "selection": args.selection,
        "limit_per_split": args.limit_per_split,
        "limit_train": args.limit_train,
        "limit_valid": args.limit_valid,
        "limit_test": args.limit_test,
        "min_pinyin_tokens": args.min_pinyin_tokens,
        "max_pinyin_tokens": args.max_pinyin_tokens,
        "vocab_row_count": len(vocab_rows),
        "vocab_size_without_blank_eos": len(vocab),
        "odim_with_blank_eos": len(vocab) + 2,
        "split_counts": split_counts,
        "status_counts": status_counts,
        "mean_pinyin_tokens": (
            sum(len(row.pinyin_tokens.split()) for row in manifest) / len(manifest) if manifest else None
        ),
        "verdict": "pass" if manifest and all(counts["labels"] > 0 for counts in split_counts.values()) else "fail",
    }
    (output_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    audit_lines = [
        "# CNVSRC Pinyin Manifest Audit",
        "",
        f"- dataset_root: `{dataset_root}`",
        f"- cnvsrc_data_root: `{cnvsrc_data_root}`",
        f"- dataset_name: `{DATASET_NAME}`",
        f"- units_path: `{units_path}`",
        f"- vocab_size_without_blank_eos: `{len(vocab)}`",
        f"- odim_with_blank_eos: `{len(vocab) + 2}`",
        f"- verdict: `{summary['verdict']}`",
        "",
        "| Split | Rows | OK | Label lines |",
        "|---|---:|---:|---:|",
    ]
    for split, counts in split_counts.items():
        audit_lines.append(f"| {split} | {counts['rows']} | {counts['ok']} | {counts['labels']} |")
    audit_lines.extend(["", f"Status counts: `{json.dumps(status_counts, ensure_ascii=False)}`"])
    (output_dir / "manifest_audit.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cnvsrc-data-root")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"], choices=sorted(SPLITS))
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-valid", type=int)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--selection", choices=["first", "shortest_pinyin", "pinyin_length_range"], default="first")
    parser.add_argument("--min-pinyin-tokens", type=int, default=0)
    parser.add_argument("--max-pinyin-tokens", type=int, default=10**9)
    parser.add_argument("--extract-video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--vocab-source", choices=["train", "all"], default="all")
    return parser.parse_args()


def main() -> None:
    print(json.dumps(build_manifest(parse_args()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
