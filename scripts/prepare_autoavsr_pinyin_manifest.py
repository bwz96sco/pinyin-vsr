#!/usr/bin/env python3
"""Prepare Chinese-LiPS pinyin manifests for AutoAVSR-style training."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


SPLITS = {
    "train": ("meta_train.csv", "processed_train.zip", "processed_train"),
    "valid": ("meta_valid.csv", "processed_val.zip", "processed_val"),
    "test": ("meta_test.csv", "processed_test.zip", "processed_test"),
}

AUTOAVSR_DATASET = "chinese_lips_pinyin"
AUTOAVSR_VIDEO_DIR = "chinese_lips_video_seg24s"


@dataclass
class ManifestRow:
    sample_id: str
    split: str
    source_archive: str
    video_member: str
    autoavsr_dataset: str
    autoavsr_rel_path: str
    extracted_video_path: str
    hanzi_text: str
    pinyin_tokens: str
    pinyin_unit_tokens: str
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


def read_meta(dataset_root: Path, split: str, limit: int | None) -> list[dict[str, str]]:
    meta_name, _, _ = SPLITS[split]
    with (dataset_root / meta_name).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if limit and limit > 0:
        return rows[:limit]
    return rows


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


def count_unique_corpus_tokens(corpus_path: Path) -> int:
    tokens: set[str] = set()
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            tokens.update(tok for tok in line.split() if tok)
    return len(tokens)


def ensure_tokenizer(corpus_path: Path, tokenizer_dir: Path, vocab_size: int) -> tuple[Path, Path, int, int]:
    try:
        import sentencepiece as spm  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("sentencepiece required. Run with: uv run --with sentencepiece ...") from exc

    unique_token_count = count_unique_corpus_tokens(corpus_path)
    effective_vocab_size = max(vocab_size, unique_token_count + 1)  # +1 for <unk>.
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = tokenizer_dir / "pinyin"
    model_path = tokenizer_dir / "pinyin.model"
    units_path = tokenizer_dir / "pinyin_units.txt"
    spm.SentencePieceTrainer.Train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=effective_vocab_size,
        model_type="word",
        split_by_whitespace=True,
        character_coverage=1.0,
        bos_id=-1,
        eos_id=-1,
        unk_id=0,
        pad_id=-1,
        hard_vocab_limit=False,
    )
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    with units_path.open("w", encoding="utf-8") as handle:
        for idx in range(processor.GetPieceSize()):
            handle.write(f"{processor.IdToPiece(idx)} {idx + 1}\n")
    return model_path, units_path, effective_vocab_size, unique_token_count


def load_tokenizer(model_path: Path):
    try:
        import sentencepiece as spm  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("sentencepiece required. Run with: uv run --with sentencepiece ...") from exc
    return spm.SentencePieceProcessor(model_file=str(model_path))


def encode_pinyin(processor, tokens: list[str]) -> str:
    ids = processor.EncodeAsIds(" ".join(tokens))
    return " ".join(str(idx + 1) for idx in ids)


def to_unit_tokens(tokens: list[str], args: argparse.Namespace) -> list[str]:
    if args.unit_scheme == "syllable":
        return tokens
    if args.unit_scheme == "fixed_chunk":
        if args.chunk_size < 1:
            raise SystemExit("--chunk-size must be >= 1")
        return [
            args.chunk_separator.join(tokens[idx : idx + args.chunk_size])
            for idx in range(0, len(tokens), args.chunk_size)
        ]
    raise SystemExit(f"Unknown unit scheme: {args.unit_scheme}")


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_manifest(args: argparse.Namespace) -> dict[str, object]:
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    autoavsr_root = Path(args.autoavsr_root).expanduser().resolve() if args.autoavsr_root else output_dir / "autoavsr_data"
    label_dir = autoavsr_root / "labels"
    video_dir = autoavsr_root / AUTOAVSR_DATASET / AUTOAVSR_VIDEO_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    if args.extract_video:
        video_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[tuple[str, dict[str, str], str, str, str, list[str], list[str]]] = []
    missing_members: list[str] = []
    for split in args.splits:
        meta_rows = read_meta(dataset_root, split, args.limit_per_split)
        _, archive_name, archive_prefix = SPLITS[split]
        archive_path = dataset_root / archive_name
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            for row in meta_rows:
                sample_id = row["ID"]
                member = f"{archive_prefix}/{sample_id}.mp4"
                pinyin = to_toneless_pinyin(row["TEXT"])
                unit_tokens = to_unit_tokens(pinyin, args)
                if member not in names:
                    missing_members.append(f"{split}:{member}")
                raw_rows.append((split, row, archive_name, member, archive_prefix, pinyin, unit_tokens))

    corpus_path = output_dir / "pinyin_corpus.txt"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for _, row, _, _, _, _, unit_tokens in raw_rows:
            if unit_tokens:
                handle.write(" ".join(unit_tokens) + "\n")

    model_path = Path(args.sp_model_path).expanduser().resolve() if args.sp_model_path else None
    units_path = Path(args.dict_path).expanduser().resolve() if args.dict_path else None
    effective_vocab_size = None
    unique_unit_count = count_unique_corpus_tokens(corpus_path)
    if args.train_tokenizer:
        model_path, units_path, effective_vocab_size, unique_unit_count = ensure_tokenizer(
            corpus_path,
            output_dir / "tokenizer",
            args.vocab_size,
        )
    if not model_path or not units_path:
        raise SystemExit("Need --train-tokenizer or both --sp-model-path and --dict-path")
    processor = load_tokenizer(model_path)

    manifest: list[ManifestRow] = []
    split_label_lines: dict[str, list[str]] = {split: [] for split in args.splits}
    unk_id = processor.unk_id()
    unk_stats = {
        split: {"encoded_tokens": 0, "unk_tokens": 0, "unk_samples": 0}
        for split in args.splits
    }
    for split in args.splits:
        _, archive_name, _ = SPLITS[split]
        archive_path = dataset_root / archive_name
        split_items = [item for item in raw_rows if item[0] == split]
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            for _, meta, _, member, _, pinyin, unit_tokens in split_items:
                sample_id = meta["ID"]
                rel_path = f"{AUTOAVSR_VIDEO_DIR}/{sample_id}.mp4"
                extracted = video_dir / f"{sample_id}.mp4"
                status = "ok"
                notes = ""
                frame_count = None
                if member not in names:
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
                encoded_ids = processor.EncodeAsIds(" ".join(unit_tokens))
                unk_count = encoded_ids.count(unk_id)
                unk_stats[split]["encoded_tokens"] += len(encoded_ids)
                unk_stats[split]["unk_tokens"] += unk_count
                unk_stats[split]["unk_samples"] += int(unk_count > 0)
                token_ids = " ".join(str(idx + 1) for idx in encoded_ids)
                if status == "ok" and frame_count is not None:
                    split_label_lines[split].append(
                        f"{AUTOAVSR_DATASET},{rel_path},{frame_count},{token_ids}"
                    )
                manifest.append(
                    ManifestRow(
                        sample_id=sample_id,
                        split=split,
                        source_archive=archive_name,
                        video_member=member,
                        autoavsr_dataset=AUTOAVSR_DATASET,
                        autoavsr_rel_path=rel_path,
                        extracted_video_path=str(extracted) if args.extract_video else "",
                        hanzi_text=meta["TEXT"],
                        pinyin_tokens=" ".join(pinyin),
                        pinyin_unit_tokens=" ".join(unit_tokens),
                        token_ids=token_ids,
                        frame_count=frame_count,
                        status=status,
                        notes=notes,
                    )
                )

    manifest_jsonl = output_dir / "manifest.jsonl"
    with manifest_jsonl.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    write_csv(output_dir / "manifest.csv", [asdict(row) for row in manifest], list(asdict(manifest[0]).keys()))
    write_csv(
        output_dir / "pinyin_refs.csv",
        (
            {
                "sample_id": row.sample_id,
                "split": row.split,
                "hanzi_text": row.hanzi_text,
                "reference_pinyin": row.pinyin_tokens,
                "reference_unit_tokens": row.pinyin_unit_tokens,
            }
            for row in manifest
        ),
        ["sample_id", "split", "hanzi_text", "reference_pinyin", "reference_unit_tokens"],
    )

    label_files: dict[str, str] = {}
    for split, lines in split_label_lines.items():
        label_name = f"chinese_lips_pinyin_{split}.csv"
        label_path = label_dir / label_name
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        label_files[split] = str(label_path)

    by_split = {
        split: {
            "rows": sum(1 for row in manifest if row.split == split),
            "ok": sum(1 for row in manifest if row.split == split and row.status == "ok"),
            "labels": len(split_label_lines[split]),
        }
        for split in args.splits
    }
    encoded_token_count = sum(stats["encoded_tokens"] for stats in unk_stats.values())
    unk_token_count = sum(stats["unk_tokens"] for stats in unk_stats.values())
    summary = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "autoavsr_root": str(autoavsr_root),
        "sp_model_path": str(model_path),
        "dict_path": str(units_path),
        "unit_scheme": args.unit_scheme,
        "chunk_size": args.chunk_size if args.unit_scheme == "fixed_chunk" else None,
        "chunk_separator": args.chunk_separator if args.unit_scheme == "fixed_chunk" else None,
        "requested_vocab_size": args.vocab_size,
        "effective_vocab_size": effective_vocab_size,
        "unique_unit_count": unique_unit_count,
        "tokenizer_piece_count": processor.GetPieceSize(),
        "encoded_token_count": encoded_token_count,
        "unk_token_count": unk_token_count,
        "unk_token_rate": (unk_token_count / encoded_token_count) if encoded_token_count else None,
        "unk_by_split": {
            split: {
                **stats,
                "unk_token_rate": (stats["unk_tokens"] / stats["encoded_tokens"])
                if stats["encoded_tokens"]
                else None,
            }
            for split, stats in unk_stats.items()
        },
        "manifest_jsonl": str(manifest_jsonl),
        "label_files": label_files,
        "split_counts": by_split,
        "missing_member_count": len(missing_members),
        "status_counts": {
            status: sum(1 for row in manifest if row.status == status)
            for status in sorted({row.status for row in manifest})
        },
        "mean_syllable_tokens": (
            sum(len(row.pinyin_tokens.split()) for row in manifest) / len(manifest) if manifest else None
        ),
        "mean_unit_tokens": (
            sum(len(row.pinyin_unit_tokens.split()) for row in manifest) / len(manifest) if manifest else None
        ),
    }
    (output_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# AutoAVSR Pinyin Manifest Audit",
        "",
        f"- dataset_root: `{dataset_root}`",
        f"- autoavsr_root: `{autoavsr_root}`",
        f"- sp_model_path: `{model_path}`",
        f"- dict_path: `{units_path}`",
        f"- unit_scheme: `{args.unit_scheme}`",
        f"- chunk_size: `{args.chunk_size if args.unit_scheme == 'fixed_chunk' else ''}`",
        f"- requested_vocab_size: `{args.vocab_size}`",
        f"- effective_vocab_size: `{effective_vocab_size}`",
        f"- unique_unit_count: `{unique_unit_count}`",
        f"- unk_token_count: `{unk_token_count}`",
        f"- unk_token_rate: `{summary['unk_token_rate']}`",
        "",
        "| Split | Rows | OK | AutoAVSR labels |",
        "|---|---:|---:|---:|",
    ]
    for split, counts in by_split.items():
        lines.append(f"| {split} | {counts['rows']} | {counts['ok']} | {counts['labels']} |")
    lines.extend(["", f"Missing video members: `{len(missing_members)}`"])
    (output_dir / "manifest_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--autoavsr-root")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"], choices=sorted(SPLITS))
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--extract-video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--train-tokenizer", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--sp-model-path")
    parser.add_argument("--dict-path")
    parser.add_argument("--unit-scheme", choices=["syllable", "fixed_chunk"], default="syllable")
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--chunk-separator", default="_")
    return parser.parse_args()


def main() -> None:
    summary = build_manifest(parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
