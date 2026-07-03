#!/usr/bin/env python3
"""Inventory uploaded CMLR raw files and split references.

This is a dataset-readiness audit only. It does not build a training manifest.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path


SPEAKERS = [f"s{idx}" for idx in range(1, 12)]
SPLITS = {"train": "train.csv", "valid": "val.csv", "test": "test.csv"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_split_ids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.startswith("._")
    ]


def id_to_members(sample_id: str) -> tuple[str, str, str]:
    speaker, rest = sample_id.split("/", 1)
    date, section = rest.split("_", 1)
    base = f"{speaker}/{date}/{section}"
    return f"{base}.mp4", f"{base}.wav", f"text/{base}.txt"


def zip_members(path: Path) -> set[str]:
    if not path.is_file() or path.name.startswith("._"):
        return set()
    with zipfile.ZipFile(path) as handle:
        return {
            item
            for item in handle.namelist()
            if item and not Path(item).name.startswith("._")
        }


def count_entries(root: Path, media: str) -> dict[str, object]:
    speaker_counts: dict[str, int] = {}
    missing_zips: list[str] = []
    bad_zips: list[str] = []
    total_entries = 0
    for speaker in SPEAKERS:
        zip_path = root / media / f"{speaker}.zip"
        if not zip_path.is_file():
            missing_zips.append(str(zip_path))
            continue
        try:
            members = zip_members(zip_path)
        except zipfile.BadZipFile:
            bad_zips.append(str(zip_path))
            members = set()
        ext = ".mp4" if media == "video" else ".wav"
        count = sum(1 for item in members if item.endswith(ext))
        speaker_counts[speaker] = count
        total_entries += count
    return {
        "speaker_counts": speaker_counts,
        "total_entries": total_entries,
        "missing_zips": missing_zips,
        "bad_zips": bad_zips,
    }


def text_entries(root: Path) -> dict[str, object]:
    path = root / "text.zip"
    if not path.is_file():
        return {"total_entries": 0, "missing": True, "bad_zip": False}
    try:
        members = zip_members(path)
    except zipfile.BadZipFile:
        return {"total_entries": 0, "missing": False, "bad_zip": True}
    return {
        "total_entries": sum(1 for item in members if item.endswith(".txt")),
        "missing": False,
        "bad_zip": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    ensure_dir(output_dir)

    splits: dict[str, dict[str, object]] = {}
    all_ids: list[str] = []
    for split, filename in SPLITS.items():
        path = root / filename
        ids = read_split_ids(path) if path.is_file() else []
        all_ids.extend(ids)
        speakers = Counter(item.split("/", 1)[0] for item in ids if "/" in item)
        splits[split] = {
            "path": str(path),
            "exists": path.is_file(),
            "rows": len(ids),
            "speaker_counts": dict(sorted(speakers.items())),
            "examples": ids[:5],
        }

    duplicate_ids = sorted(sample_id for sample_id, count in Counter(all_ids).items() if count > 1)
    split_sets = {split: set(read_split_ids(root / filename)) for split, filename in SPLITS.items() if (root / filename).is_file()}
    overlaps = {
        "train_valid": sorted(split_sets.get("train", set()) & split_sets.get("valid", set()))[:20],
        "train_test": sorted(split_sets.get("train", set()) & split_sets.get("test", set()))[:20],
        "valid_test": sorted(split_sets.get("valid", set()) & split_sets.get("test", set()))[:20],
    }

    video = count_entries(root, "video")
    audio = count_entries(root, "audio")
    text = text_entries(root)

    video_members_by_speaker = {
        speaker: zip_members(root / "video" / f"{speaker}.zip")
        for speaker in SPEAKERS
        if (root / "video" / f"{speaker}.zip").is_file()
    }
    audio_members_by_speaker = {
        speaker: zip_members(root / "audio" / f"{speaker}.zip")
        for speaker in SPEAKERS
        if (root / "audio" / f"{speaker}.zip").is_file()
    }
    text_members = zip_members(root / "text.zip") if (root / "text.zip").is_file() else set()

    missing_video: list[str] = []
    missing_audio: list[str] = []
    missing_text: list[str] = []
    malformed_ids: list[str] = []
    for sample_id in all_ids:
        try:
            mp4_member, wav_member, txt_member = id_to_members(sample_id)
        except ValueError:
            malformed_ids.append(sample_id)
            continue
        speaker = sample_id.split("/", 1)[0]
        if mp4_member not in video_members_by_speaker.get(speaker, set()):
            missing_video.append(sample_id)
        if wav_member not in audio_members_by_speaker.get(speaker, set()):
            missing_audio.append(sample_id)
        if txt_member not in text_members:
            missing_text.append(sample_id)

    macos_artifacts = [
        str(path)
        for path in root.rglob("*")
        if path.name.startswith("._") or path.name == "__MACOSX"
    ][:100]

    split_files_ok = all(item["exists"] and item["rows"] for item in splits.values())
    zips_ok = (
        not video["missing_zips"]
        and not video["bad_zips"]
        and not audio["missing_zips"]
        and not audio["bad_zips"]
        and not text["missing"]
        and not text["bad_zip"]
    )
    references_ok = not missing_video and not missing_audio and not missing_text and not malformed_ids
    split_ok = not duplicate_ids and not any(overlaps.values())
    inventory_verdict = "pass" if split_files_ok and zips_ok and references_ok and split_ok else "fail"
    training_status = "candidate_only_no_pinyin_manifest"

    report = {
        "dataset_root": str(root),
        "splits": splits,
        "duplicate_id_count": len(duplicate_ids),
        "duplicate_id_examples": duplicate_ids[:20],
        "split_overlap": overlaps,
        "video": video,
        "audio": audio,
        "text": text,
        "malformed_id_count": len(malformed_ids),
        "malformed_id_examples": malformed_ids[:20],
        "missing_video_count": len(missing_video),
        "missing_video_examples": missing_video[:20],
        "missing_audio_count": len(missing_audio),
        "missing_audio_examples": missing_audio[:20],
        "missing_text_count": len(missing_text),
        "missing_text_examples": missing_text[:20],
        "macos_artifact_examples": macos_artifacts,
        "inventory_verdict": inventory_verdict,
        "training_status": training_status,
        "training_blocker": "CMLR is uploaded and internally referenced, but no project pinyin training manifest has been built from it yet.",
    }
    (output_dir / "cmlr_inventory.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# CMLR Inventory Audit",
        "",
        f"- inventory_verdict: `{inventory_verdict}`",
        f"- training_status: `{training_status}`",
        f"- total_split_rows: `{sum(int(item['rows']) for item in splits.values())}`",
        f"- video_entries: `{video['total_entries']}`",
        f"- audio_entries: `{audio['total_entries']}`",
        f"- text_entries: `{text['total_entries']}`",
        f"- missing_video_count: `{len(missing_video)}`",
        f"- missing_audio_count: `{len(missing_audio)}`",
        f"- missing_text_count: `{len(missing_text)}`",
        "",
        "CMLR can be used as later control only after manifest conversion.",
    ]
    (output_dir / "cmlr_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "inventory_verdict": inventory_verdict, "training_status": training_status}, indent=2))
    return 0 if inventory_verdict == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
