#!/usr/bin/env python3
"""Build a bounded Chinese-LiPS visual/data-quality audit packet.

The script samples manifest rows, extracts matching FACE mp4/WAV files from the
Chinese-LiPS processed archives when needed, writes objective video/audio stats,
and creates contact sheets for manual quality review.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import tempfile
import wave
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path


SPLIT_TO_ARCHIVE = {
    "train": "processed_train.zip",
    "valid": "processed_val.zip",
    "val": "processed_val.zip",
    "test": "processed_test.zip",
}

SPLIT_TO_MEMBER_DIR = {
    "train": "processed_train",
    "valid": "processed_val",
    "val": "processed_val",
    "test": "processed_test",
}


@dataclass
class ManifestRow:
    sample_id: str
    split: str
    source_archive: str
    video_member: str
    hanzi_text: str
    pinyin_tokens: str
    frame_count_hint: int | None


@dataclass
class AuditRow:
    sample_id: str
    split: str
    bucket: str
    hanzi_text: str
    pinyin_token_count: int
    expected_video_member: str
    video_path: str
    wav_path: str
    video_exists: bool
    wav_exists: bool
    video_readable: bool
    frame_count: int
    width: int
    height: int
    fps: float
    video_duration_sec: float
    audio_duration_sec: float | None
    av_duration_delta_sec: float | None
    mean_luma: float | None
    dark_frame_rate: float | None
    motion_mean_absdiff: float | None
    contact_sheet_path: str
    auto_quality_flag: str
    manual_face_crop_quality: str
    manual_lip_visibility: str
    manual_transcript_alignment: str
    manual_av_sync: str
    manual_usable: str
    manual_notes: str


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            frame_count_text = row.get("frame_count") or ""
            rows.append(
                ManifestRow(
                    sample_id=row["sample_id"],
                    split=row["split"],
                    source_archive=row.get("source_archive") or SPLIT_TO_ARCHIVE.get(row["split"], ""),
                    video_member=row.get("video_member") or f"{SPLIT_TO_MEMBER_DIR[row['split']]}/{row['sample_id']}.mp4",
                    hanzi_text=row.get("hanzi_text") or row.get("TEXT") or "",
                    pinyin_tokens=row.get("pinyin_tokens") or "",
                    frame_count_hint=int(frame_count_text) if frame_count_text.isdigit() else None,
                )
            )
    return rows


def token_count(row: ManifestRow) -> int:
    if row.pinyin_tokens:
        return len(row.pinyin_tokens.split())
    return len(row.hanzi_text)


def bucket_rows(rows: list[ManifestRow], split: str, per_split: int, include_ids: list[str]) -> list[tuple[str, ManifestRow]]:
    split_rows = [row for row in rows if row.split == split]
    if not split_rows:
        return []
    chosen: list[tuple[str, ManifestRow]] = []
    seen: set[str] = set()

    for wanted in include_ids:
        for row in split_rows:
            if wanted in row.sample_id and row.sample_id not in seen:
                chosen.append(("forced", row))
                seen.add(row.sample_id)
                break

    quotas = [("short", 1 / 6), ("medium", 0.5), ("long", 5 / 6)]
    quota_each = max(1, math.ceil(per_split / len(quotas)))
    ranked = sorted(split_rows, key=token_count)
    last_index = len(ranked) - 1
    for bucket, quantile in quotas:
        center = int(round(last_index * quantile))
        start = max(0, center - quota_each * 3)
        end = min(len(ranked), center + quota_each * 3 + 1)
        candidates = ranked[start:end]
        candidates.sort(key=lambda row: (abs(token_count(row) - token_count(ranked[center])), row.sample_id))
        for row in candidates:
            if len([item for item in chosen if item[1].split == split]) >= per_split:
                break
            if row.sample_id in seen:
                continue
            chosen.append((bucket, row))
            seen.add(row.sample_id)
            if len([item for item in chosen if item[0] == bucket and item[1].split == split]) >= quota_each:
                break

    for row in ranked:
        if len([item for item in chosen if item[1].split == split]) >= per_split:
            break
        if row.sample_id not in seen:
            chosen.append(("fill", row))
            seen.add(row.sample_id)
    return chosen[:per_split]


def select_rows(rows: list[ManifestRow], per_split: int, include_ids: list[str]) -> list[tuple[str, ManifestRow]]:
    selected: list[tuple[str, ManifestRow]] = []
    for split in ("train", "valid", "test"):
        selected.extend(bucket_rows(rows, split, per_split, include_ids))
    return selected


def extract_member(zip_path: Path, member: str, target: Path) -> bool:
    if target.exists():
        return True
    if not zip_path.is_file():
        return False
    with zipfile.ZipFile(zip_path) as zf:
        if member not in zf.namelist():
            return False
        ensure_dir(target.parent)
        with zf.open(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return True


def wav_member_for(video_member: str) -> str:
    return video_member.rsplit(".", 1)[0] + ".wav"


def audio_duration(path: Path) -> float | None:
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate()
            return frames / rate if rate else None
    except Exception:
        return None


def analyze_video(video_path: Path, contact_path: Path, frames_per_sheet: int) -> dict[str, object]:
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless and numpy required.") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "video_readable": False,
            "frame_count": 0,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "duration": 0.0,
            "mean_luma": None,
            "dark_frame_rate": None,
            "motion_mean_absdiff": None,
            "contact_sheet_path": "",
        }
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    indices = []
    if frame_count > 0:
        indices = sorted(set(int(round(i)) for i in np.linspace(0, max(0, frame_count - 1), frames_per_sheet)))

    luma_values: list[float] = []
    dark_flags: list[bool] = []
    motion_values: list[float] = []
    thumbnails = []
    prev_gray = None
    selected = set(indices)
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        luma_values.append(mean)
        dark_flags.append(mean < 10.0)
        if prev_gray is not None:
            motion_values.append(float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))))
        prev_gray = gray
        if index in selected:
            thumb = cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA)
            cv2.putText(thumb, str(index), (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
            thumbnails.append(thumb)
        index += 1
    cap.release()

    if thumbnails:
        sheet = np.concatenate(thumbnails, axis=1)
        ensure_dir(contact_path.parent)
        cv2.imwrite(str(contact_path), sheet)

    return {
        "video_readable": True,
        "frame_count": frame_count or index,
        "width": width,
        "height": height,
        "fps": fps,
        "duration": (frame_count / fps) if frame_count and fps else 0.0,
        "mean_luma": statistics.mean(luma_values) if luma_values else None,
        "dark_frame_rate": (sum(dark_flags) / len(dark_flags)) if dark_flags else None,
        "motion_mean_absdiff": statistics.mean(motion_values) if motion_values else None,
        "contact_sheet_path": str(contact_path) if thumbnails else "",
    }


def build_global_contact_sheet(contact_paths: list[Path], output_path: Path, cols: int) -> None:
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception:
        return
    images = [cv2.imread(str(path)) for path in contact_paths if path.is_file()]
    images = [image for image in images if image is not None]
    if not images:
        return
    h = max(image.shape[0] for image in images)
    w = max(image.shape[1] for image in images)
    normalized = []
    for image in images:
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        canvas[: image.shape[0], : image.shape[1]] = image
        normalized.append(canvas)
    rows = []
    for start in range(0, len(normalized), cols):
        chunk = normalized[start : start + cols]
        while len(chunk) < cols:
            chunk.append(np.full((h, w, 3), 255, dtype=np.uint8))
        rows.append(np.concatenate(chunk, axis=1))
    ensure_dir(output_path.parent)
    cv2.imwrite(str(output_path), np.concatenate(rows, axis=0))


def quality_flag(stats: dict[str, object], audio_delta: float | None) -> str:
    flags = []
    if not stats["video_readable"]:
        flags.append("unreadable_video")
    if stats["frame_count"] and int(stats["frame_count"]) < 16:
        flags.append("very_short_video")
    if stats["dark_frame_rate"] is not None and float(stats["dark_frame_rate"]) > 0.05:
        flags.append("dark_frames")
    if stats["motion_mean_absdiff"] is not None and float(stats["motion_mean_absdiff"]) < 0.5:
        flags.append("low_motion")
    if audio_delta is not None and abs(audio_delta) > 0.5:
        flags.append("av_duration_delta")
    return ";".join(flags) if flags else "auto_pass"


def write_csv(path: Path, rows: list[AuditRow]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_report(path: Path, rows: list[AuditRow], global_sheet: Path) -> None:
    auto_pass = sum(1 for row in rows if row.auto_quality_flag == "auto_pass")
    readable = sum(1 for row in rows if row.video_readable)
    lines = [
        "# R10 Dataset Manual Audit Packet",
        "",
        f"- samples: `{len(rows)}`",
        f"- video readable: `{readable}/{len(rows)}`",
        f"- auto pass: `{auto_pass}/{len(rows)}`",
        f"- contact sheet: `{global_sheet}`",
        "",
        "Manual fields remain blank by design: review contact sheets/videos and fill `manual_review_template.csv`.",
        "",
        "| split | sample_id | tokens | frames | duration | audio_delta | auto_flag | contact |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        delta = "" if row.av_duration_delta_sec is None else f"{row.av_duration_delta_sec:.3f}"
        lines.append(
            f"| {row.split} | {row.sample_id} | {row.pinyin_token_count} | {row.frame_count} | "
            f"{row.video_duration_sec:.3f} | {delta} | {row.auto_quality_flag} | {row.contact_sheet_path} |"
        )
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples-per-split", type=int, default=10)
    parser.add_argument("--frames-per-sample", type=int, default=5)
    parser.add_argument("--include-id-contains", nargs="*", default=["102_24_M_KJ"])
    parser.add_argument("--keep-extracted", action="store_true")
    args = parser.parse_args()

    manifest = read_manifest(Path(args.manifest_csv))
    selected = select_rows(manifest, args.samples_per_split, args.include_id_contains)
    output_dir = Path(args.output_dir)
    dataset_root = Path(args.dataset_root)
    extract_root = output_dir / "extracted_media"
    contact_root = output_dir / "contact_sheets"
    ensure_dir(extract_root)
    ensure_dir(contact_root)

    audit_rows: list[AuditRow] = []
    contact_paths: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="chinese_lips_audit_") as tmp:
        tmp_root = extract_root if args.keep_extracted else Path(tmp)
        for bucket, row in selected:
            zip_name = row.source_archive or SPLIT_TO_ARCHIVE.get(row.split, "")
            zip_path = dataset_root / zip_name
            video_member = row.video_member
            wav_member = wav_member_for(video_member)
            video_target = tmp_root / video_member
            wav_target = tmp_root / wav_member
            video_exists = extract_member(zip_path, video_member, video_target)
            wav_exists = extract_member(zip_path, wav_member, wav_target)
            contact_path = contact_root / f"{row.split}_{row.sample_id}.jpg"
            stats = analyze_video(video_target, contact_path, args.frames_per_sample) if video_exists else {
                "video_readable": False,
                "frame_count": 0,
                "width": 0,
                "height": 0,
                "fps": 0.0,
                "duration": 0.0,
                "mean_luma": None,
                "dark_frame_rate": None,
                "motion_mean_absdiff": None,
                "contact_sheet_path": "",
            }
            if contact_path.is_file():
                contact_paths.append(contact_path)
            audio_sec = audio_duration(wav_target) if wav_exists else None
            video_sec = float(stats["duration"] or 0.0)
            delta = (video_sec - audio_sec) if audio_sec is not None else None
            audit_rows.append(
                AuditRow(
                    sample_id=row.sample_id,
                    split=row.split,
                    bucket=bucket,
                    hanzi_text=row.hanzi_text,
                    pinyin_token_count=token_count(row),
                    expected_video_member=video_member,
                    video_path=str(video_target) if video_exists and args.keep_extracted else "",
                    wav_path=str(wav_target) if wav_exists and args.keep_extracted else "",
                    video_exists=video_exists,
                    wav_exists=wav_exists,
                    video_readable=bool(stats["video_readable"]),
                    frame_count=int(stats["frame_count"] or 0),
                    width=int(stats["width"] or 0),
                    height=int(stats["height"] or 0),
                    fps=float(stats["fps"] or 0.0),
                    video_duration_sec=video_sec,
                    audio_duration_sec=audio_sec,
                    av_duration_delta_sec=delta,
                    mean_luma=stats["mean_luma"],
                    dark_frame_rate=stats["dark_frame_rate"],
                    motion_mean_absdiff=stats["motion_mean_absdiff"],
                    contact_sheet_path=str(contact_path) if contact_path.is_file() else "",
                    auto_quality_flag=quality_flag(stats, delta),
                    manual_face_crop_quality="pending",
                    manual_lip_visibility="pending",
                    manual_transcript_alignment="pending",
                    manual_av_sync="pending",
                    manual_usable="pending",
                    manual_notes="",
                )
            )

    if not audit_rows:
        raise SystemExit("No audit rows selected.")

    audit_csv = output_dir / "audit_samples.csv"
    template_csv = output_dir / "manual_review_template.csv"
    write_csv(audit_csv, audit_rows)
    write_csv(template_csv, audit_rows)
    global_sheet = output_dir / "contact_sheet_all.jpg"
    build_global_contact_sheet(contact_paths, global_sheet, cols=3)
    auto_pass = sum(1 for row in audit_rows if row.auto_quality_flag == "auto_pass")
    write_json(
        output_dir / "audit_summary.json",
        {
            "manifest_csv": args.manifest_csv,
            "dataset_root": args.dataset_root,
            "sample_count": len(audit_rows),
            "samples_per_split": args.samples_per_split,
            "auto_pass_count": auto_pass,
            "auto_pass_rate": auto_pass / len(audit_rows),
            "video_readable_count": sum(1 for row in audit_rows if row.video_readable),
            "wav_exists_count": sum(1 for row in audit_rows if row.wav_exists),
            "manual_review_status": "pending",
            "gate": "manual usable rate must be >= 0.80 before training",
            "outputs": {
                "audit_samples_csv": str(audit_csv),
                "manual_review_template_csv": str(template_csv),
                "contact_sheet_all": str(global_sheet),
            },
        },
    )
    write_report(output_dir / "audit_report.md", audit_rows, global_sheet)


if __name__ == "__main__":
    main()
