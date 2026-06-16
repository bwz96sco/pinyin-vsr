#!/usr/bin/env python3
"""Chinese-LiPS R00-R02 preflight runner.

This script produces smoke/sanity artifacts only. It does not train a model and
must not be used as performance evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


SPLITS = {
    "train": ("meta_train.csv", "processed_train.zip", "processed_train"),
    "valid": ("meta_valid.csv", "processed_val.zip", "processed_val"),
    "test": ("meta_test.csv", "processed_test.zip", "processed_test"),
}

EXPECTED_ARCHIVE_SHA256 = {
    "processed_train.zip": "1b153f840d8f5bd29bcc89cd46d602fe89066a6ae2420af51fcf5dbbb9a5cefe",
    "processed_val.zip": "cafd3aa2b53749dbb7026867873ea4db988162694fb8705aaa8024ec94fd2e9f",
    "processed_test.zip": "77726bcec79f6cc9ad09a3c814edd35f268308e5f4a4762c18b5797cf644deba",
}

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PINYIN_RE = re.compile(r"^[a-z]+$")


@dataclass
class SplitManifest:
    split: str
    metadata_file: str
    archive_file: str
    archive_prefix: str
    rows: int
    speakers: int
    topics: list[str]
    wav_entries: int
    mp4_entries: int
    missing_wav: int
    missing_mp4: int
    transcript_nonempty: int
    min_text_chars: int
    max_text_chars: int
    archive_sha256: str | None
    archive_sha256_expected: str | None
    archive_sha256_match: bool | None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def speaker_id(sample_id: str) -> str:
    return sample_id.rsplit("_", 1)[0]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def zip_media_entries(zip_path: Path) -> tuple[set[str], set[str]]:
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    wavs = {n for n in names if n.endswith(".wav")}
    mp4s = {n for n in names if n.endswith(".mp4")}
    return wavs, mp4s


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_env_snapshot(output_root: Path) -> Path:
    out = output_root / "environment_snapshot.json"
    commands: dict[str, object] = {}
    for name, cmd in {
        "nvidia_smi": ["nvidia-smi"],
        "disk_home": ["df", "-h", os.path.expanduser("~")],
        "disk_cwd": ["df", "-h", os.getcwd()],
    }.items():
        try:
            proc = subprocess.run(cmd, check=False, text=True, capture_output=True, timeout=30)
            commands[name] = {
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            commands[name] = {"error": repr(exc)}

    try:
        import torch  # type: ignore

        torch_info: dict[str, object] = {
            "version": getattr(torch, "__version__", None),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": getattr(torch.version, "cuda", None),
            "gpu_count": torch.cuda.device_count(),
        }
        if torch.cuda.is_available():
            torch_info["gpu0"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001 - optional dependency
        torch_info = {"error": repr(exc)}

    snapshot = {
        "timestamp_unix": time.time(),
        "host": socket.gethostname(),
        "user": os.environ.get("USER"),
        "cwd": os.getcwd(),
        "python": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch": torch_info,
        "commands": commands,
    }
    write_json(out, snapshot)
    return out


def run_manifest(dataset_root: Path, output_root: Path, hash_archives: bool) -> Path:
    run_dir = output_root / "R00_data_manifest"
    ensure_dir(run_dir)
    splits: list[SplitManifest] = []
    required_files = [
        "README.md",
        "meta_all.csv",
        "meta_train.csv",
        "meta_valid.csv",
        "meta_test.csv",
        "meta_test.json",
        "processed_train.zip",
        "processed_val.zip",
        "processed_test.zip",
    ]
    missing_required = [name for name in required_files if not (dataset_root / name).exists()]

    for split, (meta_name, zip_name, prefix) in SPLITS.items():
        rows = read_rows(dataset_root / meta_name)
        wavs, mp4s = zip_media_entries(dataset_root / zip_name)
        ids = [row["ID"] for row in rows]
        expected_wav = {f"{prefix}/{sample_id}.wav" for sample_id in ids}
        expected_mp4 = {f"{prefix}/{sample_id}.mp4" for sample_id in ids}
        text_lengths = [len(row.get("TEXT", "")) for row in rows]
        archive_sha = sha256_file(dataset_root / zip_name) if hash_archives else None
        expected_sha = EXPECTED_ARCHIVE_SHA256.get(zip_name)
        splits.append(
            SplitManifest(
                split=split,
                metadata_file=meta_name,
                archive_file=zip_name,
                archive_prefix=prefix,
                rows=len(rows),
                speakers=len({speaker_id(sample_id) for sample_id in ids}),
                topics=sorted({row["TOPIC"] for row in rows}),
                wav_entries=len(wavs),
                mp4_entries=len(mp4s),
                missing_wav=len(expected_wav - wavs),
                missing_mp4=len(expected_mp4 - mp4s),
                transcript_nonempty=sum(1 for row in rows if row.get("TEXT", "")),
                min_text_chars=min(text_lengths) if text_lengths else 0,
                max_text_chars=max(text_lengths) if text_lengths else 0,
                archive_sha256=archive_sha,
                archive_sha256_expected=expected_sha,
                archive_sha256_match=(archive_sha == expected_sha) if archive_sha and expected_sha else None,
            )
        )

    manifest = {
        "run_id": "R00_data_manifest",
        "dataset": "BAAI/Chinese-LiPS",
        "dataset_root": str(dataset_root),
        "license_note": "CC BY-NC-SA-4.0 shown in upstream README; research/non-commercial use only.",
        "missing_required_files": missing_required,
        "split_policy": "official Chinese-LiPS train/valid/test metadata files",
        "splits": [asdict(split) for split in splits],
        "verdict": "pass"
        if not missing_required
        and all(s.rows == s.wav_entries == s.mp4_entries for s in splits)
        and all(s.missing_wav == 0 and s.missing_mp4 == 0 for s in splits)
        and all(s.archive_sha256_match is not False for s in splits)
        else "fail",
    }
    out = run_dir / "data_manifest.json"
    write_json(out, manifest)
    return out


def hanzi_chars(text: str) -> list[str]:
    return CJK_RE.findall(text)


def import_pypinyin():
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "pypinyin is required. Run with: uv run --with pypinyin python scripts/chinese_lips_preflight.py ..."
        ) from exc
    return Style, lazy_pinyin


def text_to_toneless_pinyin(text: str) -> tuple[list[str], list[str]]:
    Style, lazy_pinyin = import_pypinyin()
    chars = hanzi_chars(text)
    syllables = lazy_pinyin(chars, style=Style.NORMAL, strict=False, errors=lambda item: [item])
    normalized = [item.lower().replace("ü", "v").replace("u:", "v") for item in syllables]
    unknown = [token for token in normalized if not PINYIN_RE.match(token)]
    return normalized, unknown


def run_pinyin(dataset_root: Path, output_root: Path, sample_limit: int) -> Path:
    run_dir = output_root / "R01_pinyin_label_sanity"
    ensure_dir(run_dir)
    audit_rows = []
    unknown_counter: Counter[str] = Counter()
    sample_records = []
    total_cjk = 0
    total_syllables = 0

    for split, (meta_name, _, _) in SPLITS.items():
        rows = read_rows(dataset_root / meta_name)[:sample_limit]
        split_cjk = 0
        split_syllables = 0
        split_unknown = 0
        for row in rows:
            syllables, unknown = text_to_toneless_pinyin(row["TEXT"])
            chars = hanzi_chars(row["TEXT"])
            split_cjk += len(chars)
            split_syllables += len(syllables)
            split_unknown += len(unknown)
            unknown_counter.update(unknown)
            if len(sample_records) < 10:
                sample_records.append(
                    {
                        "split": split,
                        "id": row["ID"],
                        "text": row["TEXT"],
                        "cjk_chars": "".join(chars),
                        "toneless_pinyin": syllables,
                    }
                )
        total_cjk += split_cjk
        total_syllables += split_syllables
        audit_rows.append(
            {
                "split": split,
                "rows_checked": len(rows),
                "cjk_chars": split_cjk,
                "syllables": split_syllables,
                "unknown_tokens": split_unknown,
                "unknown_rate": (split_unknown / split_syllables) if split_syllables else 0.0,
                "char_syllable_count_match": split_cjk == split_syllables,
            }
        )

    audit = {
        "run_id": "R01_pinyin_label_sanity",
        "policy": "Use pypinyin Style.NORMAL, strict=False, heteronym disabled; keep CJK only; lower-case; normalize ü/u: to v; drop punctuation and non-CJK chars.",
        "sample_limit_per_split": sample_limit,
        "totals": {
            "cjk_chars": total_cjk,
            "syllables": total_syllables,
            "unknown_tokens": sum(unknown_counter.values()),
            "unknown_rate": (sum(unknown_counter.values()) / total_syllables) if total_syllables else 0.0,
        },
        "splits": audit_rows,
        "unknown_top20": unknown_counter.most_common(20),
        "samples": sample_records,
        "verdict": "pass"
        if total_cjk == total_syllables and sum(unknown_counter.values()) == 0 and total_syllables > 0
        else "review",
    }
    json_out = run_dir / "pinyin_label_audit.json"
    write_json(json_out, audit)
    md_lines = [
        "# Pinyin Label Audit",
        "",
        f"- verdict: {audit['verdict']}",
        f"- sample_limit_per_split: {sample_limit}",
        f"- policy: {audit['policy']}",
        f"- total_cjk_chars: {total_cjk}",
        f"- total_syllables: {total_syllables}",
        f"- unknown_tokens: {sum(unknown_counter.values())}",
        "",
        "## Split Summary",
        "",
        "| split | rows_checked | cjk_chars | syllables | unknown_tokens | match |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in audit_rows:
        md_lines.append(
            f"| {row['split']} | {row['rows_checked']} | {row['cjk_chars']} | {row['syllables']} | "
            f"{row['unknown_tokens']} | {row['char_syllable_count_match']} |"
        )
    (run_dir / "pinyin_label_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_out


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_item in enumerate(ref, start=1):
        curr = [i]
        for j, hyp_item in enumerate(hyp, start=1):
            cost = 0 if ref_item == hyp_item else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def error_rate(ref: Iterable[str], hyp: Iterable[str]) -> float:
    ref_list = list(ref)
    hyp_list = list(hyp)
    if not ref_list:
        return 0.0 if not hyp_list else 1.0
    return edit_distance(ref_list, hyp_list) / len(ref_list)


def harmful_change_rate(records: list[dict[str, str]]) -> float:
    already_correct = [r for r in records if r["before"] == r["reference"]]
    if not already_correct:
        return 0.0
    harmful = [r for r in already_correct if r["after"] != r["reference"]]
    return len(harmful) / len(already_correct)


def run_metrics(output_root: Path) -> Path:
    run_dir = output_root / "R02_metric_sanity"
    ensure_dir(run_dir)
    checks = [
        {
            "name": "cer_exact",
            "value": error_rate("你好世界", "你好世界"),
            "expected": 0.0,
        },
        {
            "name": "cer_delete_one",
            "value": error_rate("你好世界", "你好世"),
            "expected": 0.25,
        },
        {
            "name": "per_delete_one",
            "value": error_rate(["ni", "hao", "shi", "jie"], ["ni", "hao", "shi"]),
            "expected": 0.25,
        },
        {
            "name": "harmful_change_rate",
            "value": harmful_change_rate(
                [
                    {"reference": "北京", "before": "北京", "after": "背景"},
                    {"reference": "上海", "before": "伤害", "after": "上海"},
                    {"reference": "广州", "before": "广州", "after": "广州"},
                ]
            ),
            "expected": 0.5,
        },
    ]
    for check in checks:
        check["pass"] = abs(float(check["value"]) - float(check["expected"])) < 1e-12
    out = {
        "run_id": "R02_metric_sanity",
        "metric_policy": {
            "CER": "Levenshtein distance over Unicode characters divided by reference character count.",
            "PER": "Levenshtein distance over pinyin token sequence divided by reference token count.",
            "harmful_change_rate": "Among samples correct before correction, fraction made incorrect after correction.",
        },
        "checks": checks,
        "verdict": "pass" if all(check["pass"] for check in checks) else "fail",
    }
    out_path = run_dir / "evaluator_sanity.json"
    write_json(out_path, out)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["all", "manifest", "pinyin", "metrics", "env"])
    parser.add_argument("--dataset-root", type=Path, required=False)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--hash-archives", action="store_true")
    parser.add_argument("--pinyin-sample-limit", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_root)
    outputs: dict[str, str] = {}
    if args.mode in {"all", "env"}:
        outputs["environment_snapshot"] = str(run_env_snapshot(args.output_root))
    if args.mode in {"all", "manifest"}:
        if args.dataset_root is None:
            raise SystemExit("--dataset-root is required for manifest/all")
        outputs["R00_data_manifest"] = str(run_manifest(args.dataset_root, args.output_root, args.hash_archives))
    if args.mode in {"all", "pinyin"}:
        if args.dataset_root is None:
            raise SystemExit("--dataset-root is required for pinyin/all")
        outputs["R01_pinyin_label_sanity"] = str(
            run_pinyin(args.dataset_root, args.output_root, args.pinyin_sample_limit)
        )
    if args.mode in {"all", "metrics"}:
        outputs["R02_metric_sanity"] = str(run_metrics(args.output_root))
    write_json(args.output_root / "preflight_summary.json", {"outputs": outputs})
    print(json.dumps({"outputs": outputs}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
