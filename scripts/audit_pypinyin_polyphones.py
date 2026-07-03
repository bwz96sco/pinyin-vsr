#!/usr/bin/env python3
"""Audit char-by-char pypinyin labels against phrase-aware pypinyin labels."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def import_pypinyin():
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin python ...") from exc
    return Style, lazy_pinyin


def cjk_only(text: str) -> str:
    return "".join(CJK_RE.findall(text or ""))


def normalize_token(token: str) -> str:
    return token.lower().replace("u:", "v").replace("ü", "v")


def normalize_tokens(tokens: list[str]) -> list[str]:
    return [normalize_token(token) for token in tokens if token]


def diff_positions(a: list[str], b: list[str]) -> list[int]:
    n = min(len(a), len(b))
    positions = [idx for idx in range(n) if a[idx] != b[idx]]
    positions.extend(range(n, max(len(a), len(b))))
    return positions


def context(text: str, index: int, radius: int = 2) -> str:
    if not text:
        return ""
    start = max(0, index - radius)
    end = min(len(text), index + radius + 1)
    return text[start:end]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def choose_manual_review_rows(diff_rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in diff_rows:
        by_split[row["split"]].append(row)

    order = ["train", "valid", "test"]
    quotas = {"train": 60, "valid": 20, "test": 20}
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    for split in order:
        rows = by_split.get(split, [])
        quota = min(quotas.get(split, 0), len(rows))
        if quota <= 0:
            continue
        step = max(1, len(rows) // quota)
        picked = rows[::step][:quota]
        for row in picked:
            selected.append(row)
            seen.add(row["sample_id"])

    if len(selected) < limit:
        for row in diff_rows:
            if row["sample_id"] in seen:
                continue
            selected.append(row)
            seen.add(row["sample_id"])
            if len(selected) >= limit:
                break

    return selected[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refs-csv",
        type=Path,
        default=Path("runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv"),
        help="CSV with sample_id, split, hanzi_text, reference_pinyin.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/experiments/pinyin-vsr-full-training-readiness-2026/C74_pinyin_label_polyphone_audit"),
    )
    parser.add_argument("--manual-review-limit", type=int, default=100)
    args = parser.parse_args()

    Style, lazy_pinyin = import_pypinyin()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "run_id": "C74_pinyin_label_polyphone_audit",
        "refs_csv": str(args.refs_csv),
        "policy_legacy": "lazy_pinyin(list(cjk_text), Style.NORMAL, strict=False), lowercase, ü/u: -> v",
        "policy_phrase_aware": "lazy_pinyin(cjk_text, Style.NORMAL, strict=False), lowercase, ü/u: -> v",
        "does_not_modify_labels": True,
        "rows": 0,
        "splits": {},
        "sequence_mismatches": {
            "reference_vs_legacy_char_by_char_rows": 0,
            "reference_vs_phrase_aware_rows": 0,
            "legacy_char_by_char_vs_phrase_aware_rows": 0,
            "length_mismatch_rows": 0,
        },
        "tokens": {
            "total_reference_tokens": 0,
            "legacy_vs_phrase_diff_tokens": 0,
            "legacy_vs_phrase_diff_token_rate": 0.0,
        },
    }
    split_stats: dict[str, Counter[str]] = defaultdict(Counter)
    top_chars: Counter[str] = Counter()
    top_contexts: Counter[str] = Counter()
    top_changes: Counter[str] = Counter()
    diff_rows: list[dict[str, Any]] = []

    with args.refs_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "split", "hanzi_text", "reference_pinyin"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Missing required columns in {args.refs_csv}: {sorted(missing)}")

        for row in reader:
            sample_id = row["sample_id"]
            split = row["split"]
            text = row["hanzi_text"]
            chars = cjk_only(text)
            reference = row["reference_pinyin"].split()
            legacy = normalize_tokens(
                lazy_pinyin(list(chars), style=Style.NORMAL, strict=False, errors=lambda item: [item])
            )
            phrase = normalize_tokens(lazy_pinyin(chars, style=Style.NORMAL, strict=False, errors=lambda item: [item]))
            ref_legacy_diff = diff_positions(reference, legacy)
            ref_phrase_diff = diff_positions(reference, phrase)
            legacy_phrase_diff = diff_positions(legacy, phrase)

            summary["rows"] += 1
            summary["tokens"]["total_reference_tokens"] += len(reference)
            split_stats[split]["rows"] += 1
            split_stats[split]["tokens"] += len(reference)

            if ref_legacy_diff:
                summary["sequence_mismatches"]["reference_vs_legacy_char_by_char_rows"] += 1
                split_stats[split]["reference_vs_legacy_rows"] += 1
            if ref_phrase_diff:
                summary["sequence_mismatches"]["reference_vs_phrase_aware_rows"] += 1
                split_stats[split]["reference_vs_phrase_rows"] += 1
            if legacy_phrase_diff:
                summary["sequence_mismatches"]["legacy_char_by_char_vs_phrase_aware_rows"] += 1
                split_stats[split]["legacy_vs_phrase_rows"] += 1
                summary["tokens"]["legacy_vs_phrase_diff_tokens"] += len(legacy_phrase_diff)
                split_stats[split]["legacy_vs_phrase_diff_tokens"] += len(legacy_phrase_diff)
            if len({len(reference), len(legacy), len(phrase), len(chars)}) != 1:
                summary["sequence_mismatches"]["length_mismatch_rows"] += 1
                split_stats[split]["length_mismatch_rows"] += 1

            if legacy_phrase_diff:
                diffs = []
                for idx in legacy_phrase_diff:
                    char = chars[idx] if idx < len(chars) else ""
                    legacy_token = legacy[idx] if idx < len(legacy) else "<missing>"
                    phrase_token = phrase[idx] if idx < len(phrase) else "<missing>"
                    ref_token = reference[idx] if idx < len(reference) else "<missing>"
                    ctx = context(chars, idx)
                    change = f"{char}:{legacy_token}->{phrase_token}"
                    diffs.append(
                        {
                            "idx": idx,
                            "char": char,
                            "context": ctx,
                            "reference": ref_token,
                            "legacy": legacy_token,
                            "phrase": phrase_token,
                        }
                    )
                    top_chars[char] += 1
                    top_contexts[ctx] += 1
                    top_changes[change] += 1

                first = diffs[0]
                diff_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split,
                        "hanzi_text": text,
                        "cjk_text": chars,
                        "diff_count": len(diffs),
                        "first_diff_index": first["idx"],
                        "first_diff_char": first["char"],
                        "first_diff_context": first["context"],
                        "first_diff_reference": first["reference"],
                        "first_diff_legacy": first["legacy"],
                        "first_diff_phrase": first["phrase"],
                        "diffs_json": json.dumps(diffs, ensure_ascii=False),
                        "reference_pinyin": " ".join(reference),
                        "legacy_char_by_char_pinyin": " ".join(legacy),
                        "phrase_aware_pinyin": " ".join(phrase),
                    }
                )

    total_tokens = summary["tokens"]["total_reference_tokens"]
    diff_tokens = summary["tokens"]["legacy_vs_phrase_diff_tokens"]
    summary["tokens"]["legacy_vs_phrase_diff_token_rate"] = diff_tokens / total_tokens if total_tokens else 0.0
    summary["legacy_vs_phrase_row_rate"] = (
        summary["sequence_mismatches"]["legacy_char_by_char_vs_phrase_aware_rows"] / summary["rows"]
        if summary["rows"]
        else 0.0
    )
    summary["ref_vs_phrase_row_rate"] = (
        summary["sequence_mismatches"]["reference_vs_phrase_aware_rows"] / summary["rows"] if summary["rows"] else 0.0
    )
    summary["top_changes"] = [{"change": item, "count": count} for item, count in top_changes.most_common(50)]
    summary["top_changed_chars"] = [{"char": item, "count": count} for item, count in top_chars.most_common(50)]
    summary["top_changed_contexts"] = [{"context": item, "count": count} for item, count in top_contexts.most_common(100)]
    summary["splits"] = {
        split: {
            "rows": stats["rows"],
            "tokens": stats["tokens"],
            "reference_vs_legacy_rows": stats["reference_vs_legacy_rows"],
            "reference_vs_phrase_rows": stats["reference_vs_phrase_rows"],
            "legacy_vs_phrase_rows": stats["legacy_vs_phrase_rows"],
            "legacy_vs_phrase_row_rate": (stats["legacy_vs_phrase_rows"] / stats["rows"]) if stats["rows"] else 0.0,
            "legacy_vs_phrase_diff_tokens": stats["legacy_vs_phrase_diff_tokens"],
            "legacy_vs_phrase_diff_token_rate": (stats["legacy_vs_phrase_diff_tokens"] / stats["tokens"])
            if stats["tokens"]
            else 0.0,
            "length_mismatch_rows": stats["length_mismatch_rows"],
        }
        for split, stats in sorted(split_stats.items())
    }
    summary["verdict"] = "manual_review_required" if summary["legacy_vs_phrase_row_rate"] >= 0.05 else "low_label_noise"
    summary["recommendation"] = (
        "Do not overwrite labels. Manually review changed rows; if phrase-aware is mostly correct, create candidate refs side-by-side."
        if summary["verdict"] == "manual_review_required"
        else "Keep existing labels unless later evidence contradicts this audit."
    )

    diff_fieldnames = [
        "sample_id",
        "split",
        "hanzi_text",
        "cjk_text",
        "diff_count",
        "first_diff_index",
        "first_diff_char",
        "first_diff_context",
        "first_diff_reference",
        "first_diff_legacy",
        "first_diff_phrase",
        "diffs_json",
        "reference_pinyin",
        "legacy_char_by_char_pinyin",
        "phrase_aware_pinyin",
    ]
    write_csv(args.output_dir / "diff_rows.csv", diff_fieldnames, diff_rows)
    write_csv(args.output_dir / "manual_review_100.csv", diff_fieldnames, choose_manual_review_rows(diff_rows, args.manual_review_limit))
    write_csv(args.output_dir / "top_changed_chars.csv", ["char", "count"], summary["top_changed_chars"])
    write_csv(args.output_dir / "top_changed_phrases.csv", ["context", "count"], summary["top_changed_contexts"])
    write_csv(args.output_dir / "top_changes.csv", ["change", "count"], summary["top_changes"])

    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    report = [
        "# C74 Pinyin Label Polyphone Audit",
        "",
        f"Rows: `{summary['rows']}`",
        f"Legacy char-by-char vs phrase-aware changed rows: `{summary['sequence_mismatches']['legacy_char_by_char_vs_phrase_aware_rows']}` "
        f"(`{summary['legacy_vs_phrase_row_rate']:.4%}`)",
        f"Changed tokens: `{summary['tokens']['legacy_vs_phrase_diff_tokens']}` / `{total_tokens}` "
        f"(`{summary['tokens']['legacy_vs_phrase_diff_token_rate']:.4%}`)",
        f"Existing refs vs legacy char-by-char changed rows: `{summary['sequence_mismatches']['reference_vs_legacy_char_by_char_rows']}`",
        f"Existing refs vs phrase-aware changed rows: `{summary['sequence_mismatches']['reference_vs_phrase_aware_rows']}`",
        "",
        "## Verdict",
        "",
        f"`{summary['verdict']}`",
        "",
        summary["recommendation"],
        "",
        "## Split Summary",
        "",
        "| split | rows | changed rows | row rate | changed tokens | token rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, stats in summary["splits"].items():
        report.append(
            f"| {split} | {stats['rows']} | {stats['legacy_vs_phrase_rows']} | "
            f"{stats['legacy_vs_phrase_row_rate']:.4%} | {stats['legacy_vs_phrase_diff_tokens']} | "
            f"{stats['legacy_vs_phrase_diff_token_rate']:.4%} |"
        )
    report.extend(
        [
            "",
            "## Top Changes",
            "",
            "| change | count |",
            "|---|---:|",
        ]
    )
    for row in summary["top_changes"][:20]:
        report.append(f"| {row['change']} | {row['count']} |")
    report.extend(
        [
            "",
            "## Output Files",
            "",
            "- `summary.json`",
            "- `diff_rows.csv`",
            "- `manual_review_100.csv`",
            "- `top_changed_chars.csv`",
            "- `top_changed_phrases.csv`",
            "- `top_changes.csv`",
            "",
            "## Claim Boundary",
            "",
            "This audit shows label-policy disagreement, not final label truth. Manual review decides whether phrase-aware pypinyin is better for changed rows.",
            "",
        ]
    )
    (args.output_dir / "audit_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
