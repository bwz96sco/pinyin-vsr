#!/usr/bin/env python3
"""R40 failure/subset analysis for capped pinyin-VSR campaign."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import r10_char_baseline as base


def import_pypinyin():
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin python scripts/analysis_controls.py ...") from exc
    return Style, lazy_pinyin


def text_to_toneless_pinyin(text: str) -> list[str]:
    Style, lazy_pinyin = import_pypinyin()
    chars = base.cjk_only(text)
    syllables = lazy_pinyin(list(chars), style=Style.NORMAL, strict=False, errors=lambda item: [item])
    return [item.lower().replace("ü", "v").replace("u:", "v") for item in syllables]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    base.ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def metric_summary(name: str, rows: list[dict[str, object]], cer_key: str = "cer") -> dict[str, object]:
    total_edits = 0
    total_ref = 0
    for row in rows:
        if cer_key == "cer":
            total_edits += int(float(row.get("edits", 0)))
            total_ref += int(float(row.get("ref_chars", 0)))
        else:
            total_edits += int(float(row.get("after_edits", 0)))
            total_ref += int(float(row.get("ref_chars", 0)))
    return {"subset": name, "sample_count": len(rows), "total_edits": total_edits, "total_ref": total_ref, "cer": total_edits / total_ref if total_ref else None}


def build_homophone_tokens(rows: list[dict[str, str]]) -> set[str]:
    token_chars: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        reference = base.cjk_only(row["reference"])
        pinyin = text_to_toneless_pinyin(reference)
        for char, token in zip(reference, pinyin):
            token_chars[token].add(char)
    return {token for token, chars in token_chars.items() if len(chars) > 1}


def id_map(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["id"]: row for row in rows}


def maybe_read(path: Path | None) -> list[dict[str, str]]:
    if path and path.is_file():
        return read_csv(path)
    return []


def run(args: argparse.Namespace) -> dict[str, object]:
    run_dir = args.output_root / args.run_id
    base.ensure_dir(run_dir)

    r10_char = [row for row in read_csv(args.r10_char_predictions) if row["split"] == args.split]
    r20_char = [row for row in read_csv(args.r20_char_predictions) if row["split"] == args.split]
    r20_pinyin = [row for row in read_csv(args.r20_pinyin_predictions) if row["split"] == args.split]
    r21_rows = [row for row in maybe_read(args.r21_corrections) if row.get("split") == args.split]
    r31_rows = [row for row in maybe_read(args.r31_corrections) if row.get("split") == args.split]

    r20_char_map = id_map(r20_char)
    r20_pinyin_map = id_map(r20_pinyin)
    homophone_tokens = build_homophone_tokens(r20_char)

    pinyin_helpful_ids: set[str] = set()
    homophone_ids: set[str] = set()
    for row in r20_char:
        reference = base.cjk_only(row["reference"])
        derived_pinyin = text_to_toneless_pinyin(base.cjk_only(row["prediction"]))
        ref_pinyin = text_to_toneless_pinyin(reference)
        derived_per = base.error_rate(ref_pinyin, derived_pinyin)
        pinyin_row = r20_pinyin_map.get(row["id"])
        model_per = float(pinyin_row["per"]) if pinyin_row else 1.0
        if model_per < derived_per:
            pinyin_helpful_ids.add(row["id"])
        if any(token in homophone_tokens for token in ref_pinyin):
            homophone_ids.add(row["id"])

    short_rows = [row for row in r20_char if int(row["ref_chars"]) <= 20]
    medium_rows = [row for row in r20_char if 20 < int(row["ref_chars"]) <= 36]
    long_rows = [row for row in r20_char if int(row["ref_chars"]) > 36]
    subset_rows: list[dict[str, object]] = [
        metric_summary("r10_all", r10_char),
        metric_summary("r20_all", r20_char),
        metric_summary("r20_pinyin_helpful", [r20_char_map[i] for i in sorted(pinyin_helpful_ids)]),
        metric_summary("homophone_heavy", [r20_char_map[i] for i in sorted(homophone_ids)]),
        metric_summary("short_ref_len_le_20", short_rows),
        metric_summary("medium_ref_len_21_36", medium_rows),
        metric_summary("long_ref_len_gt_36", long_rows),
    ]
    if r21_rows:
        subset_rows.append(metric_summary("r21_llm_after_all", r21_rows, cer_key="after_cer"))
    if r31_rows:
        subset_rows.append(metric_summary("r31_shuffled_after_all", r31_rows, cer_key="after_cer"))

    examples: list[dict[str, object]] = []
    for row in sorted(r20_char, key=lambda item: float(item["cer"]), reverse=True)[:10]:
        examples.append(
            {
                "id": row["id"],
                "reference": row["reference"],
                "r10_prediction": id_map(r10_char).get(row["id"], {}).get("prediction", ""),
                "r20_prediction": row["prediction"],
                "r20_cer": row["cer"],
                "r20_pinyin": r20_pinyin_map.get(row["id"], {}).get("prediction_pinyin", ""),
            }
        )

    write_csv(run_dir / "subset_metrics.csv", subset_rows, ["subset", "sample_count", "total_edits", "total_ref", "cer"])
    base.write_json(run_dir / "examples.json", examples)
    base.write_json(
        run_dir / "metrics.json",
        {
            "run_id": args.run_id,
            "status": "completed_partial" if not (r21_rows and r31_rows) else "completed",
            "split": args.split,
            "homophone_token_count": len(homophone_tokens),
            "pinyin_helpful_count": len(pinyin_helpful_ids),
            "has_r21": bool(r21_rows),
            "has_r31": bool(r31_rows),
            "claim_boundary": "Subset analysis follows capped protocol; LLM fields are partial if correction runs are blocked.",
        },
    )

    md = [
        "# R40 Failure Analysis",
        "",
        f"- split: {args.split}",
        f"- status: {'completed' if r21_rows and r31_rows else 'completed_partial'}",
        f"- homophone_token_count: {len(homophone_tokens)}",
        f"- pinyin_helpful_count: {len(pinyin_helpful_ids)}",
        f"- has_r21: {bool(r21_rows)}",
        f"- has_r31: {bool(r31_rows)}",
        "",
        "## Subset Metrics",
        "",
        "| subset | samples | CER |",
        "|---|---:|---:|",
    ]
    for row in subset_rows:
        cer = row["cer"]
        md.append(f"| {row['subset']} | {row['sample_count']} | {cer if cer is not None else 'NA'} |")
    md.extend(["", "## Worst R20 Examples", ""])
    for ex in examples[:5]:
        md.append(f"- `{ex['id']}` CER {ex['r20_cer']}: {ex['reference']} => {ex['r20_prediction']}")
    (run_dir / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (run_dir / "execution_log.md").write_text(f"# {args.run_id} Execution Log\n\n- status: completed\n- split: {args.split}\n", encoding="utf-8")
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", default="R40_homophone_failure_analysis")
    parser.add_argument("--split", default="test")
    parser.add_argument("--r10-char-predictions", type=Path, required=True)
    parser.add_argument("--r20-char-predictions", type=Path, required=True)
    parser.add_argument("--r20-pinyin-predictions", type=Path, required=True)
    parser.add_argument("--r21-corrections", type=Path)
    parser.add_argument("--r31-corrections", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = run(args)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
