#!/usr/bin/env python3
"""Diagnose pinyin CTC prediction length/token collapse."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def load_units(units_path: Path) -> tuple[list[str], dict[str, int]]:
    token_to_id: dict[str, int] = {}
    with units_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            token, idx = line.rstrip("\n").rsplit(maxsplit=1)
            token_to_id[token] = int(idx)
    token_list = ["<blank>"] + [token for token, _idx in sorted(token_to_id.items(), key=lambda item: item[1])] + ["<eos>"]
    return token_list, token_to_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--units-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--short-ratio", type=float, default=0.5)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    token_list, token_to_id = load_units(Path(args.units_path).expanduser().resolve())
    rows = list(csv.DictReader(Path(args.predictions_csv).open("r", encoding="utf-8-sig", newline="")))
    token_counter: Counter[str] = Counter()
    examples: list[dict[str, object]] = []
    total_ref = 0
    total_hyp = 0
    short = 0
    blank = 0
    unknown_ref: Counter[str] = Counter()
    unknown_hyp: Counter[str] = Counter()
    ratios: list[float] = []
    for row in rows:
        ref = row["reference_pinyin"].split()
        hyp = row["prediction_pinyin"].split()
        token_counter.update(hyp)
        total_ref += len(ref)
        total_hyp += len(hyp)
        is_short = len(hyp) < max(1, int(args.short_ratio * len(ref)))
        short += int(is_short)
        blank += int(len(hyp) == 0)
        ratios.append(len(hyp) / len(ref) if ref else 0.0)
        unknown_ref.update(tok for tok in ref if tok not in token_to_id)
        unknown_hyp.update(tok for tok in hyp if tok not in token_to_id)
        if len(examples) < 12 and (is_short or len(hyp) == 0):
            examples.append(
                {
                    "sample_id": row.get("sample_id", ""),
                    "ref_tokens": len(ref),
                    "hyp_tokens": len(hyp),
                    "hyp_ref_ratio": len(hyp) / len(ref) if ref else 0.0,
                    "reference_pinyin": row["reference_pinyin"],
                    "prediction_pinyin": row["prediction_pinyin"],
                }
            )
    metrics = {
        "prediction_csv": args.predictions_csv,
        "sample_count": len(rows),
        "token_list_size": len(token_list),
        "blank_id": 0,
        "eos_id": len(token_list) - 1,
        "total_ref_tokens": total_ref,
        "total_hyp_tokens": total_hyp,
        "mean_ref_tokens": total_ref / len(rows) if rows else None,
        "mean_hyp_tokens": total_hyp / len(rows) if rows else None,
        "mean_hyp_ref_ratio": sum(ratios) / len(ratios) if ratios else None,
        "short_hypothesis_rate": short / len(rows) if rows else None,
        "blank_hypothesis_rate": blank / len(rows) if rows else None,
        "top_hyp_tokens": [{"token": tok, "count": count} for tok, count in token_counter.most_common(30)],
        "unknown_ref_tokens": [{"token": tok, "count": count} for tok, count in unknown_ref.most_common(30)],
        "unknown_hyp_tokens": [{"token": tok, "count": count} for tok, count in unknown_hyp.most_common(30)],
        "short_examples": examples,
        "verdict": "label_metric_ok_but_length_collapse" if not unknown_ref and not unknown_hyp and short else "needs_review",
    }
    (output_dir / "diagnostic_report.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    report = [
        "# Pinyin Prediction Diagnostic",
        "",
        f"Samples: `{metrics['sample_count']}`",
        f"Mean ref tokens: `{metrics['mean_ref_tokens']}`",
        f"Mean hyp tokens: `{metrics['mean_hyp_tokens']}`",
        f"Mean hyp/ref ratio: `{metrics['mean_hyp_ref_ratio']}`",
        f"Short hypothesis rate: `{metrics['short_hypothesis_rate']}`",
        f"Blank hypothesis rate: `{metrics['blank_hypothesis_rate']}`",
        f"Verdict: `{metrics['verdict']}`",
        "",
        "## Top Hyp Tokens",
        "",
    ]
    for item in metrics["top_hyp_tokens"][:15]:
        report.append(f"- `{item['token']}`: {item['count']}")
    report.extend(["", "## Short Examples", ""])
    for item in examples[:5]:
        report.append(f"- `{item['sample_id']}` ref `{item['ref_tokens']}` hyp `{item['hyp_tokens']}`")
    (output_dir / "diagnostic_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
