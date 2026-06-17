#!/usr/bin/env python3
"""Score pinyin predictions with edit-distance PER."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_tok in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_tok in enumerate(hyp, start=1):
            cost = 0 if ref_tok == hyp_tok else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def expand_chunks(text: str, separator: str | None) -> str:
    if not separator:
        return text
    return " ".join(text.replace(separator, " ").split())


def score_rows(
    rows: list[dict[str, str]],
    ref_col: str,
    hyp_col: str,
    chunk_separator: str = "",
) -> tuple[dict[str, object], list[dict[str, object]]]:
    total_edits = 0
    total_ref = 0
    exact = 0
    out: list[dict[str, object]] = []
    for row in rows:
        ref_text = expand_chunks(row[ref_col], chunk_separator)
        hyp_text = expand_chunks(row[hyp_col], chunk_separator)
        ref = ref_text.split()
        hyp = hyp_text.split()
        edits = edit_distance(ref, hyp)
        total_edits += edits
        total_ref += len(ref)
        exact += int(ref == hyp)
        item = dict(row)
        item.update(
            {
                "edits": edits,
                "ref_tokens": len(ref),
                "hyp_tokens": len(hyp),
                "per": edits / len(ref) if ref else 0.0,
                "sequence_exact": ref == hyp,
            }
        )
        out.append(item)
    metrics = {
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref,
        "per": total_edits / total_ref if total_ref else None,
        "syllable_accuracy": 1.0 - (total_edits / total_ref) if total_ref else None,
        "sequence_exact_rate": exact / len(rows) if rows else None,
    }
    return metrics, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ref-col", default="reference_pinyin")
    parser.add_argument("--hyp-col", default="prediction_pinyin")
    parser.add_argument("--chunk-separator", default="")
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    metrics, scored = score_rows(rows, args.ref_col, args.hyp_col, args.chunk_separator)
    metrics["chunk_separator"] = args.chunk_separator
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output_dir / "scored_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0].keys()) if scored else [args.ref_col, args.hyp_col])
        writer.writeheader()
        writer.writerows(scored)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
