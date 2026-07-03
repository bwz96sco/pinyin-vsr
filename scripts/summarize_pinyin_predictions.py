#!/usr/bin/env python3
"""Summarize pinyin prediction CSVs with PER and edit operation counts."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Iterable


def split_tokens(text: str) -> list[str]:
    return [token for token in text.strip().split() if token]


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Return substitutions, insertions, deletions for one token sequence pair."""
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(len(hyp) + 1)] for _ in range(len(ref) + 1)
    ]
    for i in range(1, len(ref) + 1):
        dp[i][0] = (i, 0, 0, i)
    for j in range(1, len(hyp) + 1):
        dp[0][j] = (j, 0, j, 0)
    for i, ref_token in enumerate(ref, start=1):
        for j, hyp_token in enumerate(hyp, start=1):
            if ref_token == hyp_token:
                match = dp[i - 1][j - 1]
            else:
                prev = dp[i - 1][j - 1]
                match = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])
            prev_del = dp[i - 1][j]
            delete = (prev_del[0] + 1, prev_del[1], prev_del[2], prev_del[3] + 1)
            prev_ins = dp[i][j - 1]
            insert = (prev_ins[0] + 1, prev_ins[1], prev_ins[2] + 1, prev_ins[3])
            dp[i][j] = min(match, delete, insert)
    _, subs, ins, dels = dp[len(ref)][len(hyp)]
    return subs, ins, dels


def safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = min(len(sorted_values) - 1, max(0, round((len(sorted_values) - 1) * q)))
    return float(sorted_values[index])


def summarize(rows: Iterable[dict[str, str]], cap: int) -> dict[str, object]:
    sample_count = 0
    total_ref = 0
    total_hyp = 0
    total_subs = 0
    total_ins = 0
    total_dels = 0
    exact = 0
    empty = 0
    short = 0
    cap_hits = 0
    longer_hyp = 0
    ratios: list[float] = []
    ref_lengths: list[int] = []
    hyp_lengths: list[int] = []
    hyp_length_counts: Counter[int] = Counter()

    for row in rows:
        ref = split_tokens(row.get("reference_pinyin", ""))
        hyp = split_tokens(row.get("prediction_pinyin", ""))
        ref_len = len(ref)
        hyp_len = len(hyp)
        subs, ins, dels = edit_ops(ref, hyp)

        sample_count += 1
        total_ref += ref_len
        total_hyp += hyp_len
        total_subs += subs
        total_ins += ins
        total_dels += dels
        exact += int(ref == hyp)
        empty += int(hyp_len == 0)
        short += int(hyp_len < max(1, int(ref_len * 0.5)))
        cap_hits += int(cap > 0 and hyp_len >= cap)
        longer_hyp += int(hyp_len > ref_len)
        ratios.append(safe_ratio(hyp_len, ref_len))
        ref_lengths.append(ref_len)
        hyp_lengths.append(hyp_len)
        hyp_length_counts[hyp_len] += 1

    total_edits = total_subs + total_ins + total_dels
    return {
        "sample_count": sample_count,
        "total_ref_tokens": total_ref,
        "total_hyp_tokens": total_hyp,
        "total_edits": total_edits,
        "per": safe_ratio(total_edits, total_ref),
        "sequence_exact_rate": safe_ratio(exact, sample_count),
        "substitutions": total_subs,
        "insertions": total_ins,
        "deletions": total_dels,
        "substitution_rate": safe_ratio(total_subs, total_ref),
        "insertion_rate": safe_ratio(total_ins, total_ref),
        "deletion_rate": safe_ratio(total_dels, total_ref),
        "empty_hypothesis_rate": safe_ratio(empty, sample_count),
        "short_hypothesis_rate": safe_ratio(short, sample_count),
        "longer_hypothesis_rate": safe_ratio(longer_hyp, sample_count),
        "cap": cap,
        "cap_hit_count": cap_hits,
        "cap_hit_rate": safe_ratio(cap_hits, sample_count),
        "mean_ref_len": statistics.fmean(ref_lengths) if ref_lengths else 0.0,
        "mean_hyp_len": statistics.fmean(hyp_lengths) if hyp_lengths else 0.0,
        "median_ref_len": statistics.median(ref_lengths) if ref_lengths else 0.0,
        "median_hyp_len": statistics.median(hyp_lengths) if hyp_lengths else 0.0,
        "mean_hyp_ref_length_ratio": statistics.fmean(ratios) if ratios else 0.0,
        "median_hyp_ref_length_ratio": statistics.median(ratios) if ratios else 0.0,
        "p10_hyp_ref_length_ratio": percentile(ratios, 0.10),
        "p90_hyp_ref_length_ratio": percentile(ratios, 0.90),
        "top_hyp_lengths": [
            {"length": length, "count": count}
            for length, count in hyp_length_counts.most_common(10)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cap", type=int, default=80)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        summary = summarize(csv.DictReader(handle), args.cap)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
