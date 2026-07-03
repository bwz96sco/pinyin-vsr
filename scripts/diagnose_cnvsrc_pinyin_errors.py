#!/usr/bin/env python3
"""General pinyin prediction error diagnostics for CNVSRC-road campaigns."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


INITIALS = (
    "zh",
    "ch",
    "sh",
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "j",
    "q",
    "x",
    "r",
    "z",
    "c",
    "s",
    "y",
    "w",
)


def split_initial_final(token: str) -> tuple[str, str]:
    token = token.lower()
    for initial in INITIALS:
        if token.startswith(initial):
            return initial, token[len(initial) :]
    return "", token


def edit_alignment(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int, list[tuple[str, str, str]]]:
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dist = [[0] * cols for _ in range(rows)]
    op = [[""] * cols for _ in range(rows)]
    for i in range(1, rows):
        dist[i][0] = i
        op[i][0] = "D"
    for j in range(1, cols):
        dist[0][j] = j
        op[0][j] = "I"
    for i, ref_tok in enumerate(ref, start=1):
        for j, hyp_tok in enumerate(hyp, start=1):
            if ref_tok == hyp_tok:
                candidates = [(dist[i - 1][j - 1], "M")]
            else:
                candidates = [(dist[i - 1][j - 1] + 1, "S")]
            candidates.extend([(dist[i - 1][j] + 1, "D"), (dist[i][j - 1] + 1, "I")])
            best_cost, best_op = min(candidates, key=lambda item: (item[0], "MSDI".index(item[1])))
            dist[i][j] = best_cost
            op[i][j] = best_op

    i = len(ref)
    j = len(hyp)
    subs = dels = ins = 0
    aligned: list[tuple[str, str, str]] = []
    while i > 0 or j > 0:
        current = op[i][j]
        if current == "M":
            aligned.append(("M", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif current == "S":
            subs += 1
            aligned.append(("S", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif current == "D":
            dels += 1
            aligned.append(("D", ref[i - 1], ""))
            i -= 1
        elif current == "I":
            ins += 1
            aligned.append(("I", "", hyp[j - 1]))
            j -= 1
        else:
            break
    aligned.reverse()
    return dist[len(ref)][len(hyp)], subs, dels, ins, aligned


def safe_ratio(num: int | float, den: int | float) -> float:
    return float(num) / float(den) if den else 0.0


def read_predictions(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def length_bucket(ref_len: int) -> str:
    if ref_len < 20:
        return "00-19"
    if ref_len < 30:
        return "20-29"
    if ref_len < 40:
        return "30-39"
    if ref_len < 60:
        return "40-59"
    return "60+"


def summarize_prediction(name: str, path: Path, example_limit: int) -> dict[str, Any]:
    rows = read_predictions(path)
    totals = Counter()
    substitutions: Counter[tuple[str, str]] = Counter()
    deletions: Counter[str] = Counter()
    insertions: Counter[str] = Counter()
    token_ref = Counter()
    token_sub = Counter()
    token_del = Counter()
    bucket_stats: dict[str, Counter[str]] = defaultdict(Counter)
    sample_rows: list[dict[str, Any]] = []
    same_initial = 0
    same_final = 0
    same_initial_or_final = 0

    for row in rows:
        ref = row.get("reference_pinyin", "").split()
        hyp = row.get("prediction_pinyin", "").split()
        edits, subs, dels, ins, aligned = edit_alignment(ref, hyp)
        totals["edits"] += edits
        totals["subs"] += subs
        totals["dels"] += dels
        totals["ins"] += ins
        totals["ref"] += len(ref)
        totals["hyp"] += len(hyp)
        totals["exact"] += int(ref == hyp)
        totals["short"] += int(len(hyp) < max(1, int(0.5 * len(ref))))
        totals["longer"] += int(len(hyp) > len(ref))
        bucket = length_bucket(len(ref))
        bucket_stats[bucket]["samples"] += 1
        bucket_stats[bucket]["edits"] += edits
        bucket_stats[bucket]["subs"] += subs
        bucket_stats[bucket]["dels"] += dels
        bucket_stats[bucket]["ins"] += ins
        bucket_stats[bucket]["ref"] += len(ref)
        bucket_stats[bucket]["hyp"] += len(hyp)

        for token in ref:
            token_ref[token] += 1
        for op, ref_tok, hyp_tok in aligned:
            if op == "S":
                substitutions[(ref_tok, hyp_tok)] += 1
                token_sub[ref_tok] += 1
                ref_i, ref_f = split_initial_final(ref_tok)
                hyp_i, hyp_f = split_initial_final(hyp_tok)
                same_initial += int(ref_i == hyp_i)
                same_final += int(ref_f == hyp_f)
                same_initial_or_final += int(ref_i == hyp_i or ref_f == hyp_f)
            elif op == "D":
                deletions[ref_tok] += 1
                token_del[ref_tok] += 1
            elif op == "I":
                insertions[hyp_tok] += 1

        sample_rows.append(
            {
                "sample_id": row.get("sample_id", ""),
                "per": safe_ratio(edits, len(ref)),
                "edits": edits,
                "substitutions": subs,
                "deletions": dels,
                "insertions": ins,
                "ref_tokens": len(ref),
                "hyp_tokens": len(hyp),
                "hyp_ref_ratio": safe_ratio(len(hyp), len(ref)),
                "reference_pinyin": row.get("reference_pinyin", ""),
                "prediction_pinyin": row.get("prediction_pinyin", ""),
            }
        )

    dominant = max(
        [("substitution", totals["subs"]), ("deletion", totals["dels"]), ("insertion", totals["ins"])],
        key=lambda item: item[1],
    )[0]
    bucket_rows = []
    for bucket, stats in sorted(bucket_stats.items()):
        bucket_rows.append(
            {
                "bucket": bucket,
                "samples": stats["samples"],
                "per": safe_ratio(stats["edits"], stats["ref"]),
                "substitution_rate": safe_ratio(stats["subs"], stats["ref"]),
                "deletion_rate": safe_ratio(stats["dels"], stats["ref"]),
                "insertion_rate": safe_ratio(stats["ins"], stats["ref"]),
                "hyp_ref_length_ratio": safe_ratio(stats["hyp"], stats["ref"]),
            }
        )

    token_rows = []
    for token, ref_count in token_ref.items():
        if ref_count < 20:
            continue
        token_rows.append(
            {
                "token": token,
                "ref_count": ref_count,
                "substitution_count": token_sub[token],
                "deletion_count": token_del[token],
                "error_rate": safe_ratio(token_sub[token] + token_del[token], ref_count),
            }
        )
    token_rows.sort(key=lambda item: (-item["error_rate"], -item["ref_count"], item["token"]))
    sample_rows.sort(key=lambda item: (-item["per"], -item["ref_tokens"], item["sample_id"]))

    return {
        "name": name,
        "predictions_csv": str(path),
        "sample_count": len(rows),
        "total_edits": totals["edits"],
        "total_substitutions": totals["subs"],
        "total_deletions": totals["dels"],
        "total_insertions": totals["ins"],
        "total_ref_tokens": totals["ref"],
        "total_hyp_tokens": totals["hyp"],
        "per": safe_ratio(totals["edits"], totals["ref"]),
        "substitution_rate": safe_ratio(totals["subs"], totals["ref"]),
        "deletion_rate": safe_ratio(totals["dels"], totals["ref"]),
        "insertion_rate": safe_ratio(totals["ins"], totals["ref"]),
        "sequence_exact_rate": safe_ratio(totals["exact"], len(rows)),
        "short_hypothesis_rate": safe_ratio(totals["short"], len(rows)),
        "longer_hypothesis_rate": safe_ratio(totals["longer"], len(rows)),
        "hyp_ref_length_ratio": safe_ratio(totals["hyp"], totals["ref"]),
        "dominant_error_type": dominant,
        "substitution_same_initial_rate": safe_ratio(same_initial, totals["subs"]),
        "substitution_same_final_rate": safe_ratio(same_final, totals["subs"]),
        "substitution_same_initial_or_final_rate": safe_ratio(same_initial_or_final, totals["subs"]),
        "length_buckets": bucket_rows,
        "top_substitutions": [
            {"reference": ref, "hypothesis": hyp, "count": count}
            for (ref, hyp), count in substitutions.most_common(40)
        ],
        "top_deletions": [{"reference": token, "count": count} for token, count in deletions.most_common(40)],
        "top_insertions": [{"hypothesis": token, "count": count} for token, count in insertions.most_common(40)],
        "worst_tokens_min20": token_rows[:40],
        "worst_examples": sample_rows[:example_limit],
    }


def parse_prediction_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"Bad --prediction spec: {spec!r}")
        name, path_text = spec.split("=", 1)
        parsed.append((name, Path(path_text).expanduser().resolve()))
    return parsed


def write_report(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# CNVSRC Pinyin Error Diagnostic",
        "",
        f"- primary: `{report['primary_name']}`",
        f"- gate: `{report['gate']['verdict']}`",
        f"- decision: {report['gate']['decision']}",
        "",
        "## Summary",
        "",
        "| run | PER | S | D | I | hyp/ref | exact | dominant | same initial | same final |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for item in report["runs"]:
        lines.append(
            f"| {item['name']} | {item['per']:.6f} | {item['substitution_rate']:.6f} | "
            f"{item['deletion_rate']:.6f} | {item['insertion_rate']:.6f} | "
            f"{item['hyp_ref_length_ratio']:.6f} | {item['sequence_exact_rate']:.6f} | "
            f"{item['dominant_error_type']} | {item['substitution_same_initial_rate']:.6f} | "
            f"{item['substitution_same_final_rate']:.6f} |"
        )
    if report["comparisons"]:
        lines.extend(["", "## Comparisons", ""])
        for item in report["comparisons"]:
            lines.append(
                f"- `{item['run']}` vs `{item['baseline']}`: PER delta `{item['per_delta']:.6f}`, "
                f"S delta `{item['substitution_delta']:.6f}`, D delta `{item['deletion_delta']:.6f}`, "
                f"I delta `{item['insertion_delta']:.6f}`"
            )
    primary = report.get("primary")
    if primary:
        lines.extend(["", "## Primary Length Buckets", ""])
        lines.append("| ref length | samples | PER | S | D | I | hyp/ref |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in primary["length_buckets"]:
            lines.append(
                f"| {item['bucket']} | {item['samples']} | {item['per']:.6f} | "
                f"{item['substitution_rate']:.6f} | {item['deletion_rate']:.6f} | "
                f"{item['insertion_rate']:.6f} | {item['hyp_ref_length_ratio']:.6f} |"
            )
        lines.extend(["", "## Top Substitutions", ""])
        for item in primary["top_substitutions"][:15]:
            lines.append(f"- `{item['reference']}` -> `{item['hypothesis']}`: {item['count']}")
        lines.extend(["", "## Worst Frequent Ref Tokens", ""])
        for item in primary["worst_tokens_min20"][:15]:
            lines.append(
                f"- `{item['token']}`: error `{item['error_rate']:.3f}`, "
                f"sub `{item['substitution_count']}`, del `{item['deletion_count']}`, ref `{item['ref_count']}`"
            )
        lines.extend(["", "## Worst Examples", ""])
        for item in primary["worst_examples"][:5]:
            lines.append(
                f"- `{item['sample_id']}` PER `{item['per']:.3f}`, "
                f"S/D/I `{item['substitutions']}/{item['deletions']}/{item['insertions']}`, "
                f"len `{item['hyp_tokens']}/{item['ref_tokens']}`"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", action="append", required=True, help="name=path. Repeatable.")
    parser.add_argument("--primary-name", required=True)
    parser.add_argument("--baseline-name")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--example-limit", type=int, default=20)
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    missing = []
    for name, path in parse_prediction_specs(args.prediction):
        if not path.exists():
            missing.append(f"{name}={path}")
            continue
        runs.append(summarize_prediction(name, path, args.example_limit))

    by_name = {item["name"]: item for item in runs}
    primary = by_name.get(args.primary_name)
    baseline = by_name.get(args.baseline_name) if args.baseline_name else None
    comparisons = []
    if primary and baseline:
        comparisons.append(
            {
                "run": primary["name"],
                "baseline": baseline["name"],
                "per_delta": primary["per"] - baseline["per"],
                "substitution_delta": primary["substitution_rate"] - baseline["substitution_rate"],
                "deletion_delta": primary["deletion_rate"] - baseline["deletion_rate"],
                "insertion_delta": primary["insertion_rate"] - baseline["insertion_rate"],
                "hyp_ref_delta": primary["hyp_ref_length_ratio"] - baseline["hyp_ref_length_ratio"],
            }
        )

    blocking = []
    if missing:
        blocking.append("missing_prediction_csv")
    if primary is None:
        blocking.append("missing_primary_prediction")
    gate = {
        "campaign_id": "C75A",
        "verdict": "pass" if not blocking else "incomplete",
        "blocking_failures": blocking,
        "missing_predictions": missing,
        "decision": (
            "C75A complete. Use this diagnostic to select the next CNVSRC-road improvement."
            if not blocking
            else "C75A incomplete. Fix missing primary prediction before selecting next training."
        ),
    }
    report = {
        "primary_name": args.primary_name,
        "baseline_name": args.baseline_name,
        "gate": gate,
        "primary": primary,
        "runs": runs,
        "comparisons": comparisons,
    }
    (output_dir / "c75a_cnvsrc_pinyin_error_diagnostic.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "gate_summary.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(output_dir / "c75a_cnvsrc_pinyin_error_diagnostic.md", report)
    print(json.dumps(gate, indent=2, ensure_ascii=False))
    return 0 if not blocking else 1


if __name__ == "__main__":
    raise SystemExit(main())
