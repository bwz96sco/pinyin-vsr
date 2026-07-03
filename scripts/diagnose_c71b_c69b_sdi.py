#!/usr/bin/env python3
"""C71B diagnostic: summarize C69B PER, S/D/I, length, and common errors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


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
            candidates.extend(
                [
                    (dist[i - 1][j] + 1, "D"),
                    (dist[i][j - 1] + 1, "I"),
                ]
            )
            best_cost, best_op = min(candidates, key=lambda item: (item[0], "MSDI".index(item[1])))
            dist[i][j] = best_cost
            op[i][j] = best_op
    i = len(ref)
    j = len(hyp)
    substitutions = 0
    deletions = 0
    insertions = 0
    aligned: list[tuple[str, str, str]] = []
    while i > 0 or j > 0:
        current = op[i][j]
        if current == "M":
            aligned.append(("M", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif current == "S":
            substitutions += 1
            aligned.append(("S", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif current == "D":
            deletions += 1
            aligned.append(("D", ref[i - 1], ""))
            i -= 1
        elif current == "I":
            insertions += 1
            aligned.append(("I", "", hyp[j - 1]))
            j -= 1
        else:
            break
    aligned.reverse()
    return dist[len(ref)][len(hyp)], substitutions, deletions, insertions, aligned


def read_predictions(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def summarize_predictions(name: str, path: Path, example_limit: int) -> dict[str, Any]:
    rows = read_predictions(path)
    total_edits = 0
    total_subs = 0
    total_dels = 0
    total_ins = 0
    total_ref = 0
    total_hyp = 0
    exact = 0
    empty = 0
    short = 0
    longer = 0
    ratios: list[float] = []
    substitutions: Counter[tuple[str, str]] = Counter()
    deletions: Counter[str] = Counter()
    insertions: Counter[str] = Counter()
    sample_summaries: list[dict[str, Any]] = []

    for row in rows:
        ref = row.get("reference_pinyin", "").split()
        hyp = row.get("prediction_pinyin", "").split()
        edits, subs, dels, ins, aligned = edit_alignment(ref, hyp)
        for op, ref_tok, hyp_tok in aligned:
            if op == "S":
                substitutions[(ref_tok, hyp_tok)] += 1
            elif op == "D":
                deletions[ref_tok] += 1
            elif op == "I":
                insertions[hyp_tok] += 1
        total_edits += edits
        total_subs += subs
        total_dels += dels
        total_ins += ins
        total_ref += len(ref)
        total_hyp += len(hyp)
        exact += int(ref == hyp)
        empty += int(not hyp)
        short += int(len(hyp) < max(1, int(0.5 * len(ref))))
        longer += int(len(hyp) > len(ref))
        ratios.append(safe_ratio(len(hyp), len(ref)))
        sample_summaries.append(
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

    sample_summaries.sort(key=lambda item: (-item["per"], -item["ref_tokens"], item["sample_id"]))
    deletion_heavy = sorted(
        sample_summaries,
        key=lambda item: (-item["deletions"], item["hyp_ref_ratio"], item["sample_id"]),
    )
    substitution_heavy = sorted(
        sample_summaries,
        key=lambda item: (-item["substitutions"], -item["ref_tokens"], item["sample_id"]),
    )
    dominant_error = max(
        [
            ("substitution", total_subs),
            ("deletion", total_dels),
            ("insertion", total_ins),
        ],
        key=lambda item: item[1],
    )[0]
    return {
        "name": name,
        "predictions_csv": str(path),
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_substitutions": total_subs,
        "total_deletions": total_dels,
        "total_insertions": total_ins,
        "total_ref_tokens": total_ref,
        "total_hyp_tokens": total_hyp,
        "per": safe_ratio(total_edits, total_ref),
        "substitution_rate": safe_ratio(total_subs, total_ref),
        "deletion_rate": safe_ratio(total_dels, total_ref),
        "insertion_rate": safe_ratio(total_ins, total_ref),
        "sequence_exact_rate": safe_ratio(exact, len(rows)),
        "empty_hypothesis_rate": safe_ratio(empty, len(rows)),
        "short_hypothesis_rate": safe_ratio(short, len(rows)),
        "longer_hypothesis_rate": safe_ratio(longer, len(rows)),
        "mean_hyp_ref_length_ratio": sum(ratios) / len(ratios) if ratios else 0.0,
        "dominant_error_type": dominant_error,
        "top_substitutions": [
            {"reference": ref, "hypothesis": hyp, "count": count}
            for (ref, hyp), count in substitutions.most_common(30)
        ],
        "top_deletions": [
            {"reference": token, "count": count}
            for token, count in deletions.most_common(30)
        ],
        "top_insertions": [
            {"hypothesis": token, "count": count}
            for token, count in insertions.most_common(30)
        ],
        "worst_examples": sample_summaries[:example_limit],
        "deletion_heavy_examples": deletion_heavy[:example_limit],
        "substitution_heavy_examples": substitution_heavy[:example_limit],
    }


def load_gate(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_report(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# C71B C69B S/D/I Diagnostic",
        "",
        f"- gate: `{report['gate']['verdict']}`",
        f"- decision: {report['gate']['decision']}",
        "",
        "## Split Metrics",
        "",
        "| split | PER | S rate | D rate | I rate | hyp/ref | short | dominant |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in report["splits"]:
        lines.append(
            f"| {item['name']} | {item['per']:.6f} | {item['substitution_rate']:.6f} | "
            f"{item['deletion_rate']:.6f} | {item['insertion_rate']:.6f} | "
            f"{item['mean_hyp_ref_length_ratio']:.6f} | {item['short_hypothesis_rate']:.6f} | "
            f"{item['dominant_error_type']} |"
        )
    lines.extend(["", "## Main Finding", ""])
    lines.append(report["main_finding"])
    lines.extend(["", "## Worst Valid Examples", ""])
    valid = next((item for item in report["splits"] if item["name"] == "valid_greedy"), None)
    if valid:
        for item in valid["worst_examples"][:5]:
            lines.append(
                f"- `{item['sample_id']}` PER `{item['per']:.3f}`, "
                f"S/D/I `{item['substitutions']}/{item['deletions']}/{item['insertions']}`, "
                f"len `{item['hyp_tokens']}/{item['ref_tokens']}`"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c71a-gate-json", type=Path)
    parser.add_argument("--prediction", action="append", default=[], help="name=path. Repeatable.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--example-limit", type=int, default=20)
    parser.add_argument("--require-c71a-pass", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    c71a_gate = load_gate(args.c71a_gate_json.expanduser().resolve() if args.c71a_gate_json else None)
    if args.require_c71a_pass and c71a_gate.get("verdict") != "pass":
        raise SystemExit("C71A gate is not pass; refusing C71B diagnostic.")

    splits: list[dict[str, Any]] = []
    missing: list[str] = []
    for spec in args.prediction:
        if "=" not in spec:
            raise SystemExit(f"Bad --prediction spec: {spec!r}")
        name, path_text = spec.split("=", maxsplit=1)
        path = Path(path_text).expanduser().resolve()
        if not path.exists():
            missing.append(f"{name}={path}")
            continue
        splits.append(summarize_predictions(name, path, args.example_limit))

    blocking = []
    if missing:
        blocking.append("missing_prediction_csv")
    if not any(item["name"] == "valid_greedy" for item in splits):
        blocking.append("missing_valid_greedy")
    if not any(item["name"] == "official_test_greedy" for item in splits):
        blocking.append("missing_official_test_greedy")
    shuffled = next((item for item in splits if item["name"] == "valid_shuffled_greedy"), None)
    if shuffled is not None and shuffled["per"] < 0.95:
        blocking.append("shuffled_video_control_too_good")

    valid = next((item for item in splits if item["name"] == "valid_greedy"), None)
    if valid:
        if valid["dominant_error_type"] == "substitution":
            main_finding = (
                "Valid-set errors are substitution-dominant, not pure deletion collapse. "
                "Next work should still include LM decode, but training changes must improve visual discrimination."
            )
        elif valid["dominant_error_type"] == "deletion":
            main_finding = (
                "Valid-set errors are deletion-dominant. Decode length calibration and LM prefix beam are high priority."
            )
        else:
            main_finding = (
                "Insertion dominates. Beam length/LM settings must be constrained before full training."
            )
    else:
        main_finding = "No valid_greedy predictions found; diagnostic incomplete."

    gate = {
        "campaign_id": "C71B",
        "verdict": "pass" if not blocking else "fail",
        "blocking_failures": blocking,
        "missing_predictions": missing,
        "c71a_gate_verdict": c71a_gate.get("verdict"),
        "decision": (
            "C71B complete. Use this as baseline diagnostic for C71C/C71D."
            if not blocking
            else "C71B incomplete. Fix missing/control failures before using it as a baseline."
        ),
    }
    report = {
        "gate": gate,
        "main_finding": main_finding,
        "splits": splits,
    }
    (output_dir / "c71b_c69b_sdi_diagnostic.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "c71b_gate_summary.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(output_dir / "c71b_c69b_sdi_diagnostic.md", report)
    print(json.dumps(gate, indent=2, ensure_ascii=False))
    return 0 if gate["verdict"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
