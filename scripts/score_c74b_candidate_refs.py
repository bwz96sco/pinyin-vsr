#!/usr/bin/env python3
"""Re-score prediction CSVs against current and C74B candidate pinyin refs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_LEGACY_REFS = Path("runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv")
DEFAULT_CANDIDATE_REFS = Path("runs/experiments/pinyin-vsr-full-training-readiness-2026/C74B_candidate_label_validation/pinyin_refs_candidate.csv")
DEFAULT_OUT = Path("runs/experiments/pinyin-vsr-full-training-readiness-2026/C74B_candidate_label_validation")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def edit_operation_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return edits, substitutions, deletions, insertions."""
    n = len(ref)
    m = len(hyp)
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    ops = [[(0, 0, 0)] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        costs[i][0] = i
        ops[i][0] = (0, i, 0)
    for j in range(1, m + 1):
        costs[0][j] = j
        ops[0][j] = (0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                best_cost = costs[i - 1][j - 1]
                best_ops = ops[i - 1][j - 1]
            else:
                s_ops = ops[i - 1][j - 1]
                best_cost = costs[i - 1][j - 1] + 1
                best_ops = (s_ops[0] + 1, s_ops[1], s_ops[2])

            d_ops = ops[i - 1][j]
            d_cost = costs[i - 1][j] + 1
            d_tuple = (d_ops[0], d_ops[1] + 1, d_ops[2])
            if d_cost < best_cost:
                best_cost = d_cost
                best_ops = d_tuple

            ins_ops = ops[i][j - 1]
            ins_cost = costs[i][j - 1] + 1
            ins_tuple = (ins_ops[0], ins_ops[1], ins_ops[2] + 1)
            if ins_cost < best_cost:
                best_cost = ins_cost
                best_ops = ins_tuple

            costs[i][j] = best_cost
            ops[i][j] = best_ops

    substitutions, deletions, insertions = ops[n][m]
    return costs[n][m], substitutions, deletions, insertions


def load_refs(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_csv(path)
    refs: dict[str, dict[str, Any]] = {}
    for row in rows:
        refs[row["sample_id"]] = {
            "split": row.get("split", ""),
            "hanzi_text": row.get("hanzi_text", ""),
            "tokens": row["reference_pinyin"].split(),
        }
    return refs


def parse_prediction_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        path = Path(spec)
        return path.parent.name or path.stem, path
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise SystemExit(f"empty prediction label in {spec}")
    return name, Path(raw_path)


def score_predictions(
    label: str,
    predictions_path: Path,
    legacy_refs: dict[str, dict[str, Any]],
    candidate_refs: dict[str, dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    rows = read_csv(predictions_path)
    changed_detail_rows: list[dict[str, Any]] = []

    totals = {
        "sample_count": 0,
        "missing_ref_count": 0,
        "total_ref_tokens": 0,
        "total_hyp_tokens": 0,
        "legacy_edits": 0,
        "legacy_substitutions": 0,
        "legacy_deletions": 0,
        "legacy_insertions": 0,
        "candidate_edits": 0,
        "candidate_substitutions": 0,
        "candidate_deletions": 0,
        "candidate_insertions": 0,
        "changed_rows": 0,
        "changed_ref_tokens": 0,
        "changed_legacy_edits": 0,
        "changed_candidate_edits": 0,
        "changed_same_index_legacy_hits": 0,
        "changed_same_index_candidate_hits": 0,
        "changed_same_index_available": 0,
        "improved_rows": 0,
        "worsened_rows": 0,
        "unchanged_rows": 0,
    }

    for row in rows:
        sample_id = row["sample_id"]
        if sample_id not in legacy_refs or sample_id not in candidate_refs:
            totals["missing_ref_count"] += 1
            continue
        legacy = legacy_refs[sample_id]["tokens"]
        candidate = candidate_refs[sample_id]["tokens"]
        hyp = row["prediction_pinyin"].split()
        if len(legacy) != len(candidate):
            raise SystemExit(f"ref length mismatch for {sample_id}: legacy={len(legacy)} candidate={len(candidate)}")

        legacy_counts = edit_operation_counts(legacy, hyp)
        candidate_counts = edit_operation_counts(candidate, hyp)
        totals["sample_count"] += 1
        totals["total_ref_tokens"] += len(legacy)
        totals["total_hyp_tokens"] += len(hyp)
        for prefix, counts in (("legacy", legacy_counts), ("candidate", candidate_counts)):
            totals[f"{prefix}_edits"] += counts[0]
            totals[f"{prefix}_substitutions"] += counts[1]
            totals[f"{prefix}_deletions"] += counts[2]
            totals[f"{prefix}_insertions"] += counts[3]

        changed_positions = [idx for idx, (a, b) in enumerate(zip(legacy, candidate, strict=True)) if a != b]
        delta = candidate_counts[0] - legacy_counts[0]
        if delta < 0:
            totals["improved_rows"] += 1
        elif delta > 0:
            totals["worsened_rows"] += 1
        else:
            totals["unchanged_rows"] += 1

        if changed_positions:
            totals["changed_rows"] += 1
            totals["changed_ref_tokens"] += len(legacy)
            totals["changed_legacy_edits"] += legacy_counts[0]
            totals["changed_candidate_edits"] += candidate_counts[0]
            legacy_hits = 0
            candidate_hits = 0
            available = 0
            changed_tokens = []
            for idx in changed_positions:
                hyp_token = hyp[idx] if idx < len(hyp) else ""
                if hyp_token:
                    available += 1
                    legacy_hits += int(hyp_token == legacy[idx])
                    candidate_hits += int(hyp_token == candidate[idx])
                changed_tokens.append(
                    {
                        "idx": idx,
                        "legacy": legacy[idx],
                        "candidate": candidate[idx],
                        "hyp_same_index": hyp_token,
                    }
                )
            totals["changed_same_index_legacy_hits"] += legacy_hits
            totals["changed_same_index_candidate_hits"] += candidate_hits
            totals["changed_same_index_available"] += available
            changed_detail_rows.append(
                {
                    "prediction_label": label,
                    "sample_id": sample_id,
                    "split": legacy_refs[sample_id]["split"],
                    "legacy_edits": legacy_counts[0],
                    "candidate_edits": candidate_counts[0],
                    "edit_delta_candidate_minus_legacy": delta,
                    "changed_token_count": len(changed_positions),
                    "same_index_legacy_hits": legacy_hits,
                    "same_index_candidate_hits": candidate_hits,
                    "same_index_available": available,
                    "changed_tokens_json": json.dumps(changed_tokens, ensure_ascii=False),
                    "prediction_pinyin": row["prediction_pinyin"],
                    "legacy_reference_pinyin": " ".join(legacy),
                    "candidate_reference_pinyin": " ".join(candidate),
                    "hanzi_text": legacy_refs[sample_id]["hanzi_text"],
                }
            )

    sample_count = totals["sample_count"]
    ref_tokens = totals["total_ref_tokens"]
    changed_ref_tokens = totals["changed_ref_tokens"]
    available = totals["changed_same_index_available"]
    summary = {
        "prediction_label": label,
        "predictions_csv": str(predictions_path),
        **totals,
        "legacy_per": totals["legacy_edits"] / ref_tokens if ref_tokens else None,
        "candidate_per": totals["candidate_edits"] / ref_tokens if ref_tokens else None,
        "candidate_minus_legacy_per": (totals["candidate_edits"] - totals["legacy_edits"]) / ref_tokens if ref_tokens else None,
        "changed_rows_legacy_per": totals["changed_legacy_edits"] / changed_ref_tokens if changed_ref_tokens else None,
        "changed_rows_candidate_per": totals["changed_candidate_edits"] / changed_ref_tokens if changed_ref_tokens else None,
        "changed_same_index_legacy_hit_rate": totals["changed_same_index_legacy_hits"] / available if available else None,
        "changed_same_index_candidate_hit_rate": totals["changed_same_index_candidate_hits"] / available if available else None,
        "coverage_ok": totals["missing_ref_count"] == 0 and sample_count > 0,
    }

    detail_path = output_dir / f"{label}_changed_row_rescore.csv"
    write_csv(
        detail_path,
        [
            "prediction_label",
            "sample_id",
            "split",
            "legacy_edits",
            "candidate_edits",
            "edit_delta_candidate_minus_legacy",
            "changed_token_count",
            "same_index_legacy_hits",
            "same_index_candidate_hits",
            "same_index_available",
            "changed_tokens_json",
            "prediction_pinyin",
            "legacy_reference_pinyin",
            "candidate_reference_pinyin",
            "hanzi_text",
        ],
        changed_detail_rows,
    )
    summary["changed_row_rescore_csv"] = str(detail_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-refs-csv", type=Path, default=DEFAULT_LEGACY_REFS)
    parser.add_argument("--candidate-refs-csv", type=Path, default=DEFAULT_CANDIDATE_REFS)
    parser.add_argument("--prediction", action="append", default=[], help="name=path to pinyin_predictions.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.prediction:
        raise SystemExit("at least one --prediction name=path is required")

    legacy_refs = load_refs(args.legacy_refs_csv)
    candidate_refs = load_refs(args.candidate_refs_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for spec in args.prediction:
        label, path = parse_prediction_arg(spec)
        summaries.append(score_predictions(label, path, legacy_refs, candidate_refs, args.output_dir))

    verdict = "candidate_rescore_complete"
    summary = {
        "run_id": "C74B_candidate_label_validation",
        "legacy_refs_csv": str(args.legacy_refs_csv),
        "candidate_refs_csv": str(args.candidate_refs_csv),
        "prediction_summaries": summaries,
        "verdict": verdict,
        "claim_boundary": "Offline re-score only. It does not prove candidate labels improve training.",
        "next_action": "If candidate refs do not create unacceptable validation harm, use them only in a controlled small training rerun.",
    }
    (args.output_dir / "rescore_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# C74B Candidate Label Re-score",
        "",
        "Claim boundary: offline re-score only. No training claim.",
        "",
        "| prediction | legacy PER | candidate PER | delta | changed-row legacy PER | changed-row candidate PER | same-index legacy hit | same-index candidate hit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        def fmt(value: Any) -> str:
            return "" if value is None else f"{float(value):.6f}"

        lines.append(
            "| {prediction_label} | {legacy_per} | {candidate_per} | {delta} | {changed_legacy} | {changed_candidate} | {legacy_hit} | {candidate_hit} |".format(
                prediction_label=item["prediction_label"],
                legacy_per=fmt(item["legacy_per"]),
                candidate_per=fmt(item["candidate_per"]),
                delta=fmt(item["candidate_minus_legacy_per"]),
                changed_legacy=fmt(item["changed_rows_legacy_per"]),
                changed_candidate=fmt(item["changed_rows_candidate_per"]),
                legacy_hit=fmt(item["changed_same_index_legacy_hit_rate"]),
                candidate_hit=fmt(item["changed_same_index_candidate_hit_rate"]),
            )
        )
    lines.extend(
        [
            "",
            "## Decision Rule",
            "",
            "Do not overwrite labels from this result alone. Use candidate refs in a controlled training rerun only if result is acceptable and spot checks pass.",
        ]
    )
    (args.output_dir / "rescore_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
