#!/usr/bin/env python3
"""C71A gate: audit pinyin labels, split leakage, and PER metric math."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"^[a-z]+$")


def read_units(path: Path) -> dict[int, str]:
    id_to_token: dict[int, str] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.strip().rsplit(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed units line {line_no}: {line!r}")
        token, idx_text = parts
        id_to_token[int(idx_text)] = token
    return id_to_token


def read_refs(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            row["sample_id"]: row["reference_pinyin"].strip()
            for row in csv.DictReader(handle)
            if row.get("sample_id")
        }


def sample_id_from_rel_path(rel_path: str) -> str:
    return Path(rel_path).stem


def read_cnvsrc_csv(path: Path, split_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            parts = text.split(",", maxsplit=3)
            if len(parts) != 4:
                rows.append(
                    {
                        "split": split_name,
                        "line_no": line_no,
                        "status": "malformed",
                        "dataset": "",
                        "rel_path": "",
                        "sample_id": "",
                        "frame_count": None,
                        "token_ids": [],
                    }
                )
                continue
            dataset, rel_path, frame_count_text, token_text = parts
            token_ids: list[int] = []
            status = "ok"
            for item in token_text.split():
                try:
                    token_ids.append(int(item))
                except ValueError:
                    status = "bad_token_id"
            rows.append(
                {
                    "split": split_name,
                    "line_no": line_no,
                    "status": status,
                    "dataset": dataset,
                    "rel_path": rel_path,
                    "sample_id": sample_id_from_rel_path(rel_path),
                    "frame_count": int(frame_count_text) if frame_count_text.isdigit() else None,
                    "token_ids": token_ids,
                }
            )
    return rows


def decode_ids(token_ids: list[int], id_to_token: dict[int, str]) -> list[str]:
    return [id_to_token[idx] for idx in token_ids if idx in id_to_token]


def edit_operation_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return total edits, substitutions, deletions, insertions.

    Tie break matches train_cnvsrc_pinyin.py, so C71A checks the same metric path.
    """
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
    while i > 0 or j > 0:
        current = op[i][j]
        if current == "M":
            i -= 1
            j -= 1
        elif current == "S":
            substitutions += 1
            i -= 1
            j -= 1
        elif current == "D":
            deletions += 1
            i -= 1
        elif current == "I":
            insertions += 1
            j -= 1
        else:
            break
    return dist[len(ref)][len(hyp)], substitutions, deletions, insertions


def token_red_flags(tokens: list[str]) -> dict[str, int]:
    counts = Counter()
    for token in tokens:
        if "ü" in token:
            counts["contains_umlaut_u"] += 1
        if "u:" in token:
            counts["contains_u_colon"] += 1
        if any(ch.isupper() for ch in token):
            counts["contains_uppercase"] += 1
        if any(ch.isdigit() for ch in token):
            counts["contains_digit"] += 1
        if not TOKEN_RE.match(token):
            counts["outside_plain_lowercase_ascii"] += 1
    return dict(counts)


def summarize_splits(
    split_rows: dict[str, list[dict[str, Any]]],
    id_to_token: dict[int, str],
    refs: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expected_ids = set(id_to_token)
    reserved_ids = {0, max(expected_ids) + 1 if expected_ids else 1}
    all_rows = [row for rows in split_rows.values() for row in rows]
    invalid_ids = sorted(
        {
            idx
            for row in all_rows
            for idx in row["token_ids"]
            if idx not in expected_ids
        }
    )
    reserved_seen = sorted(
        {
            idx
            for row in all_rows
            for idx in row["token_ids"]
            if idx in reserved_ids
        }
    )
    malformed_count = sum(1 for row in all_rows if row["status"] != "ok")
    identity_edits = 0
    identity_ref_tokens = 0
    ref_mismatch_examples: list[dict[str, Any]] = []
    missing_ref_count = 0
    all_ref_tokens: list[str] = []
    decoded_token_counts: Counter[str] = Counter()
    per_split: dict[str, Any] = {}

    for split_name, rows in split_rows.items():
        split_ref_tokens = 0
        split_identity_edits = 0
        split_frame_counts: list[int] = []
        split_token_lens: list[int] = []
        for row in rows:
            decoded = decode_ids(row["token_ids"], id_to_token)
            decoded_text = " ".join(decoded)
            ref_text = refs.get(row["sample_id"], decoded_text)
            if refs and row["sample_id"] not in refs:
                missing_ref_count += 1
            if refs and row["sample_id"] in refs and ref_text != decoded_text and len(ref_mismatch_examples) < 20:
                ref_mismatch_examples.append(
                    {
                        "split": split_name,
                        "sample_id": row["sample_id"],
                        "decoded_from_ids": decoded_text,
                        "reference_pinyin": ref_text,
                    }
                )
            ref_tokens = ref_text.split()
            edits, _, _, _ = edit_operation_counts(ref_tokens, decoded)
            identity_edits += edits
            identity_ref_tokens += len(ref_tokens)
            split_identity_edits += edits
            split_ref_tokens += len(ref_tokens)
            all_ref_tokens.extend(ref_tokens)
            decoded_token_counts.update(decoded)
            split_token_lens.append(len(decoded))
            if row["frame_count"] is not None:
                split_frame_counts.append(row["frame_count"])
        per_split[split_name] = {
            "row_count": len(rows),
            "identity_edits": split_identity_edits,
            "identity_ref_tokens": split_ref_tokens,
            "identity_per": split_identity_edits / split_ref_tokens if split_ref_tokens else None,
            "mean_label_tokens": sum(split_token_lens) / len(split_token_lens) if split_token_lens else None,
            "max_label_tokens": max(split_token_lens) if split_token_lens else None,
            "mean_frame_count": sum(split_frame_counts) / len(split_frame_counts) if split_frame_counts else None,
            "max_frame_count": max(split_frame_counts) if split_frame_counts else None,
        }

    summary = {
        "unit_count_without_blank_eos": len(id_to_token),
        "blank_id": 0,
        "eos_id": max(expected_ids) + 1 if expected_ids else None,
        "expected_odim": len(id_to_token) + 2,
        "row_count_total": len(all_rows),
        "malformed_row_count": malformed_count,
        "invalid_label_ids": invalid_ids,
        "reserved_ids_seen_in_labels": reserved_seen,
        "missing_ref_count": missing_ref_count,
        "ref_mismatch_count_capped": len(ref_mismatch_examples),
        "ref_mismatch_examples": ref_mismatch_examples,
        "identity_total_edits": identity_edits,
        "identity_total_ref_tokens": identity_ref_tokens,
        "identity_per": identity_edits / identity_ref_tokens if identity_ref_tokens else None,
        "normalization_red_flags": token_red_flags(all_ref_tokens),
        "distinct_decoded_label_tokens": len(decoded_token_counts),
        "unused_units": sorted(set(id_to_token.values()) - set(decoded_token_counts)),
        "top_label_tokens": [
            {"token": token, "count": count}
            for token, count in decoded_token_counts.most_common(25)
        ],
        "per_split": per_split,
    }
    return summary, ref_mismatch_examples


def summarize_overlap(
    split_rows: dict[str, list[dict[str, Any]]],
    id_to_token: dict[int, str],
    refs: dict[str, str],
    output_dir: Path,
) -> dict[str, Any]:
    id_to_splits: dict[str, set[str]] = defaultdict(set)
    transcript_to_samples: dict[str, list[dict[str, str]]] = defaultdict(list)
    for split_name, rows in split_rows.items():
        for row in rows:
            sample_id = row["sample_id"]
            id_to_splits[sample_id].add(split_name)
            decoded_text = " ".join(decode_ids(row["token_ids"], id_to_token))
            transcript = refs.get(sample_id, decoded_text)
            transcript_to_samples[transcript].append({"split": split_name, "sample_id": sample_id})

    id_overlaps = [
        {"sample_id": sample_id, "splits": sorted(splits)}
        for sample_id, splits in sorted(id_to_splits.items())
        if len(splits) > 1
    ]
    transcript_overlaps: list[dict[str, Any]] = []
    for transcript, items in transcript_to_samples.items():
        splits = {item["split"] for item in items}
        if len(splits) > 1:
            transcript_overlaps.append(
                {
                    "reference_pinyin": transcript,
                    "splits": sorted(splits),
                    "sample_count": len(items),
                    "examples": items[:10],
                }
            )
    transcript_overlaps.sort(key=lambda item: (-item["sample_count"], item["reference_pinyin"]))

    if id_overlaps or transcript_overlaps:
        with (output_dir / "c71a_split_overlap_examples.csv").open("w", encoding="utf-8", newline="") as handle:
            fieldnames = ["kind", "key", "splits", "sample_count", "examples"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for item in id_overlaps[:100]:
                writer.writerow(
                    {
                        "kind": "sample_id",
                        "key": item["sample_id"],
                        "splits": " ".join(item["splits"]),
                        "sample_count": "",
                        "examples": "",
                    }
                )
            for item in transcript_overlaps[:100]:
                writer.writerow(
                    {
                        "kind": "reference_pinyin",
                        "key": item["reference_pinyin"],
                        "splits": " ".join(item["splits"]),
                        "sample_count": item["sample_count"],
                        "examples": json.dumps(item["examples"], ensure_ascii=False),
                    }
                )

    return {
        "sample_id_overlap_count": len(id_overlaps),
        "sample_id_overlap_examples": id_overlaps[:20],
        "cross_split_transcript_overlap_count": len(transcript_overlaps),
        "cross_split_transcript_overlap_examples": transcript_overlaps[:20],
    }


def recompute_prediction_metrics(predictions_csv: Path) -> dict[str, Any]:
    rows = list(csv.DictReader(predictions_csv.open("r", encoding="utf-8-sig", newline="")))
    total_edits = 0
    total_subs = 0
    total_dels = 0
    total_ins = 0
    total_ref = 0
    total_hyp = 0
    exact = 0
    short = 0
    mismatch_examples: list[dict[str, Any]] = []
    ratios: list[float] = []
    for row in rows:
        ref = row.get("reference_pinyin", "").split()
        hyp = row.get("prediction_pinyin", "").split()
        edits, subs, dels, ins = edit_operation_counts(ref, hyp)
        total_edits += edits
        total_subs += subs
        total_dels += dels
        total_ins += ins
        total_ref += len(ref)
        total_hyp += len(hyp)
        exact += int(ref == hyp)
        short += int(len(hyp) < max(1, int(0.5 * len(ref))))
        if ref:
            ratios.append(len(hyp) / len(ref))
        for key, expected in [
            ("edits", edits),
            ("substitutions", subs),
            ("deletions", dels),
            ("insertions", ins),
            ("ref_tokens", len(ref)),
            ("hyp_tokens", len(hyp)),
        ]:
            value = row.get(key)
            if value not in (None, "") and int(float(value)) != expected and len(mismatch_examples) < 20:
                mismatch_examples.append(
                    {
                        "sample_id": row.get("sample_id", ""),
                        "field": key,
                        "stored": value,
                        "recomputed": expected,
                    }
                )
    return {
        "predictions_csv": str(predictions_csv),
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_substitutions": total_subs,
        "total_deletions": total_dels,
        "total_insertions": total_ins,
        "total_ref_tokens": total_ref,
        "total_hyp_tokens": total_hyp,
        "per": total_edits / total_ref if total_ref else None,
        "substitution_rate": total_subs / total_ref if total_ref else None,
        "deletion_rate": total_dels / total_ref if total_ref else None,
        "insertion_rate": total_ins / total_ref if total_ref else None,
        "sequence_exact_rate": exact / len(rows) if rows else None,
        "short_hypothesis_rate": short / len(rows) if rows else None,
        "mean_hyp_ref_length_ratio": sum(ratios) / len(ratios) if ratios else None,
        "prediction_row_mismatch_examples": mismatch_examples,
    }


def load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_report(path: Path, report: dict[str, Any]) -> None:
    gate = report["gate"]
    label = report["label_metric_split_audit"]
    pred = report["prediction_metric_recompute"]
    overlap = report["split_overlap_audit"]
    lines = [
        "# C71A Label/Metric/Split Audit",
        "",
        f"- gate: `{gate['verdict']}`",
        f"- allow C71B/C71C/C71D: `{gate['allow_next_tasks']}`",
        f"- blocking failures: `{', '.join(gate['blocking_failures']) if gate['blocking_failures'] else 'none'}`",
        f"- warnings: `{', '.join(gate['warnings']) if gate['warnings'] else 'none'}`",
        "",
        "## Label Contract",
        "",
        f"- rows: `{label['row_count_total']}`",
        f"- units without blank/eos: `{label['unit_count_without_blank_eos']}`",
        f"- odim: `{label['expected_odim']}`",
        f"- identity PER: `{label['identity_per']}`",
        f"- invalid label ids: `{label['invalid_label_ids']}`",
        f"- reserved ids in labels: `{label['reserved_ids_seen_in_labels']}`",
        f"- ref mismatch examples: `{label['ref_mismatch_count_capped']}`",
        f"- normalization red flags: `{label['normalization_red_flags']}`",
        "",
        "## Split Check",
        "",
        f"- sample-id overlap count: `{overlap['sample_id_overlap_count']}`",
        f"- transcript overlap count: `{overlap['cross_split_transcript_overlap_count']}`",
        "",
        "## C69B Metric Recompute",
        "",
        f"- predictions: `{pred.get('predictions_csv', '')}`",
        f"- sample count: `{pred.get('sample_count')}`",
        f"- recomputed PER: `{pred.get('per')}`",
        f"- expected PER: `{gate.get('expected_c69b_valid_per')}`",
        f"- metric JSON PER: `{gate.get('metric_json_per')}`",
        f"- S/D/I: `{pred.get('total_substitutions')}` / `{pred.get('total_deletions')}` / `{pred.get('total_insertions')}`",
        f"- S/D/I rates: `{pred.get('substitution_rate')}` / `{pred.get('deletion_rate')}` / `{pred.get('insertion_rate')}`",
        f"- hyp/ref length ratio: `{pred.get('mean_hyp_ref_length_ratio')}`",
        "",
        "## Decision",
        "",
        gate["decision"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units-path", required=True, type=Path)
    parser.add_argument("--refs-csv", type=Path)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--valid-csv", required=True, type=Path)
    parser.add_argument("--test-csv", required=True, type=Path)
    parser.add_argument("--c69b-predictions-csv", required=True, type=Path)
    parser.add_argument("--c69b-metrics-json", required=True, type=Path)
    parser.add_argument("--expected-c69b-valid-per", type=float, default=0.6418770825151081)
    parser.add_argument("--per-tolerance", type=float, default=1e-12)
    parser.add_argument("--fail-on-transcript-overlap", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    id_to_token = read_units(args.units_path.expanduser().resolve())
    refs = read_refs(args.refs_csv.expanduser().resolve() if args.refs_csv else None)
    split_rows = {
        "train": read_cnvsrc_csv(args.train_csv.expanduser().resolve(), "train"),
        "valid": read_cnvsrc_csv(args.valid_csv.expanduser().resolve(), "valid"),
        "test": read_cnvsrc_csv(args.test_csv.expanduser().resolve(), "test"),
    }
    label_summary, _ = summarize_splits(split_rows, id_to_token, refs)
    overlap_summary = summarize_overlap(split_rows, id_to_token, refs, output_dir)
    pred_metrics = recompute_prediction_metrics(args.c69b_predictions_csv.expanduser().resolve())
    metric_json = load_json(args.c69b_metrics_json.expanduser().resolve())
    metric_json_per = metric_json.get("per", metric_json.get("best_valid_per"))

    blocking: list[str] = []
    warnings: list[str] = []
    if label_summary["malformed_row_count"]:
        blocking.append("malformed_label_rows")
    if label_summary["invalid_label_ids"]:
        blocking.append("invalid_label_ids")
    if label_summary["reserved_ids_seen_in_labels"]:
        blocking.append("reserved_blank_or_eos_ids_seen")
    if label_summary["ref_mismatch_examples"]:
        blocking.append("label_ids_do_not_match_reference_pinyin")
    if label_summary["identity_total_edits"] != 0:
        blocking.append("identity_per_nonzero")
    if label_summary["normalization_red_flags"]:
        blocking.append("pinyin_normalization_red_flags")
    if overlap_summary["sample_id_overlap_count"]:
        blocking.append("sample_id_split_overlap")
    if overlap_summary["cross_split_transcript_overlap_count"]:
        if args.fail_on_transcript_overlap:
            blocking.append("cross_split_transcript_overlap")
        else:
            warnings.append("cross_split_transcript_overlap")
    if pred_metrics["prediction_row_mismatch_examples"]:
        blocking.append("stored_prediction_rows_disagree_with_recompute")
    if pred_metrics["per"] is None or not math.isclose(
        pred_metrics["per"],
        args.expected_c69b_valid_per,
        rel_tol=0.0,
        abs_tol=args.per_tolerance,
    ):
        blocking.append("c69b_valid_per_does_not_match_expected")
    if metric_json_per is None or not math.isclose(
        float(metric_json_per),
        args.expected_c69b_valid_per,
        rel_tol=0.0,
        abs_tol=args.per_tolerance,
    ):
        blocking.append("c69b_metrics_json_per_does_not_match_expected")

    verdict = "pass" if not blocking else "fail"
    gate = {
        "campaign_id": "C71A",
        "verdict": verdict,
        "allow_next_tasks": verdict == "pass",
        "blocking_failures": blocking,
        "warnings": warnings,
        "expected_c69b_valid_per": args.expected_c69b_valid_per,
        "metric_json_per": metric_json_per,
        "per_tolerance": args.per_tolerance,
        "decision": (
            "C71A passes. Continue to C71B diagnostics, then C71C LM decode and C71D training."
            if verdict == "pass"
            else "C71A fails. Do not start new full training until blocking failures are fixed."
        ),
    }
    report = {
        "inputs": {
            "units_path": str(args.units_path),
            "refs_csv": str(args.refs_csv) if args.refs_csv else "",
            "train_csv": str(args.train_csv),
            "valid_csv": str(args.valid_csv),
            "test_csv": str(args.test_csv),
            "c69b_predictions_csv": str(args.c69b_predictions_csv),
            "c69b_metrics_json": str(args.c69b_metrics_json),
        },
        "label_metric_split_audit": label_summary,
        "split_overlap_audit": overlap_summary,
        "prediction_metric_recompute": pred_metrics,
        "gate": gate,
    }

    (output_dir / "c71a_audit_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "c71a_prediction_recomputed_metrics.json").write_text(
        json.dumps(pred_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "c71a_gate_summary.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(output_dir / "c71a_label_metric_split_audit.md", report)
    print(json.dumps(gate, indent=2, ensure_ascii=False))
    return 0 if verdict == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
