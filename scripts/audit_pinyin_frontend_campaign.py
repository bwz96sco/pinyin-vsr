#!/usr/bin/env python3
"""C00 evidence-hygiene audit for strong-frontend pinyin VSR campaign."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


PINYIN_TOKEN_RE = re.compile(r"^[a-zv]+$")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    values = sorted(values)
    return {
        "count": len(values),
        "min": values[0],
        "mean": statistics.mean(values),
        "p50": statistics.median(values),
        "p95": values[min(len(values) - 1, int(round((len(values) - 1) * 0.95)))],
        "max": values[-1],
    }


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_tok in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_tok in enumerate(hyp, start=1):
            cost = 0 if ref_tok == hyp_tok else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def score_identity(rows: list[dict[str, str]], output_dir: Path) -> dict[str, object]:
    total_edits = 0
    total_ref_tokens = 0
    scored_rows: list[dict[str, object]] = []
    for row in rows:
        ref = row["reference_pinyin"].split()
        hyp = list(ref)
        edits = edit_distance(ref, hyp)
        total_edits += edits
        total_ref_tokens += len(ref)
        scored_rows.append(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "reference_pinyin": row["reference_pinyin"],
                "prediction_pinyin": row["reference_pinyin"],
                "edits": edits,
                "ref_tokens": len(ref),
                "hyp_tokens": len(hyp),
                "per": edits / len(ref) if ref else 0.0,
                "sequence_exact": ref == hyp,
            }
        )
    identity_csv = output_dir / "identity_predictions.csv"
    with identity_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scored_rows)
    metrics = {
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref_tokens,
        "per": total_edits / total_ref_tokens if total_ref_tokens else None,
        "sequence_exact_rate": 1.0 if rows else None,
        "status": "pass" if total_edits == 0 else "fail",
        "identity_predictions_csv": str(identity_csv),
    }
    write_json(output_dir / "identity_metrics.json", metrics)
    return metrics


def read_units(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    units: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            units.add(parts[0])
    return units


def target_audit(rows: list[dict[str, str]], units: set[str]) -> dict[str, object]:
    by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
    token_counter: Counter[str] = Counter()
    invalid_tokens: Counter[str] = Counter()
    for row in rows:
        by_split[row["split"]].append(row)
        for token in row["reference_pinyin"].split():
            token_counter[token] += 1
            if not PINYIN_TOKEN_RE.match(token):
                invalid_tokens[token] += 1
    split_summary = {}
    for split, split_rows in sorted(by_split.items()):
        lengths = [len(row["reference_pinyin"].split()) for row in split_rows]
        split_summary[split] = {
            "rows": len(split_rows),
            "token_length": describe([float(value) for value in lengths]),
        }
    rare = {
        "count_eq_1": sum(1 for count in token_counter.values() if count == 1),
        "count_le_5": sum(1 for count in token_counter.values() if count <= 5),
        "count_le_10": sum(1 for count in token_counter.values() if count <= 10),
    }
    tokens_missing_from_units = sorted(token for token in token_counter if units and token not in units)
    unused_units = sorted(token for token in units if token not in token_counter)
    return {
        "sample_count": len(rows),
        "split_summary": split_summary,
        "unique_pinyin_tokens": len(token_counter),
        "total_pinyin_tokens": sum(token_counter.values()),
        "rare_token_summary": rare,
        "invalid_token_count": sum(invalid_tokens.values()),
        "invalid_tokens": invalid_tokens.most_common(50),
        "top_tokens": token_counter.most_common(30),
        "bottom_tokens": sorted(token_counter.items(), key=lambda item: (item[1], item[0]))[:30],
        "unit_vocab_size": len(units),
        "tokens_missing_from_units_count": len(tokens_missing_from_units),
        "tokens_missing_from_units": tokens_missing_from_units[:50],
        "unused_units_count": len(unused_units),
        "unused_units": unused_units[:50],
        "status": "pass" if not invalid_tokens and not tokens_missing_from_units else "fail",
    }


def read_f10_valid_per(path: Path) -> float | None:
    if not path.is_file():
        return None
    last_valid_per: float | None = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = row.get("valid_per") or ""
            if value:
                last_valid_per = float(value)
    return last_valid_per


def length_reconciliation(a22_metrics_path: Path, f10_training_log: Path) -> dict[str, object]:
    a22 = json.loads(a22_metrics_path.read_text(encoding="utf-8")) if a22_metrics_path.is_file() else {}
    f10_valid_per = read_f10_valid_per(f10_training_log)
    return {
        "f10_valid_per_from_training_log": f10_valid_per,
        "f10_length_ratio_note": "F10 summary length ratio was reported from prior frozen summary, not recomputed from local prediction CSV in this audit.",
        "a22_per": a22.get("per"),
        "a22_mean_hyp_ref_length_ratio": a22.get("mean_hyp_ref_length_ratio"),
        "a22_median_hyp_ref_length_ratio": a22.get("median_hyp_ref_length_ratio"),
        "a22_short_hypothesis_rate": a22.get("short_hypothesis_rate"),
        "status": "needs_prediction_csv_for_f10_length_recompute",
    }


def write_markdown(output_dir: Path, identity: dict[str, object], targets: dict[str, object], lengths: dict[str, object]) -> None:
    lines = [
        "# C00 Evidence Hygiene Audit",
        "",
        f"- identity_status: `{identity['status']}`",
        f"- identity_per: `{identity['per']}`",
        f"- target_status: `{targets['status']}`",
        f"- unique_pinyin_tokens: `{targets['unique_pinyin_tokens']}`",
        f"- invalid_token_count: `{targets['invalid_token_count']}`",
        f"- tokens_missing_from_units_count: `{targets['tokens_missing_from_units_count']}`",
        f"- f10_valid_per_from_training_log: `{lengths['f10_valid_per_from_training_log']}`",
        f"- a22_per: `{lengths['a22_per']}`",
        f"- a22_mean_hyp_ref_length_ratio: `{lengths['a22_mean_hyp_ref_length_ratio']}`",
        f"- length_reconciliation_status: `{lengths['status']}`",
        "",
        "## Split Summary",
        "",
        "| split | rows | token mean | token p95 | max |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, summary in targets["split_summary"].items():  # type: ignore[union-attr]
        token_length = summary["token_length"]
        lines.append(
            f"| {split} | {summary['rows']} | {token_length['mean']:.2f} | {token_length['p95']:.2f} | {token_length['max']:.0f} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "Scorer identity passes only if identity PER is exactly `0`. F10 length ratio still needs prediction CSV recompute before it is used as a gate.",
        ]
    )
    (output_dir / "c00_evidence_hygiene.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--a22-metrics", required=True)
    parser.add_argument("--f10-training-log", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_root = Path(args.manifest_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    ensure_dir(output_dir)
    refs = read_csv(manifest_root / "pinyin_refs.csv")
    units = read_units(manifest_root / "tokenizer" / "pinyin_units.txt")
    identity = score_identity(refs, output_dir)
    targets = target_audit(refs, units)
    lengths = length_reconciliation(Path(args.a22_metrics), Path(args.f10_training_log))
    write_json(output_dir / "target_audit.json", targets)
    write_json(output_dir / "length_reconciliation.json", lengths)
    write_markdown(output_dir, identity, targets, lengths)
    summary = {"identity": identity, "targets": targets, "lengths": lengths}
    write_json(output_dir / "c00_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if identity["status"] == "pass" and targets["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
