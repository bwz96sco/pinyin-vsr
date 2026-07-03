#!/usr/bin/env python3
"""Summarize trainfit prediction failures across pinyin VSR runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def edit_ops(ref: list[str], hyp: list[str]) -> list[tuple[str, str, str]]:
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    back: list[list[str]] = [[""] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, len(hyp) + 1):
        dp[0][j] = j
        back[0][j] = "ins"
    for i, ref_tok in enumerate(ref, start=1):
        for j, hyp_tok in enumerate(hyp, start=1):
            sub_cost = 0 if ref_tok == hyp_tok else 1
            candidates = [
                (dp[i - 1][j] + 1, "del"),
                (dp[i][j - 1] + 1, "ins"),
                (dp[i - 1][j - 1] + sub_cost, "ok" if sub_cost == 0 else "sub"),
            ]
            cost, op = min(candidates, key=lambda item: item[0])
            dp[i][j] = cost
            back[i][j] = op
    i = len(ref)
    j = len(hyp)
    ops: list[tuple[str, str, str]] = []
    while i > 0 or j > 0:
        op = back[i][j]
        if op in {"ok", "sub"}:
            ops.append((op, ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif op == "del":
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        elif op == "ins":
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
        else:
            break
    ops.reverse()
    return ops


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_training_tail(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    rows = read_csv(path)
    return rows[-1] if rows else {}


def classify_run(per: float | None, ratio: float | None, short_rate: float | None, blank_rate: float, pass_per: float) -> str:
    if per is not None and per <= pass_per and ratio is not None and 0.85 <= ratio <= 1.15 and short_rate is not None and short_rate < 0.05:
        return "passed_trainfit_gate"
    if blank_rate >= 0.5 or (ratio is not None and ratio < 0.05):
        return "blank_or_near_empty_collapse"
    if short_rate is not None and short_rate >= 0.5:
        return "short_output_collapse"
    if ratio is not None and ratio < 0.85:
        return "under_length_ctc_output"
    if ratio is not None and ratio > 1.15:
        return "over_length_ctc_output"
    if per is not None and per > pass_per:
        return "sane_length_but_wrong_tokens"
    return "needs_review"


def summarize_predictions(run_dir: Path, pass_per: float) -> dict[str, Any]:
    predictions_path = run_dir / "pinyin_predictions.csv"
    metrics_path = run_dir / "metrics.json"
    log_path = run_dir / "training_log.csv"
    metrics = read_metrics(metrics_path)
    rows = read_csv(predictions_path) if predictions_path.exists() else []
    substitutions: Counter[str] = Counter()
    deletions: Counter[str] = Counter()
    insertions: Counter[str] = Counter()
    hyp_tokens: Counter[str] = Counter()
    worst_examples: list[dict[str, Any]] = []
    blank_count = 0
    ratios: list[float] = []
    for row in rows:
        ref = row.get("reference_pinyin", "").split()
        hyp = row.get("prediction_pinyin", "").split()
        hyp_tokens.update(hyp)
        blank_count += int(len(hyp) == 0)
        if ref:
            ratios.append(len(hyp) / len(ref))
        for op, ref_tok, hyp_tok in edit_ops(ref, hyp):
            if op == "sub":
                substitutions[f"{ref_tok}->{hyp_tok}"] += 1
            elif op == "del":
                deletions[ref_tok] += 1
            elif op == "ins":
                insertions[hyp_tok] += 1
        worst_examples.append(
            {
                "sample_id": row.get("sample_id", ""),
                "per": float(row.get("per", "0") or 0),
                "ref_tokens": int(row.get("ref_tokens", "0") or 0),
                "hyp_tokens": int(row.get("hyp_tokens", "0") or 0),
                "reference_pinyin": row.get("reference_pinyin", ""),
                "prediction_pinyin": row.get("prediction_pinyin", ""),
            }
        )
    worst_examples.sort(key=lambda item: item["per"], reverse=True)
    per = metrics.get("per")
    ratio = metrics.get("mean_hyp_ref_length_ratio")
    short_rate = metrics.get("short_hypothesis_rate")
    blank_rate = blank_count / len(rows) if rows else 0.0
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "has_predictions": predictions_path.exists(),
        "has_metrics": metrics_path.exists(),
        "sample_count": len(rows) or metrics.get("sample_count"),
        "per": per,
        "mean_hyp_ref_length_ratio": ratio if ratio is not None else (statistics.mean(ratios) if ratios else None),
        "short_hypothesis_rate": short_rate,
        "blank_hypothesis_rate": blank_rate,
        "sequence_exact_rate": metrics.get("sequence_exact_rate"),
        "decode_mode": metrics.get("decode_mode"),
        "trainable_scope": read_metrics(run_dir / "run_manifest.json").get("args", {}).get("trainable_scope") if (run_dir / "run_manifest.json").exists() else None,
        "mtlalpha": read_metrics(run_dir / "run_manifest.json").get("args", {}).get("mtlalpha") if (run_dir / "run_manifest.json").exists() else None,
        "final_training_log_row": read_training_tail(log_path),
        "top_substitutions": [{"pair": key, "count": value} for key, value in substitutions.most_common(20)],
        "top_deletions": [{"token": key, "count": value} for key, value in deletions.most_common(20)],
        "top_insertions": [{"token": key, "count": value} for key, value in insertions.most_common(20)],
        "top_hyp_tokens": [{"token": key, "count": value} for key, value in hyp_tokens.most_common(20)],
        "worst_examples": worst_examples[:8],
        "failure_class": classify_run(
            float(per) if per is not None else None,
            float(ratio) if ratio is not None else (statistics.mean(ratios) if ratios else None),
            float(short_rate) if short_rate is not None else None,
            blank_rate,
            pass_per,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pass-per", type=float, default=0.05)
    args = parser.parse_args()

    input_root = Path(args.input_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(
        path
        for path in input_root.iterdir()
        if path.is_dir() and ((path / "metrics.json").exists() or (path / "training_log.csv").exists())
    )
    summaries = [summarize_predictions(path, args.pass_per) for path in run_dirs]
    best = min(
        (item for item in summaries if item.get("per") is not None),
        key=lambda item: float(item["per"]),
        default=None,
    )
    report = {
        "input_root": str(input_root),
        "pass_per": args.pass_per,
        "run_count": len(summaries),
        "best_completed_run": best["run_id"] if best else None,
        "best_completed_per": best["per"] if best else None,
        "gate_passed": bool(best and float(best["per"]) <= args.pass_per),
        "summaries": summaries,
        "verdict": "pass" if best and float(best["per"]) <= args.pass_per else "failed_trainfit_gate",
    }
    (output_dir / "trainfit_prediction_diagnosis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Trainfit Prediction Diagnosis",
        "",
        f"- verdict: `{report['verdict']}`",
        f"- input_root: `{input_root}`",
        f"- best_completed_run: `{report['best_completed_run']}`",
        f"- best_completed_per: `{report['best_completed_per']}`",
        f"- pass_per: `{args.pass_per}`",
        "",
        "| Run | PER | Length Ratio | Short Rate | Blank Rate | Class |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for item in summaries:
        lines.append(
            "| {run} | {per} | {ratio} | {short} | {blank:.4f} | `{klass}` |".format(
                run=item["run_id"],
                per=item.get("per"),
                ratio=item.get("mean_hyp_ref_length_ratio"),
                short=item.get("short_hypothesis_rate"),
                blank=float(item.get("blank_hypothesis_rate") or 0.0),
                klass=item["failure_class"],
            )
        )
    lines.extend(["", "## Best Run Error Pattern", ""])
    if best:
        lines.append(f"Best run `{best['run_id']}` is `{best['failure_class']}`.")
        lines.append("")
        lines.append("Top deletions:")
        for item in best["top_deletions"][:10]:
            lines.append(f"- `{item['token']}`: `{item['count']}`")
        lines.append("")
        lines.append("Top substitutions:")
        for item in best["top_substitutions"][:10]:
            lines.append(f"- `{item['pair']}`: `{item['count']}`")
        lines.append("")
        lines.append("Worst examples:")
        for item in best["worst_examples"][:4]:
            lines.append(f"- `{item['sample_id']}` PER `{item['per']}`, ref `{item['ref_tokens']}`, hyp `{item['hyp_tokens']}`")
    (output_dir / "trainfit_prediction_diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "verdict": report["verdict"]}, indent=2))
    return 0 if report["verdict"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
