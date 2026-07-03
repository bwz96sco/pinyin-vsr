#!/usr/bin/env python3
"""Summarize C71D full-recipe training and post-training controls."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_training_log(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric(path: Path) -> dict[str, Any]:
    data = load_json(path)
    return {
        "path": str(path),
        "exists": bool(data),
        "per": data.get("per"),
        "total_substitutions": data.get("total_substitutions"),
        "total_deletions": data.get("total_deletions"),
        "total_insertions": data.get("total_insertions"),
        "total_ref_tokens": data.get("total_ref_tokens"),
        "total_hyp_tokens": data.get("total_hyp_tokens"),
        "mean_hyp_ref_length_ratio": data.get("mean_hyp_ref_length_ratio"),
        "short_hypothesis_rate": data.get("short_hypothesis_rate"),
        "decode_mode": data.get("decode_mode"),
        "beam_size": data.get("beam_size"),
        "ctc_weight": data.get("ctc_weight"),
        "lm_path": data.get("lm_path"),
        "lm_weight": data.get("lm_weight"),
    }


def per_value(item: dict[str, Any]) -> float | None:
    value = item.get("per")
    return float(value) if value is not None else None


def best_available_view(items: dict[str, dict[str, Any]]) -> tuple[str | None, float | None]:
    values = [
        (name, value)
        for name, item in items.items()
        if (value := per_value(item)) is not None
    ]
    if not values:
        return None, None
    return min(values, key=lambda item: item[1])


def classify(per: float | None) -> str:
    if per is None:
        return "incomplete"
    if per <= 0.55:
        return "analysis_paper_route"
    if per <= 0.65:
        return "cautious_paper_route"
    if per <= 0.70:
        return "recipe_retry_route"
    return "stop_or_redirect_route"


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# C71D Full Recipe Summary",
        "",
        f"- gate: `{summary['gate']['verdict']}`",
        f"- decision: {summary['gate']['decision']}",
        f"- warnings: `{summary['gate'].get('warnings', [])}`",
        f"- primary gate PER: `{summary['primary_gate_per']}`",
        f"- greedy valid PER: `{summary['greedy_valid']['per']}`",
        f"- beam no-LM valid PER: `{summary['beam_no_lm_valid']['per']}`",
        f"- beam LM valid PER: `{summary['beam_lm_valid']['per']}`",
        f"- shuffled selected PER: `{summary['shuffled_selected']['per']}`",
        f"- best checkpoint: `{summary['best_checkpoint_path']}`",
        "",
        "## Metrics",
        "",
        "| view | PER | S | D | I | hyp/ref | short |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("greedy_valid", "beam_no_lm_valid", "beam_lm_valid", "shuffled_selected"):
        item = summary[name]
        lines.append(
            f"| {name} | {item.get('per')} | {item.get('total_substitutions')} | "
            f"{item.get('total_deletions')} | {item.get('total_insertions')} | "
            f"{item.get('mean_hyp_ref_length_ratio')} | {item.get('short_hypothesis_rate')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--train-dir", required=True, type=Path)
    parser.add_argument("--c71c-summary", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--min-shuffled-per", type=float, default=0.95)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    train_dir = args.train_dir.expanduser().resolve()
    train_metrics = load_json(train_dir / "metrics.json")
    training_log = read_training_log(train_dir / "training_log.csv")
    c71c_summary = load_json(args.c71c_summary.expanduser().resolve())
    decode_default = c71c_summary.get("decode_default", {})
    selected_decode_for_c71d = bool(decode_default.get("selected_decode_for_c71d"))

    best_checkpoint_path = train_metrics.get("best_checkpoint_path") or str(train_dir / "best_valid_checkpoint.pt")
    greedy_valid = metric(root / "c71d_best_valid_greedy" / "metrics.json")
    beam_no_lm_valid = metric(root / "c71d_best_valid_beam_no_lm" / "metrics.json")
    beam_lm_valid = metric(root / "c71d_best_valid_beam_lm" / "metrics.json")
    shuffled_selected = metric(root / "c71d_shuffled_selected_decode" / "metrics.json")

    if selected_decode_for_c71d:
        primary_gate_view, practical_per = best_available_view(
            {
                "greedy_valid": greedy_valid,
                "beam_no_lm_valid": beam_no_lm_valid,
                "beam_lm_valid": beam_lm_valid,
            }
        )
    else:
        primary_gate_view = "greedy_valid"
        practical_per = per_value(greedy_valid)

    shuffled_per = per_value(shuffled_selected)
    blocking: list[str] = []
    warnings: list[str] = []
    if not train_metrics:
        blocking.append("missing_training_metrics")
    if not Path(best_checkpoint_path).exists():
        blocking.append("missing_best_checkpoint")
    if per_value(greedy_valid) is None:
        blocking.append("missing_greedy_valid_eval")
    if per_value(beam_no_lm_valid) is None:
        blocking.append("missing_beam_no_lm_valid_eval")
    if per_value(beam_lm_valid) is None:
        blocking.append("missing_beam_lm_valid_eval")
    if shuffled_per is None:
        blocking.append("missing_shuffled_selected_eval")
    elif shuffled_per < args.min_shuffled_per:
        if selected_decode_for_c71d:
            blocking.append("selected_decode_shuffled_control_too_good")
        else:
            warnings.append("unused_selected_decode_shuffled_control_too_good")

    route = classify(practical_per)
    if blocking:
        verdict = "incomplete" if any(item.startswith("missing_") for item in blocking) else "fail"
        decision = "C71D evidence incomplete or failed control; do not claim training result yet."
    else:
        verdict = route
        if route == "analysis_paper_route":
            decision = "C71D reached strong target; proceed to analysis paper evidence pack."
        elif route == "cautious_paper_route":
            decision = "C71D reached workshop/cautious paper target; proceed with diagnostic analysis."
        elif route == "recipe_retry_route":
            decision = "C71D improved enough to justify one recipe-only retry."
        else:
            decision = "C71D did not reach useful range; stop or redirect instead of architecture churn."

    summary = {
        "root": str(root),
        "train_dir": str(train_dir),
        "training_metrics_path": str(train_dir / "metrics.json"),
        "training_log_path": str(train_dir / "training_log.csv"),
        "training_log_rows": len(training_log),
        "best_valid_per_during_training": train_metrics.get("best_valid_per"),
        "best_valid_epoch": train_metrics.get("best_valid_epoch"),
        "best_checkpoint_path": best_checkpoint_path,
        "c71c_summary_path": str(args.c71c_summary),
        "c71c_best_valid": c71c_summary.get("best_valid", {}),
        "c71c_decode_default": decode_default,
        "greedy_valid": greedy_valid,
        "beam_no_lm_valid": beam_no_lm_valid,
        "beam_lm_valid": beam_lm_valid,
        "shuffled_selected": shuffled_selected,
        "primary_gate_view": primary_gate_view,
        "primary_gate_per": practical_per,
        "route_class": route,
        "gate": {
            "campaign_id": "C71D",
            "verdict": verdict,
            "blocking_failures": blocking,
            "warnings": warnings,
            "decision": decision,
        },
    }
    args.output_json.expanduser().resolve().write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (root / "gate_summary.json").write_text(
        json.dumps(summary["gate"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(args.output_md.expanduser().resolve(), summary)
    print(json.dumps(summary["gate"], indent=2, ensure_ascii=False), flush=True)
    return 0 if not blocking else (1 if summary["gate"]["verdict"] == "incomplete" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
