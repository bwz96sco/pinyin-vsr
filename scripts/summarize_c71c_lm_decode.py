#!/usr/bin/env python3
"""Summarize C71C pinyin LM decode sweeps and select the next decode config."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


VALID_RE = re.compile(
    r"valid_(?P<kind>beam_no_lm|beam_lm)_b(?P<beam>\d+)_ctc(?P<ctc>[\d.]+)_lb(?P<lb>[-\d.]+)(?:_(?P<order>\d+)g_w(?P<lmw>[\d.]+))?$"
)
SHUFFLED_RE = re.compile(r"shuffled_selected_(?P<name>.+)$")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_run_dir(path: Path) -> dict[str, Any]:
    match = VALID_RE.match(path.name)
    if not match:
        return {
            "name": path.name,
            "split": "other",
            "kind": "other",
        }
    groups = match.groupdict()
    return {
        "name": path.name,
        "split": "valid",
        "kind": groups["kind"],
        "beam_size": int(groups["beam"]),
        "ctc_weight": float(groups["ctc"]),
        "length_bonus": float(groups["lb"]),
        "lm_order": int(groups["order"]) if groups.get("order") else 0,
        "lm_weight": float(groups["lmw"]) if groups.get("lmw") else 0.0,
    }


def collect_runs(root: Path) -> list[dict[str, Any]]:
    runs = []
    for metrics_path in sorted(root.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        metrics = load_json(metrics_path)
        info = parse_run_dir(run_dir)
        shuffled = SHUFFLED_RE.match(run_dir.name)
        if shuffled:
            info = {
                "name": run_dir.name,
                "split": "shuffled",
                "kind": "selected_control",
                "selected_name": shuffled.group("name"),
            }
        info.update(
            {
                "path": str(run_dir),
                "metrics_path": str(metrics_path),
                "per": metrics.get("per"),
                "total_substitutions": metrics.get("total_substitutions"),
                "total_deletions": metrics.get("total_deletions"),
                "total_insertions": metrics.get("total_insertions"),
                "total_ref_tokens": metrics.get("total_ref_tokens"),
                "total_hyp_tokens": metrics.get("total_hyp_tokens"),
                "mean_hyp_ref_length_ratio": metrics.get("mean_hyp_ref_length_ratio"),
                "short_hypothesis_rate": metrics.get("short_hypothesis_rate"),
                "lm_path": metrics.get("lm_path", ""),
                "lm_weight_metric": metrics.get("lm_weight", 0.0),
            }
        )
        runs.append(info)
    return runs


def shell_quote(text: str) -> str:
    return "'" + text.replace("'", "'\"'\"'") + "'"


def write_selected_env(
    path: Path,
    selected: dict[str, Any],
    greedy_per: float,
    best_valid: dict[str, Any],
) -> None:
    best_valid_per = float(best_valid["per"]) if best_valid.get("per") is not None else None
    use_selected_for_c71d = best_valid_per is not None and best_valid_per < greedy_per
    c71d_primary_decode_mode = "beam" if use_selected_for_c71d else "ctc_greedy"
    c71d_primary_lm_path = str(selected.get("lm_path", "")) if use_selected_for_c71d else ""
    c71d_primary_lm_weight = float(selected.get("lm_weight", 0.0)) if use_selected_for_c71d else 0.0
    lines = [
        f"SELECTED_NAME={shell_quote(selected['name'])}",
        f"SELECTED_BEAM_SIZE={int(selected.get('beam_size', 20))}",
        f"SELECTED_CTC_WEIGHT={float(selected.get('ctc_weight', 1.0))}",
        f"SELECTED_LENGTH_BONUS={float(selected.get('length_bonus', 0.0))}",
        f"SELECTED_LM_WEIGHT={float(selected.get('lm_weight', 0.0))}",
        f"SELECTED_LM_PATH={shell_quote(str(selected.get('lm_path', '')))}",
        f"SELECTED_USE_FOR_C71D={1 if use_selected_for_c71d else 0}",
        f"C71D_PRIMARY_DECODE_MODE={shell_quote(c71d_primary_decode_mode)}",
        f"C71D_PRIMARY_LM_WEIGHT={c71d_primary_lm_weight}",
        f"C71D_PRIMARY_LM_PATH={shell_quote(c71d_primary_lm_path)}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# C71C LM Decode Summary",
        "",
        f"- gate: `{summary['gate']['verdict']}`",
        f"- decision: {summary['gate']['decision']}",
        f"- greedy valid PER: `{summary['greedy_valid_per']}`",
        f"- best valid PER: `{summary.get('best_valid', {}).get('per')}`",
        f"- best valid config: `{summary.get('best_valid', {}).get('name')}`",
        f"- best LM valid PER: `{summary.get('best_lm_valid', {}).get('per')}`",
        f"- best no-LM valid PER: `{summary.get('best_no_lm_valid', {}).get('per')}`",
        f"- shuffled selected PER: `{summary.get('selected_shuffled', {}).get('per')}`",
        "",
        "## Valid Runs",
        "",
        "| run | PER | S | D | I | hyp/ref | short |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary["valid_runs"]:
        lines.append(
            f"| `{item['name']}` | {item.get('per')} | {item.get('total_substitutions')} | "
            f"{item.get('total_deletions')} | {item.get('total_insertions')} | "
            f"{item.get('mean_hyp_ref_length_ratio')} | {item.get('short_hypothesis_rate')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--greedy-metrics", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--selected-env", required=True, type=Path)
    parser.add_argument("--min-useful-gain", type=float, default=0.03)
    parser.add_argument("--min-strong-gain", type=float, default=0.05)
    parser.add_argument("--min-shuffled-per", type=float, default=0.95)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    greedy = load_json(args.greedy_metrics.expanduser().resolve())
    greedy_per = float(greedy.get("per", greedy.get("best_valid_per")))
    runs = collect_runs(root)
    valid_runs = [item for item in runs if item.get("split") == "valid" and item.get("per") is not None]
    lm_valid = [item for item in valid_runs if item.get("kind") == "beam_lm"]
    no_lm_valid = [item for item in valid_runs if item.get("kind") == "beam_no_lm"]
    best_valid = min(valid_runs, key=lambda item: float(item["per"])) if valid_runs else {}
    best_lm = min(lm_valid, key=lambda item: float(item["per"])) if lm_valid else {}
    best_no_lm = min(no_lm_valid, key=lambda item: float(item["per"])) if no_lm_valid else {}
    selected = best_valid or best_no_lm or {}
    selected_shuffled = next(
        (item for item in runs if item.get("split") == "shuffled" and item.get("selected_name") == selected.get("name")),
        {},
    )

    if selected:
        write_selected_env(args.selected_env.expanduser().resolve(), selected, greedy_per, best_valid)

    lm_gain = greedy_per - float(best_lm["per"]) if best_lm else None
    best_gain = greedy_per - float(best_valid["per"]) if best_valid else None
    selected_decode_for_c71d = bool(best_gain is not None and best_gain > 0)
    c71d_decode_default = "beam_selected" if selected_decode_for_c71d else "greedy_incumbent"
    blocking = []
    warnings = []
    if not no_lm_valid:
        blocking.append("missing_beam_no_lm_valid")
    if not lm_valid:
        blocking.append("missing_beam_lm_valid")
    if selected_shuffled and float(selected_shuffled.get("per", 0.0)) < args.min_shuffled_per:
        if selected_decode_for_c71d:
            blocking.append("selected_decode_shuffled_control_too_good")
        else:
            warnings.append("unused_selected_decode_shuffled_control_too_good")
    lm_gain_class = "not_measured"
    if lm_gain is not None:
        if lm_gain >= args.min_strong_gain:
            lm_gain_class = "strong"
        elif lm_gain >= args.min_useful_gain:
            lm_gain_class = "useful"
        elif lm_gain > 0:
            lm_gain_class = "small"
        else:
            lm_gain_class = "none"

    gate_complete = bool(valid_runs) and bool(selected_shuffled)
    verdict = "pass" if gate_complete and not blocking else ("incomplete" if not gate_complete else "fail")
    if verdict == "pass":
        decision = (
            "C71C complete. Use selected decode config for C71D; LM gain class: "
            f"{lm_gain_class}."
            if selected_decode_for_c71d
            else "C71C complete. Do not use beam/LM as C71D primary because it does not beat greedy; "
            f"LM gain class: {lm_gain_class}."
        )
    else:
        decision = "C71C incomplete or failed selected-decode control; do not start C71D yet."
    summary = {
        "root": str(root),
        "greedy_metrics": str(args.greedy_metrics),
        "greedy_valid_per": greedy_per,
        "valid_runs": sorted(valid_runs, key=lambda item: float(item["per"])),
        "best_valid": best_valid,
        "best_lm_valid": best_lm,
        "best_no_lm_valid": best_no_lm,
        "selected_shuffled": selected_shuffled,
        "best_gain_vs_greedy": best_gain,
        "lm_gain_vs_greedy": lm_gain,
        "lm_gain_class": lm_gain_class,
        "decode_default": {
            "c71d_decode_default": c71d_decode_default,
            "selected_decode_for_c71d": selected_decode_for_c71d,
            "reason": (
                "Selected C71C beam/LM row beats greedy incumbent."
                if selected_decode_for_c71d
                else "No C71C beam/LM row beats greedy incumbent; keep greedy as C71D primary diagnostic."
            ),
        },
        "gate": {
            "campaign_id": "C71C",
            "verdict": verdict,
            "blocking_failures": blocking,
            "warnings": warnings,
            "allow_c71d": verdict == "pass",
            "decision": decision,
            "c71d_decode_default": c71d_decode_default,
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
    print(json.dumps(summary["gate"], indent=2, ensure_ascii=False))
    return 0 if verdict == "pass" else (1 if verdict == "incomplete" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
