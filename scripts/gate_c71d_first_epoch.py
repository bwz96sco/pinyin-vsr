#!/usr/bin/env python3
"""Gate C71D first-epoch/full-run health from training artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def maybe_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def metric_row(row: dict[str, str]) -> dict[str, Any]:
    fields = (
        "epoch",
        "batch_idx",
        "loss",
        "loss_ctc",
        "loss_att",
        "decoder_acc",
        "valid_per",
        "checkpoint_score",
        "lr",
        "frozen_batchnorm_count",
        "eval_checkpoint_path",
    )
    out: dict[str, Any] = {}
    for field in fields:
        value = row.get(field)
        number = maybe_float(value)
        out[field] = number if number is not None else value
    return out


def worsened(first: dict[str, str], latest: dict[str, str], key: str, margin: float = 0.0) -> bool:
    a = maybe_float(first.get(key))
    b = maybe_float(latest.get(key))
    if a is None or b is None:
        return False
    return b > a * (1.0 + margin)


def gate(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    train_dir = args.train_dir.expanduser().resolve()
    root = args.root.expanduser().resolve() if args.root else train_dir.parent
    training_log = train_dir / "training_log.csv"
    metrics_path = train_dir / "metrics.json"
    exit_code_path = root / "exit_code.txt"
    stopped_for_c71e_path = root / "stopped_for_c71e_at.txt"
    gate_out = root / "c71d_first_epoch_gate.json"

    rows = read_rows(training_log)
    eval_rows = [row for row in rows if maybe_float(row.get("valid_per")) is not None]
    final_metrics = load_json(metrics_path)
    exit_code = exit_code_path.read_text(encoding="utf-8").strip() if exit_code_path.exists() else None

    status = "waiting_for_first_epoch"
    action = "keep_training"
    reason = "No eval row yet; trainer writes training_log.csv after epoch/eval boundary."
    blocking: list[str] = []
    exit_status = 0

    first_train = metric_row(rows[0]) if rows else None
    latest_train = metric_row(rows[-1]) if rows else None
    first_eval = metric_row(eval_rows[0]) if eval_rows else None
    latest_eval = metric_row(eval_rows[-1]) if eval_rows else None
    latest_valid = maybe_float(eval_rows[-1].get("valid_per")) if eval_rows else None

    if stopped_for_c71e_path.exists() and not final_metrics:
        status = "superseded_by_c71e"
        action = "monitor_c71e"
        reason = "C71D was intentionally stopped after restart_lower_lr gate; C71E lower-LR retry is now the active route."
    elif exit_code not in (None, "", "0") and not final_metrics:
        status = "failed"
        action = "inspect_failure"
        reason = f"Training process exited with nonzero code {exit_code} before final metrics."
        blocking.append("nonzero_exit_without_metrics")
        exit_status = 3
    elif final_metrics:
        best_valid = maybe_float(final_metrics.get("best_valid_per"))
        final_test = maybe_float(final_metrics.get("per"))
        status = "completed"
        if best_valid is not None and best_valid <= args.paper_gate_per:
            action = "summarize_and_route_analysis"
            reason = f"Run completed and best valid PER {best_valid:.6f} meets paper gate {args.paper_gate_per:.6f}."
        elif best_valid is not None and best_valid <= args.retry_gate_per:
            action = "summarize_then_consider_recipe_retry"
            reason = f"Run completed with best valid PER {best_valid:.6f}; retry band <= {args.retry_gate_per:.6f}."
        else:
            action = "summarize_then_stop_or_redirect"
            reason = f"Run completed but best valid PER {best_valid} does not justify recipe search."
        latest_valid = best_valid
    elif eval_rows:
        status = "first_epoch_available" if len(eval_rows) == 1 else "multi_epoch_available"
        finite_keys = ("loss", "loss_ctc", "loss_att", "valid_per")
        missing_or_bad = [key for key in finite_keys if maybe_float(eval_rows[-1].get(key)) is None]
        if missing_or_bad:
            action = "restart_lower_lr"
            reason = f"Latest eval row has non-finite/missing values: {', '.join(missing_or_bad)}."
            blocking.extend(f"bad_{key}" for key in missing_or_bad)
            exit_status = 2
        elif latest_valid is not None and latest_valid <= args.incumbent_per:
            action = "keep_training"
            reason = f"Valid PER {latest_valid:.6f} already beats incumbent {args.incumbent_per:.6f}."
        elif latest_valid is not None and latest_valid <= args.paper_gate_per:
            action = "keep_training"
            reason = f"Valid PER {latest_valid:.6f} is inside paper gate band; continue to completion."
        elif latest_valid is not None and latest_valid <= args.retry_gate_per:
            action = "keep_training"
            reason = f"Valid PER {latest_valid:.6f} is in recipe-retry band; continue for trend before final decision."
        else:
            both_losses_worse = bool(rows) and worsened(rows[0], rows[-1], "loss_ctc") and worsened(rows[0], rows[-1], "loss_att")
            per_not_improving = len(eval_rows) >= 2 and (
                maybe_float(eval_rows[-1].get("valid_per")) is not None
                and maybe_float(eval_rows[0].get("valid_per")) is not None
                and maybe_float(eval_rows[-1].get("valid_per")) >= maybe_float(eval_rows[0].get("valid_per"))
            )
            if both_losses_worse or per_not_improving:
                action = "restart_lower_lr"
                reason = (
                    f"Valid PER {latest_valid:.6f} is worse than retry gate {args.retry_gate_per:.6f}, "
                    "and loss/PER trend is bad."
                )
                blocking.append("bad_first_epoch_trend")
                exit_status = 2
            else:
                action = "keep_training_one_more_epoch"
                reason = (
                    f"Valid PER {latest_valid:.6f} is worse than retry gate {args.retry_gate_per:.6f}, "
                    "but loss trend does not yet prove divergence."
                )

    summary = {
        "status": status,
        "action": action,
        "reason": reason,
        "blocking": blocking,
        "root": str(root),
        "train_dir": str(train_dir),
        "training_log_path": str(training_log),
        "training_log_exists": training_log.exists(),
        "metrics_path": str(metrics_path),
        "metrics_exists": metrics_path.exists(),
        "exit_code_path": str(exit_code_path),
        "exit_code": exit_code,
        "stopped_for_c71e_path": str(stopped_for_c71e_path),
        "stopped_for_c71e": stopped_for_c71e_path.read_text(encoding="utf-8").strip()
        if stopped_for_c71e_path.exists()
        else None,
        "rows": len(rows),
        "eval_rows": len(eval_rows),
        "incumbent_per": args.incumbent_per,
        "paper_gate_per": args.paper_gate_per,
        "retry_gate_per": args.retry_gate_per,
        "latest_valid_per": latest_valid,
        "first_train": first_train,
        "latest_train": latest_train,
        "first_eval": first_eval,
        "latest_eval": latest_eval,
        "final_metrics": {
            "best_valid_per": final_metrics.get("best_valid_per"),
            "best_valid_epoch": final_metrics.get("best_valid_epoch"),
            "test_per": final_metrics.get("per"),
            "best_checkpoint_path": final_metrics.get("best_checkpoint_path"),
        }
        if final_metrics
        else {},
    }
    gate_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary, exit_status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--incumbent-per", type=float, default=0.6418770825151081)
    parser.add_argument("--paper-gate-per", type=float, default=0.65)
    parser.add_argument("--retry-gate-per", type=float, default=0.70)
    _, exit_status = gate(parser.parse_args())
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
