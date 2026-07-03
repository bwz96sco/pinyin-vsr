#!/usr/bin/env python3
"""Audit C5 MultiVSR split predictions after capped held-out failure."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def edit_ops(ref: list[str], hyp: list[str]) -> list[tuple[str, str, str]]:
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    back = [[""] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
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
            dp[i][j], back[i][j] = min(candidates, key=lambda item: item[0])
    i, j = len(ref), len(hyp)
    ops: list[tuple[str, str, str]] = []
    while i > 0 or j > 0:
        op = back[i][j]
        if op in {"ok", "sub"}:
            ops.append((op, ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif op == "del":
            ops.append((op, ref[i - 1], ""))
            i -= 1
        elif op == "ins":
            ops.append((op, "", hyp[j - 1]))
            j -= 1
        else:
            break
    return list(reversed(ops))


def quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p10": None, "p50": None, "p90": None}
    ordered = sorted(values)

    def pick(q: float) -> float:
        index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return ordered[index]

    return {"p10": pick(0.10), "p50": pick(0.50), "p90": pick(0.90)}


def speaker_id(sample_id: str) -> str:
    return sample_id.split("_", 1)[0]


def summarize_split(split_dir: Path) -> dict[str, Any]:
    rows = read_csv(split_dir / "pinyin_predictions.csv")
    metrics = read_json(split_dir / "metrics.json")
    ref_counter: Counter[str] = Counter()
    hyp_counter: Counter[str] = Counter()
    deletions: Counter[str] = Counter()
    insertions: Counter[str] = Counter()
    substitutions: Counter[str] = Counter()
    speakers: Counter[str] = Counter()
    ratios: list[float] = []
    per_values: list[float] = []
    short_examples: list[dict[str, Any]] = []
    worst_examples: list[dict[str, Any]] = []
    total_ok = total_sub = total_del = total_ins = 0
    for row in rows:
        ref = row["reference_pinyin"].split()
        hyp = row["prediction_pinyin"].split()
        ref_counter.update(ref)
        hyp_counter.update(hyp)
        speakers[speaker_id(row["sample_id"])] += 1
        ratio = float(row.get("hyp_ref_ratio") or (len(hyp) / len(ref) if ref else 0.0))
        per = float(row.get("per") or 0.0)
        ratios.append(ratio)
        per_values.append(per)
        for op, ref_tok, hyp_tok in edit_ops(ref, hyp):
            if op == "ok":
                total_ok += 1
            elif op == "sub":
                total_sub += 1
                substitutions[f"{ref_tok}->{hyp_tok}"] += 1
            elif op == "del":
                total_del += 1
                deletions[ref_tok] += 1
            elif op == "ins":
                total_ins += 1
                insertions[hyp_tok] += 1
        example = {
            "sample_id": row["sample_id"],
            "per": per,
            "ref_tokens": len(ref),
            "hyp_tokens": len(hyp),
            "hyp_ref_ratio": ratio,
            "reference_pinyin": row["reference_pinyin"],
            "prediction_pinyin": row["prediction_pinyin"],
        }
        worst_examples.append(example)
        if ratio < 0.5:
            short_examples.append(example)
    worst_examples.sort(key=lambda item: item["per"], reverse=True)
    total_ref = sum(ref_counter.values())
    total_hyp = sum(hyp_counter.values())
    return {
        "metrics": metrics,
        "sample_count": len(rows),
        "speaker_count": len(speakers),
        "speakers": [{"speaker": key, "count": value} for key, value in speakers.most_common()],
        "unique_ref_tokens": len(ref_counter),
        "unique_hyp_tokens": len(hyp_counter),
        "unique_hyp_ref_ratio": len(hyp_counter) / len(ref_counter) if ref_counter else None,
        "total_ref_tokens": total_ref,
        "total_hyp_tokens": total_hyp,
        "edit_counts": {"ok": total_ok, "sub": total_sub, "del": total_del, "ins": total_ins},
        "edit_rates_per_ref": {
            "ok": total_ok / total_ref if total_ref else None,
            "sub": total_sub / total_ref if total_ref else None,
            "del": total_del / total_ref if total_ref else None,
            "ins": total_ins / total_ref if total_ref else None,
        },
        "hyp_ref_ratio_quantiles": quantiles(ratios),
        "per_quantiles": quantiles(per_values),
        "top_ref_tokens": [{"token": key, "count": value} for key, value in ref_counter.most_common(20)],
        "top_hyp_tokens": [{"token": key, "count": value} for key, value in hyp_counter.most_common(20)],
        "top_deletions": [{"token": key, "count": value} for key, value in deletions.most_common(20)],
        "top_insertions": [{"token": key, "count": value} for key, value in insertions.most_common(20)],
        "top_substitutions": [{"pair": key, "count": value} for key, value in substitutions.most_common(20)],
        "worst_examples": worst_examples[:8],
        "short_examples": short_examples[:8],
    }


def classify(splits: dict[str, dict[str, Any]]) -> str:
    train_per = splits["train"]["metrics"]["per"]
    valid_per = splits["valid"]["metrics"]["per"]
    test_per = splits["test"]["metrics"]["per"]
    test_short = splits["test"]["metrics"]["short_hypothesis_rate"]
    train_short = splits["train"]["metrics"]["short_hypothesis_rate"]
    if train_per <= 0.5 and valid_per > 0.5 and test_per > 0.5 and test_short > 0.5:
        return "partial_train_fit_but_heldout_short_wrong_tokens"
    if train_per > 0.5:
        return "underfit_even_on_train512"
    if train_short > 0.5 or test_short > 0.5:
        return "short_output_collapse"
    return "heldout_wrong_tokens"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-eval-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    split_eval_dir = Path(args.split_eval_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = {name: summarize_split(split_eval_dir / name) for name in ("train", "valid", "test")}
    train_speakers = {item["speaker"] for item in splits["train"]["speakers"]}
    valid_speakers = {item["speaker"] for item in splits["valid"]["speakers"]}
    test_speakers = {item["speaker"] for item in splits["test"]["speakers"]}
    failure_class = classify(splits)
    audit = {
        "split_eval_dir": str(split_eval_dir),
        "failure_class": failure_class,
        "gate_verdict": "fail",
        "speaker_overlap": {
            "train_valid": sorted(train_speakers & valid_speakers),
            "train_test": sorted(train_speakers & test_speakers),
            "valid_test": sorted(valid_speakers & test_speakers),
        },
        "splits": splits,
        "decision": "do_not_launch_full_training",
        "recommended_next_routes": [
            "unfreeze_upper_multivsr_encoder_low_lr",
            "audit_crop_frame_contract_on_heldout_samples",
            "increase_temporal_head_capacity_or_use_transformer_ctc_head",
            "try_train512_longer_only_if_train_eval_remains_improving_and_overfit_gate_is_explicit",
        ],
    }
    (output_dir / "failure_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# C5R MultiVSR Failure Audit",
        "",
        f"- failure_class: `{failure_class}`",
        "- decision: `do_not_launch_full_training`",
        "",
        "| Split | PER | Short Rate | Mean Hyp/Ref | Seq Exact | Del Rate | Sub Rate | Ins Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "valid", "test"):
        item = splits[name]
        metrics = item["metrics"]
        rates = item["edit_rates_per_ref"]
        lines.append(
            f"| {name} | {metrics.get('per')} | {metrics.get('short_hypothesis_rate')} | "
            f"{metrics.get('mean_hyp_ref_ratio')} | {metrics.get('sequence_exact_rate')} | "
            f"{rates.get('del')} | {rates.get('sub')} | {rates.get('ins')} |"
        )
    lines.extend(["", "## Speaker Overlap", ""])
    for key, value in audit["speaker_overlap"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Test Top Deletions", ""])
    for item in splits["test"]["top_deletions"][:10]:
        lines.append(f"- `{item['token']}`: `{item['count']}`")
    lines.extend(["", "## Test Worst Examples", ""])
    for item in splits["test"]["worst_examples"][:4]:
        lines.append(f"- `{item['sample_id']}` PER `{item['per']}` ref `{item['ref_tokens']}` hyp `{item['hyp_tokens']}`")
    lines.extend(["", "## Next", "", "Run one-delta adaptation gate before any larger scale."])
    (output_dir / "failure_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "failure_class": failure_class}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
