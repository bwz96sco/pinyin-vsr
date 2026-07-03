#!/usr/bin/env python3
"""Audit pinyin label IDs, CTC blank/eos contract, and identity PER."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_units(path: Path) -> dict[int, str]:
    id_to_token: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        token, idx_text = parts
        if idx_text.isdigit():
            id_to_token[int(idx_text)] = token
    return id_to_token


def read_refs(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            row["sample_id"]: row["reference_pinyin"]
            for row in csv.DictReader(handle)
            if row.get("sample_id")
        }


def sample_id_from_rel_path(rel_path: str) -> str:
    return Path(rel_path).stem


def read_cnvsrc_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", maxsplit=3)
            if len(parts) != 4:
                rows.append(
                    {
                        "line_no": line_no,
                        "csv_path": str(path),
                        "status": "malformed",
                        "sample_id": "",
                        "dataset": "",
                        "rel_path": "",
                        "frame_count": None,
                        "token_ids": [],
                    }
                )
                continue
            dataset, rel_path, frame_count_text, token_text = parts
            token_ids: list[int] = []
            token_parse_error = False
            for item in token_text.split():
                try:
                    token_ids.append(int(item))
                except ValueError:
                    token_parse_error = True
            rows.append(
                {
                    "line_no": line_no,
                    "csv_path": str(path),
                    "status": "bad_token" if token_parse_error else "ok",
                    "sample_id": sample_id_from_rel_path(rel_path),
                    "dataset": dataset,
                    "rel_path": rel_path,
                    "frame_count": int(frame_count_text) if frame_count_text.isdigit() else None,
                    "token_ids": token_ids,
                }
            )
    return rows


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_tok in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_tok in enumerate(hyp, start=1):
            cost = 0 if ref_tok == hyp_tok else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def decode_ids(token_ids: list[int], id_to_token: dict[int, str]) -> list[str]:
    return [id_to_token[idx] for idx in token_ids if idx in id_to_token]


def audit_checkpoint(path: Path, expected_odim: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mismatches = payload.get("shape_mismatch_sample", [])
    output_head_keys = {
        "ctc.ctc_lo.weight",
        "ctc.ctc_lo.bias",
        "decoder.embed.0.weight",
        "decoder.output_layer.weight",
        "decoder.output_layer.bias",
    }
    relevant = [item for item in mismatches if item.get("key") in output_head_keys]
    bad_target_shapes = [
        item
        for item in relevant
        if not item.get("target_shape") or int(item["target_shape"][0]) != expected_odim
    ]
    unexpected_relevant = [
        item
        for item in mismatches
        if item.get("key") not in output_head_keys
    ]
    loaded_tensor_count = payload.get("loaded_tensor_count")
    target_tensor_count = payload.get("target_tensor_count")
    shape_mismatch_count = payload.get("shape_mismatch_count") or 0
    clean_full_load = (
        loaded_tensor_count == target_tensor_count
        and not payload.get("missing_tensor_count")
        and not payload.get("unexpected_tensor_count")
        and not shape_mismatch_count
    )
    output_head_remap = bool(relevant) and not bad_target_shapes and not unexpected_relevant
    return {
        "path": str(path),
        "loaded_tensor_count": loaded_tensor_count,
        "target_tensor_count": target_tensor_count,
        "missing_tensor_count": payload.get("missing_tensor_count"),
        "unexpected_tensor_count": payload.get("unexpected_tensor_count"),
        "shape_mismatch_count": shape_mismatch_count,
        "expected_odim": expected_odim,
        "relevant_output_head_mismatches": relevant,
        "bad_target_shapes": bad_target_shapes,
        "unexpected_non_output_mismatches": unexpected_relevant,
        "verdict": "pass" if clean_full_load or output_head_remap else "review",
        "verdict_reason": "clean_full_load" if clean_full_load else ("output_head_remap_only" if output_head_remap else "review_required"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units-path", required=True)
    parser.add_argument("--refs-csv")
    parser.add_argument("--csv", action="append", required=True, help="CNVSRC-style label CSV. Repeatable.")
    parser.add_argument("--checkpoint-load-audit", action="append", default=[])
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    units_path = Path(args.units_path).expanduser().resolve()
    id_to_token = read_units(units_path)
    refs = read_refs(Path(args.refs_csv).expanduser().resolve() if args.refs_csv else None)
    rows: list[dict[str, Any]] = []
    for csv_path in args.csv:
        rows.extend(read_cnvsrc_rows(Path(csv_path).expanduser().resolve()))

    expected_ids = set(range(1, len(id_to_token) + 1))
    seen_ids = {
        idx
        for row in rows
        for idx in row["token_ids"]
    }
    reserved_ids = {0, len(id_to_token) + 1}
    invalid_ids = sorted(seen_ids - expected_ids)
    reserved_seen = sorted(seen_ids & reserved_ids)
    missing_unit_ids = sorted(expected_ids - set(id_to_token))
    token_counts = Counter(id_to_token.values())
    duplicate_units = [
        token
        for token, count in token_counts.items()
        if count > 1
    ]

    identity_rows: list[dict[str, Any]] = []
    total_edits = 0
    total_ref = 0
    ref_mismatch_examples: list[dict[str, Any]] = []
    missing_ref_count = 0
    for row in rows:
        decoded = decode_ids(row["token_ids"], id_to_token)
        decoded_text = " ".join(decoded)
        ref_text = refs.get(row["sample_id"], decoded_text)
        if refs and row["sample_id"] not in refs:
            missing_ref_count += 1
        if refs and row["sample_id"] in refs and ref_text != decoded_text and len(ref_mismatch_examples) < 12:
            ref_mismatch_examples.append(
                {
                    "sample_id": row["sample_id"],
                    "decoded_from_ids": decoded_text,
                    "reference_pinyin": ref_text,
                }
            )
        ref_tokens = ref_text.split()
        edits = edit_distance(ref_tokens, decoded)
        total_edits += edits
        total_ref += len(ref_tokens)
        identity_rows.append(
            {
                "sample_id": row["sample_id"],
                "source_csv": row["csv_path"],
                "reference_pinyin": ref_text,
                "prediction_pinyin": decoded_text,
                "edits": edits,
                "ref_tokens": len(ref_tokens),
                "hyp_tokens": len(decoded),
                "per": edits / len(ref_tokens) if ref_tokens else 0.0,
                "sequence_exact": ref_tokens == decoded,
            }
        )

    checkpoint_audits = [
        audit_checkpoint(Path(path).expanduser().resolve(), len(id_to_token) + 2)
        for path in args.checkpoint_load_audit
    ]
    hard_failures = [
        bool(invalid_ids),
        bool(reserved_seen),
        bool(missing_unit_ids),
        bool(duplicate_units),
        bool(ref_mismatch_examples),
        any(item["verdict"] == "review" for item in checkpoint_audits),
    ]
    report = {
        "units_path": str(units_path),
        "csv_paths": args.csv,
        "refs_csv": args.refs_csv or "",
        "unit_count_without_blank_eos": len(id_to_token),
        "blank_id": 0,
        "eos_id": len(id_to_token) + 1,
        "expected_odim": len(id_to_token) + 2,
        "row_count": len(rows),
        "invalid_label_ids": invalid_ids,
        "reserved_ids_seen_in_labels": reserved_seen,
        "missing_unit_ids": missing_unit_ids,
        "duplicate_unit_ids": duplicate_units,
        "missing_ref_count": missing_ref_count,
        "ref_mismatch_examples": ref_mismatch_examples,
        "identity_per": total_edits / total_ref if total_ref else None,
        "identity_total_edits": total_edits,
        "identity_total_ref_tokens": total_ref,
        "checkpoint_audits": checkpoint_audits,
        "verdict": "pass" if not any(hard_failures) and total_edits == 0 else "fail",
    }
    (output_dir / "ctc_label_contract_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if identity_rows:
        with (output_dir / "identity_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(identity_rows[0].keys()))
            writer.writeheader()
            writer.writerows(identity_rows)
    lines = [
        "# CTC Label Contract Audit",
        "",
        f"- verdict: `{report['verdict']}`",
        f"- rows: `{len(rows)}`",
        f"- unit_count_without_blank_eos: `{len(id_to_token)}`",
        f"- blank_id: `0`",
        f"- eos_id: `{len(id_to_token) + 1}`",
        f"- expected_odim: `{len(id_to_token) + 2}`",
        f"- identity_per: `{report['identity_per']}`",
        f"- invalid_label_ids: `{invalid_ids}`",
        f"- reserved_ids_seen_in_labels: `{reserved_seen}`",
        f"- ref_mismatch_examples: `{len(ref_mismatch_examples)}`",
        "",
        "## Checkpoint Output Heads",
        "",
    ]
    for item in checkpoint_audits:
        lines.append(
            f"- `{Path(item['path']).name}`: `{item['verdict']}`, "
            f"loaded `{item['loaded_tensor_count']}/{item['target_tensor_count']}`, "
            f"shape_mismatch_count `{item['shape_mismatch_count']}`"
        )
    (output_dir / "ctc_label_contract_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "verdict": report["verdict"]}, indent=2))
    return 0 if report["verdict"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
