#!/usr/bin/env python3
"""Build pinyin CTC head by averaging pretrained character CTC rows."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_cnvsrc_pinyin import (  # noqa: E402
    build_model,
    load_matching_checkpoint,
    load_units,
    normalize_state_dict,
    sha256_file,
)

PINYIN_RE = re.compile(r"^[a-z]+$")


def import_pypinyin():
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin python ...") from exc
    return Style, lazy_pinyin


def normalize_pinyin(token: str) -> str:
    return token.lower().replace("u:", "v").replace("ü", "v")


def read_units(path: Path) -> dict[int, str]:
    rows: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            token, idx = line.rstrip("\n").rsplit(maxsplit=1)
            rows[int(idx)] = token
    return rows


def char_to_pinyin(char: str) -> str | None:
    Style, lazy_pinyin = import_pypinyin()
    tokens = lazy_pinyin([char], style=Style.NORMAL, strict=False, errors=lambda item: [item])
    if not tokens:
        return None
    token = normalize_pinyin(tokens[0])
    return token if PINYIN_RE.match(token) else None


def build_mapping(char_units_path: Path, pinyin_units_path: Path) -> tuple[dict[int, list[int]], dict[str, Any]]:
    char_units = read_units(char_units_path)
    pinyin_units = read_units(pinyin_units_path)
    pinyin_to_target_idx = {token: idx for idx, token in pinyin_units.items()}
    target_to_char_indices: dict[int, list[int]] = {idx: [] for idx in pinyin_units}
    unknown: list[dict[str, Any]] = []
    out_of_vocab: list[dict[str, Any]] = []
    for char_idx, char in sorted(char_units.items()):
        pinyin = char_to_pinyin(char)
        if pinyin is None:
            unknown.append({"char_index": char_idx, "char": char})
            continue
        target_idx = pinyin_to_target_idx.get(pinyin)
        if target_idx is None:
            out_of_vocab.append({"char_index": char_idx, "char": char, "pinyin": pinyin})
            continue
        target_to_char_indices[target_idx].append(char_idx)
    group_sizes = {pinyin_units[idx]: len(chars) for idx, chars in target_to_char_indices.items()}
    missing = [pinyin_units[idx] for idx, chars in target_to_char_indices.items() if not chars]
    audit = {
        "char_units_path": str(char_units_path),
        "pinyin_units_path": str(pinyin_units_path),
        "char_unit_count": len(char_units),
        "pinyin_unit_count": len(pinyin_units),
        "covered_pinyin_count": len(pinyin_units) - len(missing),
        "missing_pinyin_count": len(missing),
        "missing_pinyin": missing,
        "unknown_count": len(unknown),
        "unknown_sample": unknown[:40],
        "out_of_vocab_count": len(out_of_vocab),
        "out_of_vocab_sample": out_of_vocab[:40],
        "min_group_size": min(group_sizes.values()) if group_sizes else None,
        "max_group_size": max(group_sizes.values()) if group_sizes else None,
        "group_sizes": group_sizes,
    }
    return target_to_char_indices, audit


def load_ctc_head(state: dict[str, torch.Tensor], checkpoint_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        weight = state["ctc.ctc_lo.weight"]
        bias = state["ctc.ctc_lo.bias"]
    except KeyError as exc:
        raise SystemExit(f"Missing CTC head in {checkpoint_path}: {exc}") from exc
    if weight.ndim != 2 or bias.ndim != 1:
        raise SystemExit(f"Invalid CTC head shape in {checkpoint_path}: {tuple(weight.shape)}, {tuple(bias.shape)}")
    return weight, bias


def build_transferred_head(
    char_weight: torch.Tensor,
    char_bias: torch.Tensor,
    target_weight: torch.Tensor,
    target_bias: torch.Tensor,
    mapping: dict[int, list[int]],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    transferred_weight = target_weight.clone()
    transferred_bias = target_bias.clone()
    target_eos = transferred_weight.shape[0] - 1
    char_eos = char_weight.shape[0] - 1
    transferred_weight[0] = char_weight[0]
    transferred_bias[0] = char_bias[0]
    transferred_weight[target_eos] = char_weight[char_eos]
    transferred_bias[target_eos] = char_bias[char_eos]
    fallback_rows: list[int] = []
    averaged_rows: list[dict[str, Any]] = []
    for target_idx, char_indices in sorted(mapping.items()):
        if target_idx in {0, target_eos}:
            continue
        if not char_indices:
            fallback_rows.append(target_idx)
            continue
        source_rows = torch.tensor(char_indices, dtype=torch.long)
        transferred_weight[target_idx] = char_weight.index_select(0, source_rows).mean(dim=0)
        transferred_bias[target_idx] = char_bias.index_select(0, source_rows).mean(dim=0)
        averaged_rows.append({"target_idx": target_idx, "char_count": len(char_indices)})
    audit = {
        "averaged_target_rows": len(averaged_rows),
        "fallback_target_rows": fallback_rows,
        "blank_row_max_abs_diff": float((transferred_weight[0] - char_weight[0]).abs().max().item()),
        "eos_row_max_abs_diff": float((transferred_weight[target_eos] - char_weight[char_eos]).abs().max().item()),
    }
    return transferred_weight, transferred_bias, audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnvsrc-root", required=True)
    parser.add_argument("--config-path")
    parser.add_argument("--model-json")
    parser.add_argument("--source-char-checkpoint", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--fallback-pinyin-checkpoint")
    parser.add_argument("--char-units-path", required=True)
    parser.add_argument("--pinyin-units-path", required=True)
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--output-audit", required=True)
    parser.add_argument("--mtlalpha", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cnvsrc_root = Path(args.cnvsrc_root).expanduser().resolve()
    os.environ["CNVSRC_ROOT"] = str(cnvsrc_root)
    source_char_checkpoint = Path(args.source_char_checkpoint).expanduser().resolve()
    base_checkpoint = Path(args.base_checkpoint).expanduser().resolve()
    fallback_checkpoint = Path(args.fallback_pinyin_checkpoint).expanduser().resolve() if args.fallback_pinyin_checkpoint else None
    char_units_path = Path(args.char_units_path).expanduser().resolve()
    pinyin_units_path = Path(args.pinyin_units_path).expanduser().resolve()
    output_checkpoint = Path(args.output_checkpoint).expanduser().resolve()
    output_audit = Path(args.output_audit).expanduser().resolve()

    token_list, _ = load_units(pinyin_units_path)
    model = build_model(
        cnvsrc_root,
        Path(args.config_path).expanduser().resolve() if args.config_path else None,
        Path(args.model_json).expanduser().resolve() if args.model_json else None,
        len(token_list),
        args.mtlalpha,
    )
    base_load_audit = load_matching_checkpoint(model, base_checkpoint)
    target_state = model.state_dict()
    target_weight = target_state["ctc.ctc_lo.weight"].detach().cpu()
    target_bias = target_state["ctc.ctc_lo.bias"].detach().cpu()
    if fallback_checkpoint is not None:
        fallback_state = normalize_state_dict(torch.load(fallback_checkpoint, map_location="cpu"))
        fallback_weight, fallback_bias = load_ctc_head(fallback_state, fallback_checkpoint)
        if tuple(fallback_weight.shape) != tuple(target_weight.shape):
            raise SystemExit(f"Fallback pinyin head shape mismatch: {tuple(fallback_weight.shape)} vs {tuple(target_weight.shape)}")
        target_weight = fallback_weight.detach().cpu().clone()
        target_bias = fallback_bias.detach().cpu().clone()

    char_state = normalize_state_dict(torch.load(source_char_checkpoint, map_location="cpu"))
    char_weight, char_bias = load_ctc_head(char_state, source_char_checkpoint)
    mapping, mapping_audit = build_mapping(char_units_path, pinyin_units_path)
    transferred_weight, transferred_bias, transfer_audit = build_transferred_head(
        char_weight.detach().cpu(),
        char_bias.detach().cpu(),
        target_weight,
        target_bias,
        mapping,
    )
    target_state["ctc.ctc_lo.weight"] = transferred_weight.to(dtype=target_state["ctc.ctc_lo.weight"].dtype)
    target_state["ctc.ctc_lo.bias"] = transferred_bias.to(dtype=target_state["ctc.ctc_lo.bias"].dtype)
    model.load_state_dict(target_state, strict=True)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    output_audit.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_checkpoint)
    audit = {
        "status": "pass",
        "created_at_unix": time.time(),
        "source_char_checkpoint": str(source_char_checkpoint),
        "source_char_checkpoint_sha256": sha256_file(source_char_checkpoint),
        "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": sha256_file(base_checkpoint),
        "fallback_pinyin_checkpoint": str(fallback_checkpoint) if fallback_checkpoint else "",
        "fallback_pinyin_checkpoint_sha256": sha256_file(fallback_checkpoint) if fallback_checkpoint else "",
        "output_checkpoint": str(output_checkpoint),
        "output_checkpoint_sha256": sha256_file(output_checkpoint),
        "target_shape": list(transferred_weight.shape),
        "base_load_audit": base_load_audit,
        "mapping_audit": mapping_audit,
        "transfer_audit": transfer_audit,
        "args": vars(args),
    }
    output_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
