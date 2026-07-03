#!/usr/bin/env python3
"""Build simple add-k pinyin n-gram LM artifacts from CNVSRC-style train CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_units(path: Path) -> dict[int, str]:
    id_to_token: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        token, idx_text = line.rsplit(maxsplit=1)
        id_to_token[int(idx_text)] = token
    return id_to_token


def read_cnvsrc_token_ids(path: Path) -> list[list[int]]:
    sequences: list[list[int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", maxsplit=3)
            if len(parts) != 4:
                continue
            token_ids = [int(item) for item in parts[3].split() if item]
            sequences.append(token_ids)
    return sequences


def ids_to_tokens(sequences: list[list[int]], id_to_token: dict[int, str]) -> list[list[str]]:
    return [[id_to_token[idx] for idx in seq if idx in id_to_token] for seq in sequences]


def context_key(context: tuple[str, ...]) -> str:
    return "\t".join(context)


def build_counts(sequences: list[list[str]], order: int) -> dict[tuple[str, ...], Counter[str]]:
    contexts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    start = ["<s>"] * max(0, order - 1)
    for seq in sequences:
        padded = start + seq + ["<eos>"]
        for pos in range(len(start), len(padded)):
            token = padded[pos]
            for n in range(1, order + 1):
                context_len = n - 1
                context = tuple(padded[pos - context_len : pos]) if context_len else ()
                contexts[context][token] += 1
    return contexts


def write_corpus(sequences: list[list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(" ".join(seq) for seq in sequences) + "\n", encoding="utf-8")


def write_arpa_preview(
    contexts: dict[tuple[str, ...], Counter[str]],
    vocab: list[str],
    order: int,
    alpha: float,
    path: Path,
    max_rows: int,
) -> None:
    lines = ["\\data\\"]
    for n in range(1, order + 1):
        ngram_count = sum(1 for context in contexts if len(context) == n - 1)
        lines.append(f"ngram {n}={ngram_count}")
    lines.append("")
    rows_written = 0
    for n in range(1, order + 1):
        lines.append(f"\\{n}-grams:")
        for context, counter in sorted(contexts.items()):
            if len(context) != n - 1:
                continue
            total = sum(counter.values())
            denom = total + alpha * len(vocab)
            for token, count in counter.most_common():
                prob = (count + alpha) / denom
                ngram = " ".join((*context, token))
                lines.append(f"{math.log10(prob):.8f}\t{ngram}")
                rows_written += 1
                if max_rows and rows_written >= max_rows:
                    lines.append("")
                    lines.append("\\end\\")
                    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    return
        lines.append("")
    lines.append("\\end\\")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_model(
    sequences: list[list[str]],
    vocab: list[str],
    order: int,
    alpha: float,
    output_dir: Path,
    max_arpa_rows: int,
) -> dict[str, Any]:
    contexts = build_counts(sequences, order)
    payload = {
        "format": "pinyin_ngram_lm_v1",
        "order": order,
        "alpha": alpha,
        "vocab": vocab + ["<eos>"],
        "train_sequence_count": len(sequences),
        "train_token_count": sum(len(seq) for seq in sequences),
        "contexts": {
            context_key(context): {
                "total": sum(counter.values()),
                "counts": dict(counter),
            }
            for context, counter in sorted(contexts.items())
        },
    }
    json_path = output_dir / f"pinyin_{order}gram.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    arpa_path = output_dir / f"pinyin_{order}gram.arpa"
    write_arpa_preview(contexts, payload["vocab"], order, alpha, arpa_path, max_arpa_rows)
    return {
        "order": order,
        "json_path": str(json_path),
        "arpa_preview_path": str(arpa_path),
        "context_count": len(contexts),
        "train_sequence_count": payload["train_sequence_count"],
        "train_token_count": payload["train_token_count"],
        "vocab_size_with_eos": len(payload["vocab"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--units-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--orders", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--max-arpa-rows", type=int, default=200000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    id_to_token = read_units(args.units_path.expanduser().resolve())
    sequences = ids_to_tokens(read_cnvsrc_token_ids(args.train_csv.expanduser().resolve()), id_to_token)
    vocab = [id_to_token[idx] for idx in sorted(id_to_token)]
    write_corpus(sequences, output_dir / "train_pinyin_corpus.txt")
    summaries = [
        write_model(sequences, vocab, order, args.alpha, output_dir, args.max_arpa_rows)
        for order in args.orders
    ]
    summary = {
        "train_csv": str(args.train_csv),
        "units_path": str(args.units_path),
        "output_dir": str(output_dir),
        "alpha": args.alpha,
        "orders": summaries,
    }
    (output_dir / "lm_build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
