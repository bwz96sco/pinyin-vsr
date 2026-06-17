#!/usr/bin/env python3
"""Load one AutoAVSR DataModule batch from generated pinyin labels."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoavsr-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--sp-model-path", required=True, type=Path)
    parser.add_argument("--dict-path", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--max-frames", default=2000, type=int)
    parser.add_argument("--train-num-buckets", default=2, type=int)
    return parser.parse_args()


def tensor_summary(value):
    if hasattr(value, "shape"):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.autoavsr_root.resolve()))
    os.environ["AUTOAVSR_SP_MODEL_PATH"] = str(args.sp_model_path.resolve())
    os.environ["AUTOAVSR_DICT_PATH"] = str(args.dict_path.resolve())

    from datamodule.data_module import DataModule

    dm_args = SimpleNamespace(
        root_dir=str(args.data_root.resolve()),
        train_file=args.train_file,
        val_file=args.val_file,
        test_file=args.test_file,
        modality="video",
        max_frames=args.max_frames,
        decode_snr_target=999999,
    )
    datamodule = DataModule(
        dm_args,
        batch_size=1,
        train_num_buckets=args.train_num_buckets,
        train_shuffle=False,
        num_workers=0,
    )
    batch = next(iter(datamodule.train_dataloader()))
    summary = {
        "status": "ok",
        "batch_keys": sorted(batch.keys()),
        "items": {key: tensor_summary(value) for key, value in batch.items()},
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
