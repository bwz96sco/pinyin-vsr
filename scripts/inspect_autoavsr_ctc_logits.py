#!/usr/bin/env python3
"""Inspect AutoAVSR CTC logits for pinyin free-run decode failures."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from score_pinyin_predictions import edit_distance


def import_autoavsr(autoavsr_root: Path, sp_model_path: Path, dict_path: Path) -> tuple[Any, Any, Any, Any]:
    os.environ["AUTOAVSR_SP_MODEL_PATH"] = str(sp_model_path)
    os.environ["AUTOAVSR_DICT_PATH"] = str(dict_path)
    sys.path.insert(0, str(autoavsr_root))
    from datamodule.av_dataset import AVDataset  # type: ignore
    from datamodule.transforms import AudioTransform, TextTransform, VideoTransform  # type: ignore
    from lightning import ModelModule  # type: ignore

    return AVDataset, AudioTransform, TextTransform, VideoTransform, ModelModule


def load_checkpoint(module: torch.nn.Module, checkpoint_path: Path) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    if any(key.startswith("model.") for key in state):
        module.load_state_dict(state, strict=True)
        return "lightning_state_dict"
    module.model.load_state_dict(state, strict=True)
    return "model_state_dict"


def collapse_ctc(token_ids: torch.Tensor, blank_id: int = 0) -> list[int]:
    collapsed: list[int] = []
    last = None
    for token in token_ids.tolist():
        token = int(token)
        if token != blank_id and token != last:
            collapsed.append(token)
        last = token
    return collapsed


def token_names(token_ids: list[int], token_list: list[str]) -> list[str]:
    names = []
    for token_id in token_ids:
        if 0 <= token_id < len(token_list):
            names.append(token_list[token_id])
        else:
            names.append(f"<bad:{token_id}>")
    return names


def expand_chunks(text: str, separator: str | None) -> str:
    if not separator:
        return text
    return " ".join(text.replace(separator, " ").split())


def summarize(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    return {
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--autoavsr-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sp-model-path", required=True)
    parser.add_argument("--dict-path", required=True)
    parser.add_argument("--video-transform-subset", choices=["train", "val", "test"], default="test")
    parser.add_argument("--chunk-separator", default="")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    autoavsr_root = Path(args.autoavsr_root).resolve()
    data_root = Path(args.data_root).resolve()
    sp_model_path = Path(args.sp_model_path).resolve()
    dict_path = Path(args.dict_path).resolve()
    AVDataset, AudioTransform, TextTransform, VideoTransform, ModelModule = import_autoavsr(
        autoavsr_root, sp_model_path, dict_path
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_args = argparse.Namespace(modality="video", pretrained_model_path=None, ctc_weight=0.1)
    module = ModelModule(model_args).to(device)
    checkpoint_format = load_checkpoint(module, Path(args.checkpoint))
    module.eval()
    text_transform = TextTransform()
    token_list = module.token_list
    dataset = AVDataset(
        root_dir=str(data_root),
        label_path=str(data_root / "labels" / args.test_file),
        subset=args.video_transform_subset,
        modality="video",
        audio_transform=AudioTransform(args.video_transform_subset),
        video_transform=VideoTransform(args.video_transform_subset),
    )

    rows: list[dict[str, Any]] = []
    per_values: list[float] = []
    blank_argmax_fracs: list[float] = []
    top1_prob_means: list[float] = []
    entropy_means: list[float] = []
    target_best_prob_means: list[float] = []
    target_top1_coverages: list[float] = []
    target_topk_coverages: list[float] = []
    forced_path_logprob_means: list[float] = []
    collapsed_lens: list[int] = []
    ref_lens: list[int] = []
    global_top1 = Counter()

    sample_count = len(dataset) if args.max_samples is None else min(len(dataset), args.max_samples)
    with torch.no_grad():
        for idx in range(sample_count):
            sample = dataset[idx]
            target_ids = [int(x) for x in sample["target"].reshape(-1).tolist() if int(x) != -1]
            reference = expand_chunks(text_transform.post_process(sample["target"]).strip(), args.chunk_separator)
            ref_tokens = reference.split()

            x = module.model.frontend(sample["input"].to(device).unsqueeze(0))
            x = module.model.proj_encoder(x)
            enc_feat, _ = module.model.encoder(x, None)
            logp = module.model.ctc.log_softmax(enc_feat).squeeze(0)
            prob = logp.exp()
            top_prob, top_ids = prob.max(dim=-1)
            topk_ids = prob.topk(min(args.top_k, prob.shape[-1]), dim=-1).indices
            collapsed_ids = collapse_ctc(top_ids.cpu())
            prediction = expand_chunks(
                text_transform.post_process(torch.tensor(collapsed_ids)).strip(),
                args.chunk_separator,
            )
            hyp_tokens = prediction.split()
            edits = edit_distance(ref_tokens, hyp_tokens)
            per = edits / len(ref_tokens) if ref_tokens else 0.0

            entropy = -(prob * logp).sum(dim=-1)
            blank_frac = float((top_ids == 0).float().mean().cpu())
            top1_mean = float(top_prob.mean().cpu())
            entropy_mean = float(entropy.mean().cpu())

            target_best_probs = []
            target_top1_hits = 0
            target_topk_hits = 0
            for token_id in target_ids:
                frame_probs = prob[:, token_id]
                target_best_probs.append(float(frame_probs.max().cpu()))
                target_top1_hits += int((top_ids == token_id).any().cpu())
                target_topk_hits += int((topk_ids == token_id).any().cpu())
            target_count = max(len(target_ids), 1)
            target_best_prob_mean = sum(target_best_probs) / len(target_best_probs) if target_best_probs else 0.0
            target_top1_coverage = target_top1_hits / target_count
            target_topk_coverage = target_topk_hits / target_count

            forced_mean = None
            try:
                forced_path = module.model.ctc.forced_align(
                    enc_feat, torch.tensor(target_ids, dtype=torch.long).cpu().numpy()
                )
                forced_scores = [float(logp[t, int(label)].cpu()) for t, label in enumerate(forced_path)]
                forced_mean = sum(forced_scores) / len(forced_scores) if forced_scores else None
            except Exception as exc:  # noqa: BLE001
                forced_path = []
                forced_scores = []
                forced_error = str(exc)
            else:
                forced_error = ""

            per_values.append(per)
            blank_argmax_fracs.append(blank_frac)
            top1_prob_means.append(top1_mean)
            entropy_means.append(entropy_mean)
            target_best_prob_means.append(target_best_prob_mean)
            target_top1_coverages.append(target_top1_coverage)
            target_topk_coverages.append(target_topk_coverage)
            if forced_mean is not None:
                forced_path_logprob_means.append(forced_mean)
            collapsed_lens.append(len(collapsed_ids))
            ref_lens.append(len(target_ids))
            global_top1.update(int(x) for x in top_ids.cpu().tolist())

            rows.append(
                {
                    "sample_index": idx,
                    "encoder_frames": int(logp.shape[0]),
                    "reference_token_count": len(target_ids),
                    "collapsed_token_count": len(collapsed_ids),
                    "per": per,
                    "edits": edits,
                    "blank_argmax_frac": blank_frac,
                    "top1_prob_mean": top1_mean,
                    "entropy_mean": entropy_mean,
                    "target_best_prob_mean": target_best_prob_mean,
                    "target_top1_coverage": target_top1_coverage,
                    "target_topk_coverage": target_topk_coverage,
                    "forced_path_logprob_mean": forced_mean,
                    "forced_align_error": forced_error,
                    "reference_pinyin": reference,
                    "prediction_pinyin": prediction,
                    "top10_argmax_tokens": " ".join(
                        f"{token_list[token_id]}:{count}" for token_id, count in Counter(int(x) for x in top_ids.cpu().tolist()).most_common(10)
                    ),
                    "target_piece_prefix": " ".join(token_names(target_ids[:20], token_list)),
                    "collapsed_piece_prefix": " ".join(token_names(collapsed_ids[:20], token_list)),
                }
            )

    total_ref = sum(ref_lens)
    total_hyp = sum(collapsed_lens)
    total_edits = sum(int(row["edits"]) for row in rows)
    summary = {
        "checkpoint": args.checkpoint,
        "checkpoint_format": checkpoint_format,
        "device": str(device),
        "sample_count": len(rows),
        "decode_mode": "ctc_greedy_logit_inspection",
        "video_transform_subset": args.video_transform_subset,
        "per": total_edits / total_ref if total_ref else None,
        "total_edits": total_edits,
        "total_ref_tokens": total_ref,
        "total_collapsed_tokens": total_hyp,
        "mean_ref_len": sum(ref_lens) / len(ref_lens) if ref_lens else None,
        "mean_collapsed_len": sum(collapsed_lens) / len(collapsed_lens) if collapsed_lens else None,
        "blank_argmax_frac": summarize(blank_argmax_fracs),
        "top1_prob_mean": summarize(top1_prob_means),
        "entropy_mean": summarize(entropy_means),
        "target_best_prob_mean": summarize(target_best_prob_means),
        "target_top1_coverage": summarize(target_top1_coverages),
        "target_topk_coverage": summarize(target_topk_coverages),
        "forced_path_logprob_mean": summarize(forced_path_logprob_means),
        "global_top1_tokens": [
            {
                "token_id": token_id,
                "token": token_list[token_id] if 0 <= token_id < len(token_list) else f"<bad:{token_id}>",
                "count": count,
            }
            for token_id, count in global_top1.most_common(20)
        ],
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ctc_logit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "ctc_logit_samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["sample_index"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
