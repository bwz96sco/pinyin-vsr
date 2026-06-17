#!/usr/bin/env python3
"""Decode an AutoAVSR pinyin checkpoint and write PER-ready predictions."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch

from score_pinyin_predictions import edit_distance


def load_checkpoint(module, checkpoint_path: str) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    if any(key.startswith("model.") for key in state):
        module.load_state_dict(state, strict=True)
        return "lightning_state_dict"
    module.model.load_state_dict(state, strict=True)
    return "model_state_dict"


def collapse_ctc(token_ids: torch.Tensor, blank_id: int = 0) -> torch.Tensor:
    collapsed: list[int] = []
    last = None
    for token in token_ids.tolist():
        token = int(token)
        if token != blank_id and token != last:
            collapsed.append(token)
        last = token
    return torch.tensor(collapsed, dtype=torch.long)


def ctc_greedy_ids(model, enc_feat: torch.Tensor, blank_penalty: float) -> torch.Tensor:
    if blank_penalty == 0.0:
        frame_ids = model.ctc.argmax(enc_feat).squeeze(0).cpu()
    else:
        logp = model.ctc.log_softmax(enc_feat).clone()
        logp[:, :, 0] -= blank_penalty
        frame_ids = logp.argmax(dim=-1).squeeze(0).cpu()
    return collapse_ctc(frame_ids)


def expand_chunks(text: str, separator: str | None) -> str:
    if not separator:
        return text
    return " ".join(text.replace(separator, " ").split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--autoavsr-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sp-model-path", required=True)
    parser.add_argument("--dict-path", required=True)
    parser.add_argument("--beam-size", type=int, default=40)
    parser.add_argument("--decode-ctc-weight", type=float, default=0.1)
    parser.add_argument("--decode-mode", choices=["beam", "ctc_greedy"], default="beam")
    parser.add_argument("--ctc-blank-penalty", type=float, default=0.0)
    parser.add_argument("--video-transform-subset", choices=["train", "val", "test"], default="test")
    parser.add_argument("--oracle-max-output-margin", type=int, default=None)
    parser.add_argument("--chunk-separator", default="")
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    autoavsr_root = Path(args.autoavsr_root).resolve()
    sys.path.insert(0, str(autoavsr_root))
    import os

    os.environ["AUTOAVSR_SP_MODEL_PATH"] = str(Path(args.sp_model_path).resolve())
    os.environ["AUTOAVSR_DICT_PATH"] = str(Path(args.dict_path).resolve())

    from datamodule.av_dataset import AVDataset  # type: ignore
    from datamodule.transforms import AudioTransform, TextTransform, VideoTransform  # type: ignore
    from lightning import ModelModule, get_beam_search_decoder  # type: ignore

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_args = argparse.Namespace(modality="video", pretrained_model_path=None, ctc_weight=0.1)
    module = ModelModule(model_args).to(device)
    checkpoint_format = load_checkpoint(module, args.checkpoint)
    module.eval()
    text_transform = TextTransform()
    beam_search = get_beam_search_decoder(
        module.model,
        module.token_list,
        beam_size=args.beam_size,
        ctc_weight=args.decode_ctc_weight,
    )
    dataset = AVDataset(
        root_dir=args.data_root,
        label_path=str(Path(args.data_root) / "labels" / args.test_file),
        subset=args.video_transform_subset,
        modality="video",
        audio_transform=AudioTransform(args.video_transform_subset),
        video_transform=VideoTransform(args.video_transform_subset),
    )

    rows: list[dict[str, object]] = []
    total_edits = 0
    total_ref = 0
    with torch.no_grad():
        sample_count = len(dataset) if args.max_samples is None else min(len(dataset), args.max_samples)
        for idx in range(sample_count):
            sample = dataset[idx]
            reference = expand_chunks(text_transform.post_process(sample["target"]).strip(), args.chunk_separator)
            ref_tokens = reference.split()
            enc_feat = module.model.frontend(sample["input"].to(device).unsqueeze(0))
            enc_feat = module.model.proj_encoder(enc_feat)
            enc_feat, _ = module.model.encoder(enc_feat, None)
            if args.decode_mode == "ctc_greedy":
                predicted_token_id = ctc_greedy_ids(module.model, enc_feat, args.ctc_blank_penalty)
            else:
                enc_feat = enc_feat.squeeze(0)
                if args.oracle_max_output_margin is None:
                    nbest_hyps = beam_search(enc_feat)
                else:
                    oracle_max_len = max(1, len(ref_tokens) + args.oracle_max_output_margin + 1)
                    nbest_hyps = beam_search(enc_feat, maxlenratio=-oracle_max_len)
                nbest_hyps = [hyp.asdict() for hyp in nbest_hyps[: min(len(nbest_hyps), 1)]]
                predicted_token_id = torch.tensor(list(map(int, nbest_hyps[0]["yseq"][1:])))
            prediction = expand_chunks(
                text_transform.post_process(predicted_token_id).replace("<eos>", "").strip(),
                args.chunk_separator,
            )
            hyp_tokens = prediction.split()
            edits = edit_distance(ref_tokens, hyp_tokens)
            total_edits += edits
            total_ref += len(ref_tokens)
            rows.append(
                {
                    "sample_index": idx,
                    "reference_pinyin": reference,
                    "prediction_pinyin": prediction,
                    "edits": edits,
                    "ref_tokens": len(ref_tokens),
                    "hyp_tokens": len(hyp_tokens),
                    "per": edits / len(ref_tokens) if ref_tokens else 0.0,
                }
            )

    metrics = {
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref,
        "per": total_edits / total_ref if total_ref else None,
        "syllable_accuracy": 1.0 - (total_edits / total_ref) if total_ref else None,
        "checkpoint_format": checkpoint_format,
        "checkpoint": args.checkpoint,
        "beam_size": args.beam_size,
        "decode_ctc_weight": args.decode_ctc_weight,
        "decode_mode": args.decode_mode,
        "ctc_blank_penalty": args.ctc_blank_penalty,
        "video_transform_subset": args.video_transform_subset,
        "oracle_max_output_margin": args.oracle_max_output_margin,
        "chunk_separator": args.chunk_separator,
        "seed": args.seed,
    }
    with (output_dir / "pinyin_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["sample_index"])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
