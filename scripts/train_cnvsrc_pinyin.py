#!/usr/bin/env python3
"""Train/evaluate CNVSRC E2E model on Chinese-LiPS pinyin labels."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


@dataclass
class CsvSample:
    sample_id: str
    dataset_name: str
    rel_path: str
    video_path: str
    frame_count: int
    token_ids: list[int]
    reference_pinyin: str


@dataclass
class AugmentConfig:
    speed_perturb: bool = False
    spatial_jitter: int = 0
    horizontal_flip: bool = False
    photometric: float = 0.0
    temporal_mask: int = 0
    debug_dir: str = ""
    debug_samples: int = 0

    @property
    def enabled(self) -> bool:
        return any(
            [
                self.speed_perturb,
                self.spatial_jitter > 0,
                self.horizontal_flip,
                self.photometric > 0,
                self.temporal_mask > 0,
            ]
        )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_tok in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_tok in enumerate(hyp, start=1):
            cost = 0 if ref_tok == hyp_tok else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def edit_operation_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return total edits, substitutions, deletions, insertions."""
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dist = [[0] * cols for _ in range(rows)]
    op = [[""] * cols for _ in range(rows)]
    for i in range(1, rows):
        dist[i][0] = i
        op[i][0] = "D"
    for j in range(1, cols):
        dist[0][j] = j
        op[0][j] = "I"
    for i, ref_tok in enumerate(ref, start=1):
        for j, hyp_tok in enumerate(hyp, start=1):
            if ref_tok == hyp_tok:
                candidates = [(dist[i - 1][j - 1], "M")]
            else:
                candidates = [(dist[i - 1][j - 1] + 1, "S")]
            candidates.extend(
                [
                    (dist[i - 1][j] + 1, "D"),
                    (dist[i][j - 1] + 1, "I"),
                ]
            )
            best_cost, best_op = min(candidates, key=lambda item: (item[0], "MSDI".index(item[1])))
            dist[i][j] = best_cost
            op[i][j] = best_op
    i = len(ref)
    j = len(hyp)
    substitutions = 0
    deletions = 0
    insertions = 0
    while i > 0 or j > 0:
        current = op[i][j]
        if current == "M":
            i -= 1
            j -= 1
        elif current == "S":
            substitutions += 1
            i -= 1
            j -= 1
        elif current == "D":
            deletions += 1
            i -= 1
        elif current == "I":
            insertions += 1
            j -= 1
        else:
            break
    return dist[-1][-1], substitutions, deletions, insertions


def to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: to_namespace(val) for key, val in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("PyYAML required.") from exc
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_units(units_path: Path) -> tuple[list[str], dict[int, str]]:
    token_by_id: dict[int, str] = {}
    with units_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            token, idx = line.rstrip("\n").rsplit(maxsplit=1)
            token_by_id[int(idx)] = token
    token_list = ["<blank>"] + [token_by_id[idx] for idx in sorted(token_by_id)] + ["<eos>"]
    id_to_token = {idx: token for idx, token in enumerate(token_list)}
    return token_list, id_to_token


def add_cnvsrc_to_path(cnvsrc_root: Path) -> None:
    root = str(cnvsrc_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def load_model_args(config_path: Path | None, model_json_path: Path | None) -> dict[str, Any]:
    if model_json_path is not None:
        with model_json_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list) and len(payload) >= 3 and isinstance(payload[2], dict):
            args = dict(payload[2])
        if isinstance(payload, dict):
            if isinstance(payload.get("model_args"), dict):
                args = dict(payload["model_args"])
            elif isinstance(payload.get("args"), dict):
                args = dict(payload["args"])
            else:
                args = None
        if "args" not in locals() or args is None:
            raise SystemExit(f"Unsupported model.json format: {model_json_path}")
        if args.get("ddim") is None:
            args["ddim"] = args.get("adim")
        if args.get("dheads") is None:
            args["dheads"] = args.get("aheads")
        if args.get("ctc_type") == "warpctc":
            args["ctc_type"] = "builtin"
        return args
    if config_path is None:
        raise SystemExit("Either --config-path or --model-json is required.")
    cfg = load_yaml(config_path)
    return dict(cfg["model"]["visual_backbone"])


def build_model(
    cnvsrc_root: Path,
    config_path: Path | None,
    model_json_path: Path | None,
    odim: int,
    mtlalpha: float | None = None,
    model_impl: str = "cnvsrc_transformer",
):
    add_cnvsrc_to_path(cnvsrc_root)
    if model_impl == "autoavsr_conformer":
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # type: ignore

        ctc_weight = 0.1 if mtlalpha is None else float(mtlalpha)
        model = E2E(odim, modality="video", ctc_weight=ctc_weight)
        setattr(model, "model_impl", model_impl)
        setattr(model, "mtlalpha", ctc_weight)
        return model

    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # type: ignore

    args = to_namespace(load_model_args(config_path, model_json_path))
    if mtlalpha is not None:
        args.mtlalpha = mtlalpha
    model = E2E(odim, args)
    setattr(model, "model_impl", model_impl)
    return model


def initialize_route_separation(model: torch.nn.Module, mode: str) -> dict[str, object]:
    if mode == "none":
        setattr(model, "route_separation_mode", "none")
        return {"mode": "none"}
    if mode not in {"two_head", "two_tower"}:
        raise ValueError(f"Unsupported route separation mode: {mode}")
    if getattr(model, "decoder", None) is None or getattr(model, "ctc", None) is None:
        raise RuntimeError(f"{mode} route separation requires decoder and CTC modules")
    if mode == "two_tower":
        model.add_module("route_b_encoder", copy.deepcopy(model.encoder))
    model.add_module("route_b_decoder", copy.deepcopy(model.decoder))
    model.add_module("route_b_ctc", copy.deepcopy(model.ctc))
    if getattr(model, "proj_decoder", None) is not None:
        model.add_module("route_b_proj_decoder", copy.deepcopy(model.proj_decoder))
    else:
        setattr(model, "route_b_proj_decoder", None)
    setattr(model, "route_separation_mode", mode)
    return {
        "mode": mode,
        "route_a_decoder": "decoder",
        "route_a_ctc": "ctc",
        "route_b_encoder": "route_b_encoder" if mode == "two_tower" else "",
        "route_b_decoder": "route_b_decoder",
        "route_b_ctc": "route_b_ctc",
        "route_b_initialized_from": "route_a_after_checkpoint_load",
    }


def route_separation_mode(model: torch.nn.Module) -> str:
    return str(getattr(model, "route_separation_mode", "none"))


def route_ctc(model: torch.nn.Module, route: str) -> torch.nn.Module:
    if route == "b" and route_separation_mode(model) in {"two_head", "two_tower"}:
        return getattr(model, "route_b_ctc")
    return getattr(model, "ctc")


def route_decoder(model: torch.nn.Module, route: str) -> torch.nn.Module:
    if route == "b" and route_separation_mode(model) in {"two_head", "two_tower"}:
        return getattr(model, "route_b_decoder")
    return getattr(model, "decoder")


def route_proj_decoder(model: torch.nn.Module, route: str) -> torch.nn.Module | None:
    if route == "b" and route_separation_mode(model) in {"two_head", "two_tower"}:
        return getattr(model, "route_b_proj_decoder", None)
    return getattr(model, "proj_decoder", None)


def route_encoder(model: torch.nn.Module, route: str) -> torch.nn.Module:
    if route == "b" and route_separation_mode(model) == "two_tower":
        return getattr(model, "route_b_encoder")
    return getattr(model, "encoder")


def normalize_state_dict(raw: object) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
        raw = raw["model_state_dict"]
    elif isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)}")
    out: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if not torch.is_tensor(value):
            continue
        clean = key[6:] if key.startswith("model.") else key
        out[clean] = value
    return out


def load_matching_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> dict[str, object]:
    raw = torch.load(checkpoint_path, map_location="cpu")
    source = normalize_state_dict(raw)
    target = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    shape_mismatch: list[dict[str, object]] = []
    unexpected: list[str] = []
    for key, value in source.items():
        if key not in target:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            shape_mismatch.append(
                {
                    "key": key,
                    "source_shape": list(value.shape),
                    "target_shape": list(target[key].shape),
                }
            )
            continue
        matched[key] = value
    missing = sorted(set(target) - set(matched))
    model.load_state_dict(matched, strict=False)
    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "source_tensor_count": len(source),
        "target_tensor_count": len(target),
        "loaded_tensor_count": len(matched),
        "missing_tensor_count": len(missing),
        "unexpected_tensor_count": len(unexpected),
        "shape_mismatch_count": len(shape_mismatch),
        "missing_keys_sample": missing[:40],
        "unexpected_keys_sample": unexpected[:40],
        "shape_mismatch_sample": shape_mismatch[:40],
    }


def read_refs(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["sample_id"]: row["reference_pinyin"] for row in csv.DictReader(handle)}


def read_cnvsrc_csv(path: Path, data_root: Path, refs: dict[str, str], limit: int = 0) -> list[CsvSample]:
    samples: list[CsvSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            dataset_name, rel_path, frame_count, token_id_text = line.split(",", maxsplit=3)
            sample_id = Path(rel_path).stem
            token_ids = [int(item) for item in token_id_text.split() if item]
            video_path = data_root / dataset_name / rel_path
            samples.append(
                CsvSample(
                    sample_id=sample_id,
                    dataset_name=dataset_name,
                    rel_path=rel_path,
                    video_path=str(video_path),
                    frame_count=int(frame_count),
                    token_ids=token_ids,
                    reference_pinyin=refs.get(sample_id, ""),
                )
            )
            if limit and len(samples) >= limit:
                break
    return samples


def load_video_frames(path: Path, reader: str) -> tuple[torch.Tensor, str]:
    if reader in {"auto", "torchvision"}:
        try:
            import torchvision  # type: ignore

            video, _, _ = torchvision.io.read_video(str(path), pts_unit="sec")
            if video.numel() == 0:
                raise ValueError("read_video returned empty tensor")
            return video, "torchvision"
        except Exception:
            if reader == "torchvision":
                raise
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless and numpy required.") from exc
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No frames read from {path}")
    return torch.from_numpy(np.stack(frames, axis=0)), "opencv"


def preprocess_opencv_style(video: torch.Tensor, max_frames: int, frame_size: int) -> torch.Tensor:
    frames: list[torch.Tensor] = []
    for frame in video:
        frame = frame.float()
        gray = frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114
        h, w = gray.shape[:2]
        crop = min(h, w)
        top = max((h - crop) // 2, 0)
        left = max((w - crop) // 2, 0)
        gray = gray[top : top + crop, left : left + crop]
        if gray.shape[0] != frame_size or gray.shape[1] != frame_size:
            gray = torch.nn.functional.interpolate(
                gray.unsqueeze(0).unsqueeze(0),
                size=(frame_size, frame_size),
                mode="area",
            ).squeeze(0).squeeze(0)
        frames.append(gray.div(255.0).sub(0.421).div(0.165).unsqueeze(0))
        if max_frames and len(frames) >= max_frames:
            break
    if not frames:
        raise ValueError("No frames left after preprocessing")
    return torch.stack(frames, dim=0)


def preprocess_torchvision_style(video: torch.Tensor, max_frames: int, frame_size: int) -> torch.Tensor:
    try:
        import torchvision  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("torchvision required for --video-reader torchvision.") from exc
    if max_frames:
        video = video[:max_frames]
    if video.numel() == 0:
        raise ValueError("No frames left after max_frames")
    video = video.permute(0, 3, 1, 2).contiguous()
    pipeline = torch.nn.Sequential(
        torch.nn.Identity(),
        torchvision.transforms.CenterCrop(frame_size),
        torchvision.transforms.Grayscale(),
        torchvision.transforms.Normalize(0.421, 0.165),
    )
    return pipeline(video.float().div(255.0))


def load_video_opencv_exact(path: Path, max_frames: int, frame_size: int) -> torch.Tensor:
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless required.") from exc
    cap = cv2.VideoCapture(str(path))
    frames: list[torch.Tensor] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        crop = min(h, w)
        top = max((h - crop) // 2, 0)
        left = max((w - crop) // 2, 0)
        gray = gray[top : top + crop, left : left + crop]
        if gray.shape[0] != frame_size or gray.shape[1] != frame_size:
            gray = cv2.resize(gray, (frame_size, frame_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(gray).float().div_(255.0).sub_(0.421).div_(0.165).unsqueeze(0)
        frames.append(tensor)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise ValueError(f"No frames read from {path}")
    return torch.stack(frames, dim=0)


def load_video_opencv_augmented(
    path: Path,
    max_frames: int,
    frame_size: int,
    augment: AugmentConfig,
    rng: random.Random,
) -> torch.Tensor:
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("opencv-python-headless required.") from exc
    cap = cv2.VideoCapture(str(path))
    raw_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not raw_frames:
        raise ValueError(f"No frames read from {path}")

    speed_factor = rng.choice([0.9, 1.0, 1.1]) if augment.speed_perturb else 1.0
    out_len = max(1, int(math.ceil(len(raw_frames) / speed_factor)))
    if max_frames:
        out_len = min(out_len, max_frames)
    indices = [min(len(raw_frames) - 1, int(round(i * speed_factor))) for i in range(out_len)]
    frames: list[torch.Tensor] = []
    for idx in indices:
        gray = raw_frames[idx]
        h, w = gray.shape[:2]
        crop = min(h, w)
        top = max((h - crop) // 2, 0)
        left = max((w - crop) // 2, 0)
        gray = gray[top : top + crop, left : left + crop]
        if gray.shape[0] != frame_size or gray.shape[1] != frame_size:
            gray = cv2.resize(gray, (frame_size, frame_size), interpolation=cv2.INTER_AREA)
        frames.append(torch.from_numpy(gray).float().div_(255.0).sub_(0.421).div_(0.165).unsqueeze(0))
    return augment_video(torch.stack(frames, dim=0), augment, rng)


def shift_video_spatial(video: torch.Tensor, max_shift: int, rng: random.Random) -> torch.Tensor:
    if max_shift <= 0:
        return video
    shift_y = rng.randint(-max_shift, max_shift)
    shift_x = rng.randint(-max_shift, max_shift)
    if shift_y == 0 and shift_x == 0:
        return video
    t, c, h, w = video.shape
    padded = torch.nn.functional.pad(video, (max_shift, max_shift, max_shift, max_shift), mode="replicate")
    top = max_shift - shift_y
    left = max_shift - shift_x
    return padded[:, :, top : top + h, left : left + w].reshape(t, c, h, w)


def augment_video(video: torch.Tensor, augment: AugmentConfig, rng: random.Random) -> torch.Tensor:
    if not augment.enabled:
        return video
    out = video.clone()
    out = shift_video_spatial(out, augment.spatial_jitter, rng)
    if augment.horizontal_flip and rng.random() < 0.5:
        out = out.flip(dims=[-1])
    if augment.photometric > 0:
        magnitude = float(augment.photometric)
        contrast = 1.0 + rng.uniform(-magnitude, magnitude)
        brightness = rng.uniform(-magnitude, magnitude)
        out = out * contrast + brightness
    if augment.temporal_mask > 0 and out.shape[0] > 1:
        max_span = min(int(augment.temporal_mask), max(1, int(math.ceil(out.shape[0] * 0.12))))
        if max_span >= 2:
            span = rng.randint(2, max_span)
            start = rng.randint(1, max(1, out.shape[0] - span))
            out[start : start + span] = out[start - 1].unsqueeze(0)
    return out


def maybe_write_augmented_debug(video: torch.Tensor, sample: CsvSample, index: int, augment: AugmentConfig) -> None:
    if not augment.debug_dir or index >= augment.debug_samples or video.numel() == 0:
        return
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception:
        return
    debug_dir = Path(augment.debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    frame = video[0, 0].detach().cpu().clamp(-3.0, 3.0)
    frame = ((frame * 0.165 + 0.421).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
    cv2.imwrite(str(debug_dir / f"{index:04d}_{sample.sample_id}.png"), frame)


def load_video(path: Path, max_frames: int, frame_size: int, reader: str) -> tuple[torch.Tensor, str]:
    if reader == "opencv":
        return load_video_opencv_exact(path, max_frames, frame_size), "opencv"
    video, used_reader = load_video_frames(path, reader)
    if used_reader == "torchvision":
        return preprocess_torchvision_style(video, max_frames, frame_size), used_reader
    return load_video_opencv_exact(path, max_frames, frame_size), used_reader


class PinyinDataset(Dataset):
    def __init__(
        self,
        samples: list[CsvSample],
        max_frames: int,
        frame_size: int,
        cache_videos: bool,
        video_reader: str,
        augment: AugmentConfig | None = None,
        augment_enabled: bool = False,
    ) -> None:
        self.samples = samples
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.augment = augment or AugmentConfig()
        self.augment_enabled = augment_enabled and self.augment.enabled
        self.cache_videos = cache_videos and not self.augment_enabled
        self.video_reader = video_reader
        self.cache: dict[str, torch.Tensor] = {}
        self.reader_cache: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        video = self.cache.get(sample.video_path)
        used_reader = self.reader_cache.get(sample.video_path)
        if video is None:
            if self.augment_enabled:
                rng = random.Random(f"{sample.sample_id}:{random.random()}")
                video = load_video_opencv_augmented(Path(sample.video_path), self.max_frames, self.frame_size, self.augment, rng)
                used_reader = "opencv_augmented"
                maybe_write_augmented_debug(video, sample, index, self.augment)
            else:
                video, used_reader = load_video(Path(sample.video_path), self.max_frames, self.frame_size, self.video_reader)
            if self.cache_videos:
                self.cache[sample.video_path] = video
                self.reader_cache[sample.video_path] = used_reader
        if used_reader is None:
            used_reader = self.video_reader
        return {
            "sample": sample,
            "input": video,
            "target": torch.tensor(sample.token_ids, dtype=torch.long),
            "video_reader": used_reader,
        }


def collate(batch: list[dict[str, object]]) -> dict[str, object]:
    inputs = [item["input"] for item in batch]
    targets = [item["target"] for item in batch]
    samples = [item["sample"] for item in batch]
    video_readers = [item["video_reader"] for item in batch]
    return {
        "samples": samples,
        "inputs": pad_sequence(inputs, batch_first=True),
        "input_lengths": torch.tensor([item.shape[0] for item in inputs], dtype=torch.long),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-1),
        "video_readers": video_readers,
    }


def collapse_ctc(ids: list[int], blank_id: int = 0) -> list[int]:
    out: list[int] = []
    last = None
    for idx in ids:
        if idx != blank_id and idx != last:
            out.append(idx)
        last = idx
    return out


def ids_to_pinyin(ids: list[int], id_to_token: dict[int, str], eos_id: int) -> list[str]:
    return [id_to_token[idx] for idx in ids if idx not in (0, eos_id) and idx in id_to_token]


def ctc_greedy_ids(
    ctc_module: torch.nn.Module,
    enc_feat: torch.Tensor,
    eos_id: int,
    temperature: float,
    blank_penalty: float,
    pinyin_bonus: float,
    eos_penalty: float,
) -> list[int]:
    temp = max(float(temperature), 1e-6)
    logits = ctc_module.ctc_lo(enc_feat.unsqueeze(0)) / temp
    if blank_penalty:
        logits[..., 0] -= float(blank_penalty)
    if pinyin_bonus:
        logits[..., 1:eos_id] += float(pinyin_bonus)
    if eos_penalty and eos_id < logits.shape[-1]:
        logits[..., eos_id] -= float(eos_penalty)
    return torch.argmax(logits, dim=-1).cpu().tolist()[0]


class PinyinNgramScorer:
    """Self-contained add-k pinyin n-gram scorer for ESPnet beam search."""

    def __init__(self, lm_path: Path, token_list: list[str], blank_score: float = -20.0) -> None:
        add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
        from espnet.nets.scorer_interface import BatchScorerInterface  # type: ignore

        if not issubclass(self.__class__, BatchScorerInterface):
            self.__class__ = type(self.__class__.__name__, (self.__class__, BatchScorerInterface), {})
        payload = json.loads(lm_path.read_text(encoding="utf-8"))
        if payload.get("format") != "pinyin_ngram_lm_v1":
            raise ValueError(f"Unsupported LM format: {lm_path}")
        self.lm_path = str(lm_path)
        self.order = int(payload["order"])
        self.alpha = float(payload.get("alpha", 0.1))
        self.vocab = list(payload["vocab"])
        self.vocab_set = set(self.vocab)
        self.vocab_size = len(self.vocab)
        self.blank_id = 0
        self.blank_score = float(blank_score)
        self.id_to_lm_token = {
            idx: ("<eos>" if idx == len(token_list) - 1 else token)
            for idx, token in enumerate(token_list)
            if idx != self.blank_id
        }
        self.lm_token_to_id = {
            token: idx
            for idx, token in self.id_to_lm_token.items()
            if token in self.vocab_set
        }
        self.counts: dict[tuple[str, ...], dict[str, int]] = {}
        self.totals: dict[tuple[str, ...], int] = {}
        for context_text, item in payload["contexts"].items():
            context = tuple(context_text.split("\t")) if context_text else ()
            counts = {str(token): int(count) for token, count in item["counts"].items()}
            self.counts[context] = counts
            self.totals[context] = int(item["total"])
        self._vector_cache: dict[tuple[str, ...], torch.Tensor] = {}

    def init_state(self, x: torch.Tensor) -> None:
        return None

    def batch_init_state(self, x: torch.Tensor) -> None:
        return None

    def select_state(self, state: Any, i: int, new_id: int | None = None) -> None:
        return None

    def _prefix_context(self, y: torch.Tensor) -> tuple[str, ...]:
        ids = [int(idx) for idx in y.detach().cpu().tolist()[1:]]
        tokens = [
            self.id_to_lm_token[idx]
            for idx in ids
            if idx in self.id_to_lm_token and self.id_to_lm_token[idx] != "<eos>"
        ]
        padded = ["<s>"] * max(0, self.order - 1) + tokens
        return tuple(padded[-max(0, self.order - 1) :])

    def _lookup_counts(self, context: tuple[str, ...]) -> tuple[dict[str, int], int]:
        for context_len in range(len(context), -1, -1):
            candidate = context[-context_len:] if context_len else ()
            if candidate in self.counts:
                return self.counts[candidate], self.totals[candidate]
        return {}, 0

    def _score_vector_cpu(self, context: tuple[str, ...], n_vocab: int) -> torch.Tensor:
        cached = self._vector_cache.get(context)
        if cached is not None:
            return cached
        counts, total = self._lookup_counts(context)
        denom = total + self.alpha * self.vocab_size
        default = math.log(self.alpha / denom) if denom else -math.log(max(1, self.vocab_size))
        values = torch.full((n_vocab,), default, dtype=torch.float32)
        for token, idx in self.lm_token_to_id.items():
            if idx < n_vocab:
                count = counts.get(token, 0)
                values[idx] = math.log((count + self.alpha) / denom) if denom else default
        if self.blank_id < n_vocab:
            values[self.blank_id] = self.blank_score
        self._vector_cache[context] = values
        if len(self._vector_cache) > 200000:
            self._vector_cache.clear()
        return values

    def score(self, y: torch.Tensor, state: Any, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        values = self._score_vector_cpu(self._prefix_context(y), len(self.id_to_lm_token) + 1)
        return values.to(device=x.device, dtype=x.dtype), None

    def batch_score(self, ys: torch.Tensor, states: list[Any], xs: torch.Tensor) -> tuple[torch.Tensor, list[None]]:
        scores = [
            self._score_vector_cpu(self._prefix_context(y), len(self.id_to_lm_token) + 1)
            for y in ys
        ]
        return torch.stack(scores, dim=0).to(device=xs.device, dtype=xs.dtype), [None for _ in scores]

    def final_score(self, state: Any) -> float:
        return 0.0


def load_pinyin_lm_scorer(lm_path: str, token_list: list[str]) -> PinyinNgramScorer | None:
    if not lm_path:
        return None
    return PinyinNgramScorer(Path(lm_path).expanduser().resolve(), token_list)


def set_encoder_trainable(model: torch.nn.Module, trainable: bool) -> None:
    for param in model.encoder.parameters():
        param.requires_grad = trainable


def set_module_trainable(module: torch.nn.Module | None, trainable: bool) -> None:
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad = trainable


def set_encoder_top_layers_trainable(model: torch.nn.Module, count: int) -> None:
    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "encoders", None)
    if layers is None:
        return
    layer_count = len(layers)
    for layer_index, layer in enumerate(layers):
        set_module_trainable(layer, layer_index >= max(0, layer_count - count))
    set_module_trainable(getattr(encoder, "after_norm", None), True)
    set_module_trainable(getattr(encoder, "norm", None), True)


def apply_trainable_scope(model: torch.nn.Module, scope: str, encoder_trainable: bool) -> None:
    if scope == "all":
        for param in model.parameters():
            param.requires_grad = True
        set_encoder_trainable(model, encoder_trainable)
        return
    for param in model.parameters():
        param.requires_grad = False
    if scope == "decoder_ctc_only":
        set_module_trainable(getattr(model, "decoder", None), True)
        set_module_trainable(getattr(model, "r_decoder", None), True)
        set_module_trainable(getattr(model, "ctc", None), True)
        set_module_trainable(getattr(model, "proj_decoder", None), True)
        set_module_trainable(getattr(model, "route_b_decoder", None), True)
        set_module_trainable(getattr(model, "route_b_ctc", None), True)
        set_module_trainable(getattr(model, "route_b_proj_decoder", None), True)
        return
    if scope == "output_layers_only":
        ctc = getattr(model, "ctc", None)
        set_module_trainable(getattr(ctc, "ctc_lo", None), True)
        decoder = getattr(model, "decoder", None)
        set_module_trainable(getattr(decoder, "output_layer", None), True)
        r_decoder = getattr(model, "r_decoder", None)
        set_module_trainable(getattr(r_decoder, "output_layer", None), True)
        route_b_ctc = getattr(model, "route_b_ctc", None)
        set_module_trainable(getattr(route_b_ctc, "ctc_lo", None), True)
        route_b_decoder = getattr(model, "route_b_decoder", None)
        set_module_trainable(getattr(route_b_decoder, "output_layer", None), True)
        return
    if scope == "top2_ctc_only":
        ctc = getattr(model, "ctc", None)
        set_module_trainable(getattr(ctc, "ctc_lo", None), True)
        set_encoder_top_layers_trainable(model, 2)
        return
    if scope == "route_b_only":
        set_module_trainable(getattr(model, "route_b_encoder", None), True)
        set_module_trainable(getattr(model, "route_b_decoder", None), True)
        set_module_trainable(getattr(model, "route_b_ctc", None), True)
        set_module_trainable(getattr(model, "route_b_proj_decoder", None), True)
        return
    raise ValueError(f"Unsupported trainable scope: {scope}")


def trainable_parameter_count(model: torch.nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def freeze_batchnorm(model: torch.nn.Module, freeze_affine: bool = True) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            count += 1
            if freeze_affine:
                if module.weight is not None:
                    module.weight.requires_grad = False
                if module.bias is not None:
                    module.bias.requires_grad = False
    return count


def count_batchnorm_modules(model: torch.nn.Module) -> int:
    return sum(1 for module in model.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm))


def apply_training_mode(model: torch.nn.Module, scope: str, freeze_bn: bool = False) -> int:
    model.train()
    if scope == "route_b_only":
        # Keep old route and visual encoder behavior fixed; only new route B learns.
        getattr(model, "encoder").eval()
        set_module_eval(getattr(model, "decoder", None))
        set_module_eval(getattr(model, "ctc", None))
        set_module_eval(getattr(model, "proj_decoder", None))
        set_module_train_mode(getattr(model, "route_b_encoder", None))
        set_module_train_mode(getattr(model, "route_b_decoder", None))
        set_module_train_mode(getattr(model, "route_b_ctc", None))
        set_module_train_mode(getattr(model, "route_b_proj_decoder", None))
    return freeze_batchnorm(model) if freeze_bn else 0


def set_module_eval(module: torch.nn.Module | None) -> None:
    if module is not None:
        module.eval()


def set_module_train_mode(module: torch.nn.Module | None) -> None:
    if module is not None:
        module.train()


def reverse_padded_targets(targets: torch.Tensor, ignore_id: int) -> torch.Tensor:
    reversed_targets = torch.full_like(targets, ignore_id)
    for row_idx in range(targets.shape[0]):
        valid = targets[row_idx][targets[row_idx] != ignore_id]
        if valid.numel() > 0:
            reversed_targets[row_idx, : valid.numel()] = torch.flip(valid, dims=[0])
    return reversed_targets


def compute_native_transformer_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    lengths: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask, th_accuracy  # type: ignore
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos  # type: ignore
    from espnet.nets.pytorch_backend.transformer.mask import target_mask  # type: ignore

    encoder_lengths = lengths
    if getattr(model, "transformer_input_layer", None) == "conv1d":
        encoder_lengths = torch.div(lengths, 640, rounding_mode="trunc")
    padding_mask = make_non_pad_mask(encoder_lengths).to(inputs.device).unsqueeze(-2)
    encoded, _ = model.encoder(inputs, padding_mask)

    loss_ctc, _ = model.ctc(encoded, encoder_lengths, targets)
    decoder_input = model.proj_decoder(encoded) if getattr(model, "proj_decoder", None) is not None else encoded

    ys_in_pad, ys_out_pad = add_sos_eos(targets, model.sos, model.eos, model.ignore_id)
    ys_mask = target_mask(ys_in_pad, model.ignore_id)
    pred_pad, _ = model.decoder(ys_in_pad, ys_mask, decoder_input, padding_mask)
    loss_att = model.criterion(pred_pad, ys_out_pad)

    reverse_decoder = getattr(model, "r_decoder", None)
    if reverse_decoder is not None:
        reversed_targets = reverse_padded_targets(targets, model.ignore_id)
        ys_in_pad_reversed, ys_out_pad_reversed = add_sos_eos(
            reversed_targets,
            model.sos,
            model.eos,
            model.ignore_id,
        )
        ys_mask_reversed = target_mask(ys_in_pad_reversed, model.ignore_id)
        pred_pad_reversed, _ = reverse_decoder(
            ys_in_pad_reversed,
            ys_mask_reversed,
            decoder_input,
            padding_mask,
        )
        loss_att_reversed = model.criterion(pred_pad_reversed, ys_out_pad_reversed)
        loss_att = (1 - model.mtlbeta) * loss_att + model.mtlbeta * loss_att_reversed

    loss = model.mtlalpha * loss_ctc + (1 - model.mtlalpha) * loss_att
    acc = th_accuracy(pred_pad.view(-1, model.odim), ys_out_pad, ignore_label=model.ignore_id)
    return loss, loss_ctc, loss_att, acc


def encode_model(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask  # type: ignore

    encoder_lengths = lengths
    if getattr(model, "transformer_input_layer", None) == "conv1d":
        encoder_lengths = torch.div(lengths, 640, rounding_mode="trunc")
    padding_mask = make_non_pad_mask(encoder_lengths).to(inputs.device).unsqueeze(-2)
    if getattr(model, "model_impl", "") == "autoavsr_conformer":
        encoded = model.frontend(inputs)
        encoded = model.proj_encoder(encoded)
        return model.encoder(encoded, padding_mask)[0], padding_mask, encoder_lengths
    encoded, encoded_mask = model.encoder(inputs, padding_mask)
    return encoded, encoded_mask, encoder_lengths


def compute_training_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    lengths: torch.Tensor,
    targets: torch.Tensor,
    route: str = "a",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if route_separation_mode(model) == "two_head" or route != "a":
        return compute_transformer_route_loss(model, inputs, lengths, targets, route)
    if getattr(model, "decoder", None) is not None:
        if getattr(model, "r_decoder", None) is not None and float(getattr(model, "mtlalpha", 1.0)) < 1.0:
            return compute_native_transformer_loss(model, inputs, lengths, targets)
        result = model(inputs, lengths, targets)
        if not isinstance(result, tuple) or len(result) < 4:
            raise RuntimeError(f"Unexpected model forward output: {type(result)}")
        loss, loss_ctc, loss_att, acc = result[:4]
        return loss, loss_ctc, loss_att, acc

    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask  # type: ignore

    encoder_lengths = lengths
    if getattr(model, "transformer_input_layer", None) == "conv1d":
        encoder_lengths = torch.div(lengths, 640, rounding_mode="trunc")
    padding_mask = make_non_pad_mask(encoder_lengths).to(inputs.device).unsqueeze(-2)
    encoded, _ = model.encoder(inputs, padding_mask)
    loss_ctc, _ = model.ctc(encoded, encoder_lengths, targets)
    loss_att = torch.zeros((), dtype=loss_ctc.dtype, device=loss_ctc.device)
    return loss_ctc, loss_ctc, loss_att, 0.0


def compute_transformer_route_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    lengths: torch.Tensor,
    targets: torch.Tensor,
    route: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import th_accuracy  # type: ignore
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos  # type: ignore
    from espnet.nets.pytorch_backend.transformer.mask import target_mask  # type: ignore

    encoded, padding_mask, encoder_lengths = encode_with_route(model, inputs, lengths, route)
    ctc_module = route_ctc(model, route)
    decoder_module = route_decoder(model, route)
    proj_decoder = route_proj_decoder(model, route)
    loss_ctc, _ = ctc_module(encoded, encoder_lengths, targets)
    decoder_input = proj_decoder(encoded) if proj_decoder is not None else encoded
    ys_in_pad, ys_out_pad = add_sos_eos(targets, model.sos, model.eos, model.ignore_id)
    ys_mask = target_mask(ys_in_pad, model.ignore_id)
    pred_pad, _ = decoder_module(ys_in_pad, ys_mask, decoder_input, padding_mask)
    loss_att = model.criterion(pred_pad, ys_out_pad)
    loss = model.mtlalpha * loss_ctc + (1 - model.mtlalpha) * loss_att
    acc = th_accuracy(pred_pad.view(-1, model.odim), ys_out_pad, ignore_label=model.ignore_id)
    return loss, loss_ctc, loss_att, acc


def encoder_forward_for_ctc(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded, _, encoder_lengths = encode_model(model, inputs, lengths)
    return encoded, encoder_lengths


def encode_with_route(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    lengths: torch.Tensor,
    route: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if getattr(model, "model_impl", "") == "autoavsr_conformer":
        return encode_model(model, inputs, lengths)
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask  # type: ignore

    encoder_lengths = lengths
    if getattr(model, "transformer_input_layer", None) == "conv1d":
        encoder_lengths = torch.div(lengths, 640, rounding_mode="trunc")
    padding_mask = make_non_pad_mask(encoder_lengths).to(inputs.device).unsqueeze(-2)
    encoded, encoded_mask = route_encoder(model, route)(inputs, padding_mask)
    return encoded, encoded_mask, encoder_lengths


def ctc_frame_distill_loss(
    model: torch.nn.Module,
    teacher_model: torch.nn.Module,
    batch: dict[str, object],
    device: torch.device,
    temperature: float,
) -> torch.Tensor:
    if getattr(model, "ctc", None) is None or getattr(teacher_model, "ctc", None) is None:
        raise RuntimeError("CTC distillation requires model.ctc and teacher_model.ctc")
    inputs = batch["inputs"].to(device)
    lengths = batch["input_lengths"].to(device)
    student_encoded, student_lengths = encoder_forward_for_ctc(model, inputs, lengths)
    with torch.no_grad():
        teacher_encoded, teacher_lengths = encoder_forward_for_ctc(teacher_model, inputs, lengths)
    max_t = min(student_encoded.shape[1], teacher_encoded.shape[1])
    student_logits = model.ctc.ctc_lo(student_encoded[:, :max_t])
    teacher_logits = teacher_model.ctc.ctc_lo(teacher_encoded[:, :max_t])
    temp = max(float(temperature), 1e-6)
    student_log_probs = F.log_softmax(student_logits / temp, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temp, dim=-1)
    frame_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1) * (temp * temp)
    frame_lengths = torch.minimum(student_lengths, teacher_lengths).clamp(max=max_t)
    mask = torch.arange(max_t, device=device).unsqueeze(0) < frame_lengths.unsqueeze(1)
    return (frame_kl * mask).sum() / mask.sum().clamp_min(1)


def decoder_token_distill_loss(
    model: torch.nn.Module,
    teacher_model: torch.nn.Module,
    batch: dict[str, object],
    device: torch.device,
    temperature: float,
) -> torch.Tensor:
    if getattr(model, "decoder", None) is None or getattr(teacher_model, "decoder", None) is None:
        raise RuntimeError("Decoder distillation requires model.decoder and teacher_model.decoder")
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask  # type: ignore
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos  # type: ignore
    from espnet.nets.pytorch_backend.transformer.mask import target_mask  # type: ignore

    inputs = batch["inputs"].to(device)
    lengths = batch["input_lengths"].to(device)
    targets = batch["targets"].to(device)
    student_encoded, student_lengths = encoder_forward_for_ctc(model, inputs, lengths)
    student_mask = make_non_pad_mask(student_lengths).to(device).unsqueeze(-2)
    if getattr(model, "proj_decoder", None) is not None:
        student_encoded = model.proj_decoder(student_encoded)
    ys_in_pad, ys_out_pad = add_sos_eos(targets, model.sos, model.eos, model.ignore_id)
    ys_mask = target_mask(ys_in_pad, model.ignore_id)
    student_logits, _ = model.decoder(ys_in_pad, ys_mask, student_encoded, student_mask)
    with torch.no_grad():
        teacher_encoded, teacher_lengths = encoder_forward_for_ctc(teacher_model, inputs, lengths)
        teacher_mask = make_non_pad_mask(teacher_lengths).to(device).unsqueeze(-2)
        if getattr(teacher_model, "proj_decoder", None) is not None:
            teacher_encoded = teacher_model.proj_decoder(teacher_encoded)
        teacher_logits, _ = teacher_model.decoder(ys_in_pad, ys_mask, teacher_encoded, teacher_mask)
    max_t = min(student_logits.shape[1], teacher_logits.shape[1])
    temp = max(float(temperature), 1e-6)
    student_log_probs = F.log_softmax(student_logits[:, :max_t] / temp, dim=-1)
    teacher_probs = F.softmax(teacher_logits[:, :max_t] / temp, dim=-1)
    token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1) * (temp * temp)
    target_mask_valid = ys_out_pad[:, :max_t] != model.ignore_id
    return (token_kl * target_mask_valid).sum() / target_mask_valid.sum().clamp_min(1)


def distillation_losses(
    model: torch.nn.Module,
    teacher_model: torch.nn.Module,
    batch: dict[str, object],
    device: torch.device,
    temperature: float,
    ctc_weight: float,
    decoder_weight: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    total = torch.zeros((), dtype=next(model.parameters()).dtype, device=device)
    ctc_loss = None
    decoder_loss = None
    if ctc_weight:
        ctc_loss = ctc_frame_distill_loss(model, teacher_model, batch, device, temperature)
        total = total + ctc_weight * ctc_loss
    if decoder_weight:
        decoder_loss = decoder_token_distill_loss(model, teacher_model, batch, device, temperature)
        total = total + decoder_weight * decoder_loss
    return total, ctc_loss, decoder_loss


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    id_to_token: dict[int, str],
    token_list: list[str],
    eos_id: int,
    decode_mode: str,
    beam_size: int,
    ctc_weight: float,
    length_bonus: float,
    beam_maxlenratio: float,
    beam_minlenratio: float,
    max_batches: int = 0,
    progress_every: int = 0,
    progress_label: str = "eval",
    route_b_sample_ids: set[str] | None = None,
    max_frames: int = 0,
    ctc_temperature: float = 1.0,
    ctc_blank_penalty: float = 0.0,
    ctc_pinyin_bonus: float = 0.0,
    ctc_eos_penalty: float = 0.0,
    lm_path: str = "",
    lm_weight: float = 0.0,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask  # type: ignore

    model.eval()
    route_b_sample_ids = route_b_sample_ids or set()
    beam_search_a = None
    beam_search_b = None
    if decode_mode == "beam":
        beam_search_a = build_beam_search(model, token_list, ctc_weight, length_bonus, beam_size, "a", lm_path, lm_weight)
        if route_separation_mode(model) in {"two_head", "two_tower"}:
            beam_search_b = build_beam_search(model, token_list, ctc_weight, length_bonus, beam_size, "b", lm_path, lm_weight)
    rows: list[dict[str, object]] = []
    total_edits = 0
    total_substitutions = 0
    total_deletions = 0
    total_insertions = 0
    total_ref = 0
    total_hyp = 0
    invalid_token_count = 0
    invalid_sample_count = 0
    cap_hit_count = 0
    exact = 0
    short_hyp = 0
    length_ratios: list[float] = []
    reader_used: set[str] = set()
    legal_tokens = {token for token in token_list if token not in {"<blank>", "<eos>"}}
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            reader_used.update(str(item) for item in batch.get("video_readers", []))
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            encoded, encoded_mask = None, None
            if route_separation_mode(model) != "two_tower":
                encoded, encoded_mask, _ = encode_with_route(model, inputs, lengths, "a")
            for sample_idx, sample in enumerate(batch["samples"]):
                route = "b" if sample.sample_id in route_b_sample_ids else "a"
                if route_separation_mode(model) == "two_tower":
                    encoded_one, encoded_mask_one, _ = encode_with_route(
                        model,
                        inputs[sample_idx : sample_idx + 1],
                        lengths[sample_idx : sample_idx + 1],
                        route,
                    )
                    sample_encoded = encoded_one[0]
                    sample_mask = encoded_mask_one[0] if encoded_mask_one is not None else None
                else:
                    assert encoded is not None
                    sample_encoded = encoded[sample_idx]
                    sample_mask = encoded_mask[sample_idx] if encoded_mask is not None else None
                if sample_mask is not None:
                    enc_len = int(sample_mask.squeeze(0).sum().item()) if sample_mask is not None else sample_encoded.shape[0]
                else:
                    enc_len = sample_encoded.shape[0]
                enc_feat = sample_encoded[:enc_len]
                if decode_mode == "beam":
                    beam_search = beam_search_b if route == "b" else beam_search_a
                    assert beam_search is not None
                    sample_maxlenratio = beam_maxlenratio
                    if beam_maxlenratio < 0:
                        sample_maxlenratio = -min(int(abs(beam_maxlenratio)), max(1, enc_len))
                    nbest = beam_search(enc_feat, maxlenratio=sample_maxlenratio, minlenratio=beam_minlenratio)
                    yseq = nbest[0].yseq.detach().cpu().tolist() if nbest else []
                    collapsed = [idx for idx in yseq[1:] if idx not in (0, eos_id)]
                else:
                    ctc_module = route_ctc(model, route)
                    seq = ctc_greedy_ids(
                        ctc_module,
                        enc_feat,
                        eos_id,
                        ctc_temperature,
                        ctc_blank_penalty,
                        ctc_pinyin_bonus,
                        ctc_eos_penalty,
                    )
                    collapsed = collapse_ctc(seq)
                hyp_tokens = ids_to_pinyin(collapsed, id_to_token, eos_id)
                ref_tokens = sample.reference_pinyin.split() if sample.reference_pinyin else [
                    id_to_token[idx] for idx in sample.token_ids if idx in id_to_token
                ]
                edits, substitutions, deletions, insertions = edit_operation_counts(ref_tokens, hyp_tokens)
                invalid_tokens = [token for token in hyp_tokens if token not in legal_tokens]
                cap_hit = bool(max_frames and sample.frame_count > max_frames)
                total_edits += edits
                total_substitutions += substitutions
                total_deletions += deletions
                total_insertions += insertions
                total_ref += len(ref_tokens)
                total_hyp += len(hyp_tokens)
                invalid_token_count += len(invalid_tokens)
                invalid_sample_count += int(bool(invalid_tokens))
                cap_hit_count += int(cap_hit)
                exact += int(ref_tokens == hyp_tokens)
                short_hyp += int(len(hyp_tokens) < max(1, int(0.5 * len(ref_tokens))))
                if ref_tokens:
                    length_ratios.append(len(hyp_tokens) / len(ref_tokens))
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "reference_pinyin": " ".join(ref_tokens),
                        "prediction_pinyin": " ".join(hyp_tokens),
                        "edits": edits,
                        "substitutions": substitutions,
                        "deletions": deletions,
                        "insertions": insertions,
                        "ref_tokens": len(ref_tokens),
                        "hyp_tokens": len(hyp_tokens),
                        "invalid_pinyin_tokens": " ".join(invalid_tokens),
                        "invalid_pinyin_token_count": len(invalid_tokens),
                        "cap_hit": cap_hit,
                        "per": edits / len(ref_tokens) if ref_tokens else 0.0,
                        "sequence_exact": ref_tokens == hyp_tokens,
                        "decode_mode": decode_mode,
                        "route": route,
                    }
                )
            if progress_every and (batch_idx + 1) % progress_every == 0:
                print(
                    json.dumps(
                        {
                            "event": "eval_progress",
                            "label": progress_label,
                            "batch_idx": batch_idx,
                            "sample_count": len(rows),
                            "per_so_far": total_edits / total_ref if total_ref else None,
                            "decode_mode": decode_mode,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            if max_batches and batch_idx + 1 >= max_batches:
                break
    metrics = {
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_substitutions": total_substitutions,
        "total_deletions": total_deletions,
        "total_insertions": total_insertions,
        "total_ref_tokens": total_ref,
        "total_hyp_tokens": total_hyp,
        "per": total_edits / total_ref if total_ref else None,
        "syllable_accuracy": 1 - (total_edits / total_ref) if total_ref else None,
        "sequence_exact_rate": exact / len(rows) if rows else None,
        "short_hypothesis_rate": short_hyp / len(rows) if rows else None,
        "mean_hyp_ref_length_ratio": statistics.mean(length_ratios) if length_ratios else None,
        "median_hyp_ref_length_ratio": statistics.median(length_ratios) if length_ratios else None,
        "invalid_pinyin_token_count": invalid_token_count,
        "invalid_pinyin_token_rate": invalid_token_count / total_hyp if total_hyp else 0.0,
        "invalid_pinyin_sample_rate": invalid_sample_count / len(rows) if rows else None,
        "cap_hit_count": cap_hit_count,
        "cap_hit_rate": cap_hit_count / len(rows) if rows else None,
        "video_reader_used": sorted(reader_used),
        "ctc_temperature": ctc_temperature,
        "ctc_blank_penalty": ctc_blank_penalty,
        "ctc_pinyin_bonus": ctc_pinyin_bonus,
        "ctc_eos_penalty": ctc_eos_penalty,
        "lm_path": lm_path,
        "lm_weight": lm_weight,
    }
    return metrics, rows


def audit_loader(name: str, loader: DataLoader, max_batches: int) -> dict[str, object]:
    batch_count = 0
    sample_count = 0
    reader_used: set[str] = set()
    length_min: int | None = None
    length_max: int | None = None
    shape_examples: list[list[int]] = []
    sample_ids: list[str] = []
    for batch_idx, batch in enumerate(loader):
        batch_count += 1
        lengths = batch["input_lengths"].detach().cpu().tolist()
        sample_count += len(lengths)
        reader_used.update(str(item) for item in batch.get("video_readers", []))
        if lengths:
            batch_min = min(int(item) for item in lengths)
            batch_max = max(int(item) for item in lengths)
            length_min = batch_min if length_min is None else min(length_min, batch_min)
            length_max = batch_max if length_max is None else max(length_max, batch_max)
        if len(shape_examples) < 3:
            shape_examples.append(list(batch["inputs"].shape))
        for sample in batch["samples"]:
            if len(sample_ids) < 20:
                sample_ids.append(sample.sample_id)
        if max_batches and batch_idx + 1 >= max_batches:
            break
    return {
        "split": name,
        "batch_count": batch_count,
        "sample_count": sample_count,
        "video_reader_used": sorted(reader_used),
        "input_length_min": length_min,
        "input_length_max": length_max,
        "shape_examples": shape_examples,
        "sample_ids": sample_ids,
    }


def build_beam_search(
    model: torch.nn.Module,
    token_list: list[str],
    ctc_weight: float,
    length_bonus: float,
    beam_size: int,
    route: str = "a",
    lm_path: str = "",
    lm_weight: float = 0.0,
):
    add_cnvsrc_to_path(Path(os.environ["CNVSRC_ROOT"]))
    from espnet.nets.batch_beam_search import BatchBeamSearch  # type: ignore
    from espnet.nets.scorers.ctc import CTCPrefixScorer  # type: ignore
    from espnet.nets.scorers.length_bonus import LengthBonus  # type: ignore

    if route == "a" and route_separation_mode(model) == "none":
        scorers = model.scorers()
    else:
        scorers = {
            "decoder": route_decoder(model, route),
            "ctc": CTCPrefixScorer(route_ctc(model, route), model.eos),
        }
    scorers["lm"] = load_pinyin_lm_scorer(lm_path, token_list)
    scorers["length_bonus"] = LengthBonus(len(token_list))
    weights = {
        "decoder": 1.0 - ctc_weight,
        "ctc": ctc_weight,
        "lm": lm_weight if lm_path else 0.0,
        "length_bonus": length_bonus,
    }
    return BatchBeamSearch(
        beam_size=beam_size,
        vocab_size=len(token_list),
        weights=weights,
        scorers=scorers,
        sos=model.odim - 1,
        eos=model.odim - 1,
        token_list=token_list,
        pre_beam_score_key=None if ctc_weight == 1.0 else "decoder",
    )


def write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "reference_pinyin",
        "prediction_pinyin",
        "edits",
        "substitutions",
        "deletions",
        "insertions",
        "ref_tokens",
        "hyp_tokens",
        "invalid_pinyin_tokens",
        "invalid_pinyin_token_count",
        "cap_hit",
        "per",
        "sequence_exact",
        "decode_mode",
        "route",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_loader(
    samples: list[CsvSample],
    args: argparse.Namespace,
    batch_size: int,
    shuffle: bool,
    augment_enabled: bool = False,
) -> DataLoader:
    return DataLoader(
        PinyinDataset(
            samples,
            args.max_frames,
            args.frame_size,
            args.cache_videos,
            args.video_reader,
            AugmentConfig(
                speed_perturb=args.augment_speed_perturb,
                spatial_jitter=args.augment_spatial_jitter,
                horizontal_flip=args.augment_horizontal_flip,
                photometric=args.augment_photometric,
                temporal_mask=args.augment_temporal_mask,
                debug_dir=args.augment_debug_dir,
                debug_samples=args.augment_debug_samples,
            ),
            augment_enabled,
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=args.num_workers,
    )


def batch_loss(
    model: torch.nn.Module,
    batch: dict[str, object],
    device: torch.device,
    route: str = "a",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    inputs = batch["inputs"].to(device)
    lengths = batch["input_lengths"].to(device)
    targets = batch["targets"].to(device)
    return compute_training_loss(model, inputs, lengths, targets, route)


def metric_float(metrics: dict[str, object], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if value is not None else None


def parse_named_csv_specs(specs: list[str] | None) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for spec in specs or []:
        if "=" not in spec:
            raise SystemExit(f"--split-valid-csv must use name=path, got: {spec}")
        name, csv_path = spec.split("=", 1)
        name = name.strip()
        csv_path = csv_path.strip()
        if not name or not csv_path:
            raise SystemExit(f"--split-valid-csv must use non-empty name=path, got: {spec}")
        parsed.append((name, csv_path))
    return parsed


def estimate_updates_per_epoch(
    train_loader: DataLoader,
    paired_train_loader_a: DataLoader | None,
    paired_train_loader_b: DataLoader | None,
    max_train_batches: int,
) -> int:
    if paired_train_loader_a is not None and paired_train_loader_b is not None:
        updates = min(len(paired_train_loader_a), len(paired_train_loader_b))
    else:
        updates = len(train_loader)
    if max_train_batches:
        updates = min(updates, max_train_batches)
    return max(1, updates)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    total_updates: int,
    warmup_ratio: float,
    min_lr_scale: float,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    if scheduler_name == "none":
        return None
    if scheduler_name != "warmup_cosine":
        raise ValueError(f"Unsupported lr scheduler: {scheduler_name}")
    warmup_steps = int(max(0.0, warmup_ratio) * total_updates)
    warmup_steps = min(warmup_steps, max(0, total_updates - 1))
    floor = max(0.0, min_lr_scale)

    def scale(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1.0 / warmup_steps)
        decay_steps = max(1, total_updates - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=scale)


def _arg_lr(value: float | None, fallback: float) -> float:
    return fallback if value is None else value


def c69_layerwise_group_name(param_name: str) -> str:
    if param_name.startswith("frontend."):
        return "encoder_frontend"
    if param_name.startswith("proj_encoder."):
        return "encoder_bottom"
    if not param_name.startswith("encoder."):
        return "head"
    if param_name.startswith(("encoder.frontend.", "encoder.embed.")):
        return "encoder_frontend"
    match = re.match(r"encoder\.encoders\.(\d+)\.", param_name)
    if match:
        layer_index = int(match.group(1))
        if layer_index <= 3:
            return "encoder_bottom"
        if layer_index <= 7:
            return "encoder_middle"
        return "encoder_top"
    return "encoder_top"


def build_optimizer_param_groups(
    model: torch.nn.Module,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    named_params = list(model.named_parameters())
    grouped: dict[str, list[tuple[str, torch.nn.Parameter]]] = {}
    group_lrs: dict[str, float] = {}

    if args.optimizer_profile == "uniform":
        grouped["all"] = named_params
        group_lrs["all"] = args.lr
    elif args.optimizer_profile == "encoder_head":
        grouped["encoder"] = [(name, param) for name, param in named_params if name.startswith("encoder.")]
        grouped["head"] = [(name, param) for name, param in named_params if not name.startswith("encoder.")]
        group_lrs["encoder"] = _arg_lr(args.encoder_lr, args.lr)
        group_lrs["head"] = _arg_lr(args.head_lr, args.lr)
    elif args.optimizer_profile == "c69_layerwise":
        for name, param in named_params:
            grouped.setdefault(c69_layerwise_group_name(name), []).append((name, param))
        bottom_lr = _arg_lr(args.encoder_bottom_lr, args.lr)
        group_lrs["encoder_frontend"] = _arg_lr(args.frontend_lr, bottom_lr)
        group_lrs["encoder_bottom"] = bottom_lr
        group_lrs["encoder_middle"] = _arg_lr(args.encoder_middle_lr, args.lr)
        group_lrs["encoder_top"] = _arg_lr(args.encoder_top_lr, args.lr)
        group_lrs["head"] = _arg_lr(args.head_lr, args.lr)
    else:
        raise ValueError(f"Unsupported optimizer profile: {args.optimizer_profile}")

    param_groups: list[dict[str, object]] = []
    metadata: list[dict[str, object]] = []
    for group_name, pairs in grouped.items():
        pairs = [(name, param) for name, param in pairs if param is not None]
        if not pairs:
            continue
        params = [param for _, param in pairs]
        lr = group_lrs[group_name]
        param_groups.append(
            {
                "params": params,
                "lr": lr,
                "weight_decay": args.weight_decay,
                "name": group_name,
            }
        )
        metadata.append(
            {
                "name": group_name,
                "lr": lr,
                "weight_decay": args.weight_decay,
                "tensor_count": len(params),
                "parameter_count": sum(param.numel() for param in params),
                "trainable_parameter_count": sum(param.numel() for param in params if param.requires_grad),
                "sample_names": [name for name, _ in pairs[:10]],
            }
        )
    return param_groups, metadata


def build_optimizer(
    model: torch.nn.Module,
    args: argparse.Namespace,
) -> tuple[torch.optim.Optimizer, list[dict[str, object]]]:
    param_groups, metadata = build_optimizer_param_groups(model, args)
    if not param_groups:
        raise ValueError("No parameters available for optimizer")
    return torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay), metadata


def optimizer_lr_groups(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    return {
        str(group.get("name", f"group_{index}")): float(group["lr"])
        for index, group in enumerate(optimizer.param_groups)
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.trainable_scope == "route_b_only" and args.route_separation not in {"two_head", "two_tower"}:
        raise SystemExit("--trainable-scope route_b_only requires --route-separation two_head or two_tower")
    if args.ctc_temperature <= 0:
        raise SystemExit("--ctc-temperature must be > 0")

    cnvsrc_root = Path(args.cnvsrc_root).expanduser().resolve()
    os.environ["CNVSRC_ROOT"] = str(cnvsrc_root)
    token_list, id_to_token = load_units(Path(args.units_path).expanduser().resolve())
    eos_id = len(token_list) - 1
    config_path = Path(args.config_path).expanduser().resolve() if args.config_path else None
    model_json_path = Path(args.model_json).expanduser().resolve() if args.model_json else None
    model = build_model(cnvsrc_root, config_path, model_json_path, len(token_list), args.mtlalpha, args.model_impl)
    if args.init_mode == "pretrained":
        if not args.checkpoint_path:
            raise SystemExit("--checkpoint-path required when --init-mode pretrained")
        load_audit = load_matching_checkpoint(model, Path(args.checkpoint_path).expanduser().resolve())
    else:
        load_audit = {
            "init_mode": "random",
            "checkpoint_path": "",
            "checkpoint_sha256": "",
            "source_tensor_count": 0,
            "target_tensor_count": len(model.state_dict()),
            "loaded_tensor_count": 0,
            "missing_tensor_count": len(model.state_dict()),
            "unexpected_tensor_count": 0,
            "shape_mismatch_count": 0,
            "missing_keys_sample": sorted(model.state_dict().keys())[:40],
            "unexpected_keys_sample": [],
            "shape_mismatch_sample": [],
        }
    route_separation_audit = initialize_route_separation(model, args.route_separation)
    route_checkpoint_load_audit: dict[str, object] | None = None
    if args.init_mode == "pretrained" and args.route_separation != "none":
        route_checkpoint_load_audit = load_matching_checkpoint(
            model,
            Path(args.checkpoint_path).expanduser().resolve(),
        )
    (output_dir / "checkpoint_load_audit.json").write_text(
        json.dumps(load_audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if route_checkpoint_load_audit is not None:
        (output_dir / "route_checkpoint_load_audit.json").write_text(
            json.dumps(route_checkpoint_load_audit, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    teacher_model = None
    teacher_load_audit: dict[str, object] | None = None
    if args.distill_weight > 0:
        if not args.distill_checkpoint_path:
            raise SystemExit("--distill-checkpoint-path required when --distill-weight > 0")
        if not args.distill_ctc_weight and not args.distill_decoder_weight:
            raise SystemExit("--distill-weight > 0 requires --distill-ctc-weight or --distill-decoder-weight")
        if args.distill_ctc_weight and getattr(model, "ctc", None) is None:
            raise SystemExit("--distill-ctc-weight requires a CTC-enabled model")
        if args.distill_decoder_weight and getattr(model, "decoder", None) is None:
            raise SystemExit("--distill-decoder-weight requires a decoder-enabled model")
        teacher_model = build_model(cnvsrc_root, config_path, model_json_path, len(token_list), args.mtlalpha, args.model_impl)
        if args.distill_ctc_weight and getattr(teacher_model, "ctc", None) is None:
            raise SystemExit("--distill-ctc-weight requires a CTC-enabled teacher")
        if args.distill_decoder_weight and getattr(teacher_model, "decoder", None) is None:
            raise SystemExit("--distill-decoder-weight requires a decoder-enabled teacher")
        teacher_load_audit = load_matching_checkpoint(
            teacher_model,
            Path(args.distill_checkpoint_path).expanduser().resolve(),
        )
        teacher_model.to(device)
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad = False
        (output_dir / "teacher_checkpoint_load_audit.json").write_text(
            json.dumps(teacher_load_audit, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    refs = read_refs(Path(args.refs_csv).expanduser().resolve()) if args.refs_csv else {}
    data_root = Path(args.data_root).expanduser().resolve()
    train_samples = read_cnvsrc_csv(Path(args.train_csv).expanduser().resolve(), data_root, refs, args.max_train_samples)
    valid_samples = read_cnvsrc_csv(Path(args.valid_csv).expanduser().resolve(), data_root, refs, args.max_valid_samples)
    test_samples = read_cnvsrc_csv(Path(args.test_csv).expanduser().resolve(), data_root, refs, args.max_test_samples)
    paired_train_samples_a = (
        read_cnvsrc_csv(Path(args.paired_train_csv_a).expanduser().resolve(), data_root, refs, args.max_train_samples)
        if args.paired_train_csv_a
        else []
    )
    paired_train_samples_b = (
        read_cnvsrc_csv(Path(args.paired_train_csv_b).expanduser().resolve(), data_root, refs, args.max_train_samples)
        if args.paired_train_csv_b
        else []
    )
    route_b_extra_samples: list[CsvSample] = []
    for route_b_csv in args.route_b_sample_csv:
        route_b_extra_samples.extend(
            read_cnvsrc_csv(Path(route_b_csv).expanduser().resolve(), data_root, refs, 0)
        )
    split_valid_samples_a = (
        read_cnvsrc_csv(Path(args.split_valid_csv_a).expanduser().resolve(), data_root, refs, args.max_valid_samples)
        if args.split_valid_csv_a
        else []
    )
    split_valid_samples_b = (
        read_cnvsrc_csv(Path(args.split_valid_csv_b).expanduser().resolve(), data_root, refs, args.max_valid_samples)
        if args.split_valid_csv_b
        else []
    )
    paired_training = bool(paired_train_samples_a or paired_train_samples_b)
    if paired_training and not (paired_train_samples_a and paired_train_samples_b):
        raise SystemExit("--paired-train-csv-a and --paired-train-csv-b must be provided together")
    split_validation = bool(split_valid_samples_a or split_valid_samples_b)
    if split_validation and not (split_valid_samples_a and split_valid_samples_b):
        raise SystemExit("--split-valid-csv-a and --split-valid-csv-b must be provided together")
    split_valid_sets: list[tuple[str, str, list[CsvSample]]] = []
    if split_valid_samples_a:
        split_valid_sets.append((args.split_a_name, str(args.split_valid_csv_a), split_valid_samples_a))
    if split_valid_samples_b:
        split_valid_sets.append((args.split_b_name, str(args.split_valid_csv_b), split_valid_samples_b))
    for split_name, split_csv in parse_named_csv_specs(args.split_valid_csv_specs):
        split_samples = read_cnvsrc_csv(Path(split_csv).expanduser().resolve(), data_root, refs, args.max_valid_samples)
        split_valid_sets.append((split_name, split_csv, split_samples))
    split_names = [name for name, _, _ in split_valid_sets]
    if len(split_names) != len(set(split_names)):
        raise SystemExit(f"duplicate split validation names: {split_names}")
    split_validation = bool(split_valid_sets)
    route_b_sample_ids = (
        {sample.sample_id for sample in paired_train_samples_b}
        | {sample.sample_id for sample in split_valid_samples_b}
        | {sample.sample_id for sample in route_b_extra_samples}
    )
    valid_eval_batches = args.max_valid_eval_batches or args.max_eval_batches
    test_eval_batches = args.max_test_eval_batches or args.max_eval_batches
    apply_trainable_scope(model, args.trainable_scope, 0 >= args.freeze_encoder_epochs)
    batchnorm_module_count = count_batchnorm_modules(model)
    initial_frozen_batchnorm_count = freeze_batchnorm(model) if args.freeze_batchnorm else 0
    _, optimizer_group_preview = build_optimizer_param_groups(model, args)

    run_manifest = {
        "script": __file__,
        "timestamp_unix": time.time(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cnvsrc_root": str(cnvsrc_root),
        "config_path": str(config_path) if config_path else "",
        "model_json": str(model_json_path) if model_json_path else "",
        "data_root": str(data_root),
        "train_csv": args.train_csv,
        "valid_csv": args.valid_csv,
        "test_csv": args.test_csv,
        "units_path": args.units_path,
            "init_mode": args.init_mode,
            "model_impl": args.model_impl,
            "odim": len(token_list),
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "test_samples": len(test_samples),
        "paired_training": paired_training,
        "paired_train_samples_a": len(paired_train_samples_a),
        "paired_train_samples_b": len(paired_train_samples_b),
        "route_b_sample_csv": args.route_b_sample_csv,
        "route_b_extra_samples": len(route_b_extra_samples),
        "split_validation": split_validation,
        "split_valid_samples_a": len(split_valid_samples_a),
        "split_valid_samples_b": len(split_valid_samples_b),
        "split_valid_sets": [
            {"name": name, "csv": csv_path, "samples": len(samples)}
            for name, csv_path, samples in split_valid_sets
        ],
        "trainable_scope": args.trainable_scope,
        "route_separation": args.route_separation,
        "route_separation_audit": route_separation_audit,
        "route_checkpoint_load": route_checkpoint_load_audit,
        "route_b_sample_ids_count": len(route_b_sample_ids),
        "initial_trainable_parameter_count": trainable_parameter_count(model),
        "batchnorm_module_count": batchnorm_module_count,
        "freeze_batchnorm": args.freeze_batchnorm,
        "initial_frozen_batchnorm_count": initial_frozen_batchnorm_count,
        "optimizer_profile": args.optimizer_profile,
        "optimizer_groups": optimizer_group_preview,
        "distillation_enabled": args.distill_weight > 0,
        "distill_weight": args.distill_weight,
        "distill_temperature": args.distill_temperature,
        "distill_ctc_weight": args.distill_ctc_weight,
        "distill_decoder_weight": args.distill_decoder_weight,
        "distill_split": args.distill_split,
        "distill_checkpoint_path": args.distill_checkpoint_path,
        "teacher_checkpoint_load": teacher_load_audit,
        "video_reader_requested": args.video_reader,
        "augmentation": {
            "speed_perturb": args.augment_speed_perturb,
            "spatial_jitter": args.augment_spatial_jitter,
            "horizontal_flip": args.augment_horizontal_flip,
            "photometric": args.augment_photometric,
            "temporal_mask": args.augment_temporal_mask,
            "debug_dir": args.augment_debug_dir,
            "debug_samples": args.augment_debug_samples,
        },
        "ctc_decode_calibration": {
            "temperature": args.ctc_temperature,
            "blank_penalty": args.ctc_blank_penalty,
            "pinyin_bonus": args.ctc_pinyin_bonus,
            "eos_penalty": args.ctc_eos_penalty,
        },
        "lm_decode": {
            "lm_path": args.lm_path,
            "lm_weight": args.lm_weight,
        },
        "max_valid_eval_batches": valid_eval_batches,
        "max_test_eval_batches": test_eval_batches,
        "args": vars(args),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    train_loader = make_loader(train_samples, args, args.batch_size, True, True)
    valid_loader = make_loader(valid_samples, args, args.eval_batch_size, False, False)
    test_loader = make_loader(test_samples, args, args.eval_batch_size, False, False)
    paired_train_loader_a = make_loader(paired_train_samples_a, args, args.batch_size, True, True) if paired_training else None
    paired_train_loader_b = make_loader(paired_train_samples_b, args, args.batch_size, True, True) if paired_training else None
    split_valid_loaders = [
        (name, make_loader(samples, args, args.eval_batch_size, False, False))
        for name, _, samples in split_valid_sets
    ]

    if args.loader_audit_only:
        audit = {
            "status": "pass",
            "video_reader_requested": args.video_reader,
            "splits": {
                "train": audit_loader("train", train_loader, args.max_eval_batches or 1),
                "valid": audit_loader("valid", valid_loader, args.max_eval_batches or 1),
                "test": audit_loader("test", test_loader, args.max_eval_batches or 1),
            },
        }
        all_readers = sorted(
            {
                reader
                for split in audit["splits"].values()
                for reader in split.get("video_reader_used", [])
            }
        )
        audit["video_reader_used"] = all_readers
        (output_dir / "loader_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
        return

    if args.probe_only:
        frozen_batchnorm_count = apply_training_mode(model, args.trainable_scope, args.freeze_batchnorm)
        loss_split_a = None
        loss_split_b = None
        if args.route_separation in {"two_head", "two_tower"} and paired_training:
            batch_a = next(iter(paired_train_loader_a))
            batch_b = next(iter(paired_train_loader_b))
            reader_used = sorted(
                {str(item) for item in batch_a.get("video_readers", [])}
                | {str(item) for item in batch_b.get("video_readers", [])}
            )
            inputs = batch_a["inputs"].to(device)
            lengths = batch_a["input_lengths"].to(device)
            targets = batch_a["targets"].to(device)
            loss_a, loss_ctc_a, loss_att_a, acc_a = batch_loss(model, batch_a, device, "a")
            loss_b, loss_ctc_b, loss_att_b, acc_b = batch_loss(model, batch_b, device, "b")
            if args.trainable_scope == "route_b_only":
                loss = loss_b
                loss_ctc = loss_ctc_b
                loss_att = loss_att_b
                acc = float(acc_b)
            else:
                loss = (loss_a + loss_b) * 0.5
                loss_ctc = (loss_ctc_a + loss_ctc_b) * 0.5
                loss_att = (loss_att_a + loss_att_b) * 0.5
                acc = (float(acc_a) + float(acc_b)) * 0.5
            loss_split_a = float(loss_a.detach().cpu())
            loss_split_b = float(loss_b.detach().cpu())
            batch = batch_a
        else:
            batch = next(iter(train_loader))
            reader_used = sorted({str(item) for item in batch.get("video_readers", [])})
            inputs = batch["inputs"].to(device)
            lengths = batch["input_lengths"].to(device)
            targets = batch["targets"].to(device)
            loss, loss_ctc, loss_att, acc = compute_training_loss(model, inputs, lengths, targets)
        distill_loss = None
        distill_loss_ctc = None
        distill_loss_decoder = None
        if teacher_model is not None:
            distill_loss, distill_loss_ctc, distill_loss_decoder = distillation_losses(
                model,
                teacher_model,
                batch,
                device,
                args.distill_temperature,
                args.distill_ctc_weight,
                args.distill_decoder_weight,
            )
            loss = loss + args.distill_weight * distill_loss
        loss.backward()
        probe = {
            "status": "pass" if torch.isfinite(loss).item() else "fail",
            "loss": float(loss.detach().cpu()),
            "loss_ctc": float(loss_ctc.detach().cpu()),
            "loss_att": float(loss_att.detach().cpu()),
            "loss_distill": float(distill_loss.detach().cpu()) if distill_loss is not None else None,
            "loss_distill_ctc": float(distill_loss_ctc.detach().cpu()) if distill_loss_ctc is not None else None,
            "loss_distill_decoder": float(distill_loss_decoder.detach().cpu()) if distill_loss_decoder is not None else None,
            "distill_weight": args.distill_weight,
            "decoder_acc": float(acc),
            "trainable_scope": args.trainable_scope,
            "route_separation": args.route_separation,
            "route_b_sample_ids_count": len(route_b_sample_ids),
            "freeze_batchnorm": args.freeze_batchnorm,
            "frozen_batchnorm_count": frozen_batchnorm_count,
            "loss_split_a": loss_split_a,
            "loss_split_b": loss_split_b,
            "trainable_parameter_count": trainable_parameter_count(model),
            "batch_shape": list(inputs.shape),
            "input_lengths": lengths.detach().cpu().tolist(),
            "target_shape": list(targets.shape),
            "video_reader_requested": args.video_reader,
            "video_reader_used": reader_used,
        }
        (output_dir / "probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        (output_dir / "import_probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(probe, indent=2, ensure_ascii=False), flush=True)
        return

    if args.eval_only:
        test_metrics, prediction_rows = evaluate(
            model,
            test_loader,
            device,
            id_to_token,
            token_list,
            eos_id,
            args.decode_mode,
            args.beam_size,
            args.ctc_weight,
            args.length_bonus,
            args.beam_maxlenratio,
            args.beam_minlenratio,
            test_eval_batches,
            args.eval_progress_every,
            "test",
            route_b_sample_ids,
            args.max_frames,
            args.ctc_temperature,
            args.ctc_blank_penalty,
            args.ctc_pinyin_bonus,
            args.ctc_eos_penalty,
            args.lm_path,
            args.lm_weight,
        )
        test_metrics.update(
            {
                "epochs": 0,
                "train_sample_count": len(train_samples),
                "valid_sample_count": len(valid_samples),
                "test_sample_count": len(test_samples),
                "checkpoint_load": load_audit,
                "route_checkpoint_load": route_checkpoint_load_audit,
                "video_reader_requested": args.video_reader,
                "route_separation": args.route_separation,
                "route_b_sample_ids_count": len(route_b_sample_ids),
                "decode_mode": args.decode_mode,
                "beam_size": args.beam_size,
                "ctc_weight": args.ctc_weight,
                "length_bonus": args.length_bonus,
                "beam_maxlenratio": args.beam_maxlenratio,
                "beam_minlenratio": args.beam_minlenratio,
                "ctc_temperature": args.ctc_temperature,
                "ctc_blank_penalty": args.ctc_blank_penalty,
                "ctc_pinyin_bonus": args.ctc_pinyin_bonus,
                "ctc_eos_penalty": args.ctc_eos_penalty,
                "lm_path": args.lm_path,
                "lm_weight": args.lm_weight,
                "max_test_eval_batches": test_eval_batches,
            }
        )
        (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
        print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)
        return

    optimizer, optimizer_group_metadata = build_optimizer(model, args)
    updates_per_epoch = estimate_updates_per_epoch(
        train_loader,
        paired_train_loader_a,
        paired_train_loader_b,
        args.max_train_batches,
    )
    total_updates = max(1, updates_per_epoch * max(1, args.epochs))
    scheduler = build_lr_scheduler(
        optimizer,
        args.lr_scheduler,
        total_updates,
        args.warmup_ratio,
        args.min_lr_scale,
    )
    global_step = 0
    no_improve_evals = 0
    stopped_early = False
    stop_reason = ""
    log_rows: list[dict[str, object]] = []
    log_fieldnames = [
        "epoch",
        "batch_idx",
        "loss",
        "loss_ctc",
        "loss_att",
        "decoder_acc",
        "encoder_trainable",
        "trainable_scope",
        "route_separation",
        "trainable_parameter_count",
        "frozen_batchnorm_count",
        "valid_per",
        "valid_split_a_per",
        "valid_split_b_per",
        "valid_worst_split_per",
        "valid_worst_split_name",
        "valid_split_metrics_json",
        "checkpoint_score",
        "loss_split_a",
        "loss_split_b",
        "loss_distill",
        "loss_distill_ctc",
        "loss_distill_decoder",
        "loss_total_before_distill",
        "lr",
        "lr_groups_json",
        "eval_checkpoint_path",
    ]
    best_valid_per: float | None = None
    best_valid_epoch: int | None = None
    best_checkpoint_score: float | None = None
    best_split_metrics: dict[str, dict[str, object]] | None = None
    best_checkpoint_path = output_dir / "best_valid_checkpoint.pt"
    eval_checkpoint_index: list[dict[str, object]] = []
    for epoch in range(args.epochs):
        apply_trainable_scope(model, args.trainable_scope, epoch >= args.freeze_encoder_epochs)
        frozen_batchnorm_count = apply_training_mode(model, args.trainable_scope, args.freeze_batchnorm)
        train_iter = (
            zip(paired_train_loader_a, paired_train_loader_b)
            if paired_train_loader_a is not None and paired_train_loader_b is not None
            else train_loader
        )
        for batch_idx, batch_item in enumerate(train_iter):
            optimizer.zero_grad(set_to_none=True)
            loss_split_a: float | None = None
            loss_split_b: float | None = None
            loss_distill: float | None = None
            loss_distill_ctc: float | None = None
            loss_distill_decoder: float | None = None
            if paired_training:
                batch_a, batch_b = batch_item
                route_a = "a"
                route_b = "b" if args.route_separation in {"two_head", "two_tower"} else "a"
                loss_a, loss_ctc_a, loss_att_a, acc_a = batch_loss(model, batch_a, device, route_a)
                loss_b, loss_ctc_b, loss_att_b, acc_b = batch_loss(model, batch_b, device, route_b)
                if args.trainable_scope == "route_b_only":
                    loss = loss_b
                    loss_ctc = loss_ctc_b
                    loss_att = loss_att_b
                    acc = float(acc_b)
                else:
                    loss = (loss_a + loss_b) * 0.5
                    loss_ctc = (loss_ctc_a + loss_ctc_b) * 0.5
                    loss_att = (loss_att_a + loss_att_b) * 0.5
                    acc = (float(acc_a) + float(acc_b)) * 0.5
                loss_split_a = float(loss_a.detach().cpu())
                loss_split_b = float(loss_b.detach().cpu())
                distill_batch = batch_a if args.distill_split == "a" else batch_b
            else:
                loss, loss_ctc, loss_att, acc = batch_loss(model, batch_item, device)
                distill_batch = batch_item
            loss_total_before_distill = float(loss.detach().cpu())
            if teacher_model is not None:
                distill_tensor, distill_ctc_tensor, distill_decoder_tensor = distillation_losses(
                    model,
                    teacher_model,
                    distill_batch,
                    device,
                    args.distill_temperature,
                    args.distill_ctc_weight,
                    args.distill_decoder_weight,
                )
                loss_distill = float(distill_tensor.detach().cpu())
                loss_distill_ctc = (
                    float(distill_ctc_tensor.detach().cpu()) if distill_ctc_tensor is not None else None
                )
                loss_distill_decoder = (
                    float(distill_decoder_tensor.detach().cpu()) if distill_decoder_tensor is not None else None
                )
                loss = loss + args.distill_weight * distill_tensor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            current_lr = float(optimizer.param_groups[0]["lr"])
            lr_groups_json = json.dumps(optimizer_lr_groups(optimizer), sort_keys=True)
            global_step += 1
            log_rows.append(
                {
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "loss": float(loss.detach().cpu()),
                    "loss_ctc": float(loss_ctc.detach().cpu()),
                    "loss_att": float(loss_att.detach().cpu()),
                    "decoder_acc": float(acc),
                    "encoder_trainable": epoch >= args.freeze_encoder_epochs,
                    "trainable_scope": args.trainable_scope,
                    "route_separation": args.route_separation,
                    "trainable_parameter_count": trainable_parameter_count(model),
                    "frozen_batchnorm_count": frozen_batchnorm_count,
                    "loss_split_a": loss_split_a,
                    "loss_split_b": loss_split_b,
                    "loss_distill": loss_distill,
                    "loss_distill_ctc": loss_distill_ctc,
                    "loss_distill_decoder": loss_distill_decoder,
                    "loss_total_before_distill": loss_total_before_distill,
                    "lr": current_lr,
                    "lr_groups_json": lr_groups_json,
                }
            )
            if args.max_train_batches and batch_idx + 1 >= args.max_train_batches:
                break
        should_eval = args.eval_every_epochs <= 1 or (epoch + 1) % args.eval_every_epochs == 0 or epoch + 1 == args.epochs
        if should_eval:
            valid_metrics, _ = evaluate(
                model,
                valid_loader,
                device,
                id_to_token,
                token_list,
                eos_id,
                args.decode_mode,
                args.beam_size,
                args.ctc_weight,
                args.length_bonus,
                args.beam_maxlenratio,
                args.beam_minlenratio,
                valid_eval_batches,
                args.eval_progress_every,
                "valid",
                route_b_sample_ids,
                args.max_frames,
                args.ctc_temperature,
                args.ctc_blank_penalty,
                args.ctc_pinyin_bonus,
                args.ctc_eos_penalty,
                args.lm_path,
                args.lm_weight,
            )
            valid_per = valid_metrics["per"]
            log_rows[-1]["valid_per"] = valid_per
            split_a_metrics = None
            split_b_metrics = None
            split_metrics_by_name: dict[str, dict[str, object]] = {}
            valid_split_a_per: float | None = None
            valid_split_b_per: float | None = None
            valid_worst_split_per: float | None = None
            valid_worst_split_name: str | None = None
            if split_valid_loaders:
                for split_name, split_loader in split_valid_loaders:
                    split_metrics, _ = evaluate(
                        model,
                        split_loader,
                        device,
                        id_to_token,
                        token_list,
                        eos_id,
                        args.decode_mode,
                        args.beam_size,
                        args.ctc_weight,
                        args.length_bonus,
                        args.beam_maxlenratio,
                        args.beam_minlenratio,
                        valid_eval_batches,
                        args.eval_progress_every,
                        split_name,
                        route_b_sample_ids,
                        args.max_frames,
                        args.ctc_temperature,
                        args.ctc_blank_penalty,
                        args.ctc_pinyin_bonus,
                        args.ctc_eos_penalty,
                        args.lm_path,
                        args.lm_weight,
                    )
                    split_metrics_by_name[split_name] = split_metrics
                split_a_metrics = split_metrics_by_name.get(args.split_a_name)
                split_b_metrics = split_metrics_by_name.get(args.split_b_name)
                if split_a_metrics is None and len(split_valid_loaders) >= 1:
                    split_a_metrics = split_metrics_by_name[split_valid_loaders[0][0]]
                if split_b_metrics is None and len(split_valid_loaders) >= 2:
                    split_b_metrics = split_metrics_by_name[split_valid_loaders[1][0]]
                split_values = [
                    (name, per)
                    for name, metrics in split_metrics_by_name.items()
                    if (per := metric_float(metrics, "per")) is not None
                ]
                if split_values:
                    valid_worst_split_name, valid_worst_split_per = max(split_values, key=lambda item: item[1])
                valid_split_a_per = metric_float(split_a_metrics, "per") if split_a_metrics else None
                valid_split_b_per = metric_float(split_b_metrics, "per") if split_b_metrics else None
                log_rows[-1]["valid_split_a_per"] = valid_split_a_per
                log_rows[-1]["valid_split_b_per"] = valid_split_b_per
                log_rows[-1]["valid_worst_split_per"] = valid_worst_split_per
                log_rows[-1]["valid_worst_split_name"] = valid_worst_split_name
                log_rows[-1]["valid_split_metrics_json"] = json.dumps(
                    split_metrics_by_name,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            checkpoint_score = valid_worst_split_per if args.best_by_worst_split and valid_worst_split_per is not None else metric_float(valid_metrics, "per")
            log_rows[-1]["checkpoint_score"] = checkpoint_score
            if args.save_eval_checkpoints and checkpoint_score is not None:
                eval_checkpoint_path = output_dir / f"eval_epoch{epoch:03d}_score{float(checkpoint_score):.6f}.pt"
                torch.save(model.state_dict(), eval_checkpoint_path)
                eval_entry = {
                    "epoch": epoch,
                    "checkpoint_score": float(checkpoint_score),
                    "valid_per": metric_float(valid_metrics, "per"),
                    "path": str(eval_checkpoint_path),
                    "optimizer_profile": args.optimizer_profile,
                }
                eval_checkpoint_index.append(eval_entry)
                log_rows[-1]["eval_checkpoint_path"] = str(eval_checkpoint_path)
                (output_dir / "eval_checkpoint_index.json").write_text(
                    json.dumps(eval_checkpoint_index, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            if args.save_best_checkpoint and checkpoint_score is not None:
                if best_checkpoint_score is None or float(checkpoint_score) < best_checkpoint_score:
                    best_checkpoint_score = float(checkpoint_score)
                    best_valid_per = metric_float(valid_metrics, "per")
                    best_valid_epoch = epoch
                    best_split_metrics = split_metrics_by_name if split_metrics_by_name else None
                    torch.save(model.state_dict(), best_checkpoint_path)
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
            elif checkpoint_score is not None:
                if best_checkpoint_score is None or float(checkpoint_score) < best_checkpoint_score:
                    best_checkpoint_score = float(checkpoint_score)
                    best_valid_per = metric_float(valid_metrics, "per")
                    best_valid_epoch = epoch
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "last_train": log_rows[-1],
                        "valid": valid_metrics,
                        "valid_split_a": split_a_metrics,
                        "valid_split_b": split_b_metrics,
                        "valid_splits": split_metrics_by_name,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        else:
            log_rows[-1]["valid_per"] = None
            print(json.dumps({"epoch": epoch, "last_train": log_rows[-1], "valid": None}, ensure_ascii=False), flush=True)

        with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)
        if args.early_stop_patience and should_eval and no_improve_evals >= args.early_stop_patience:
            stopped_early = True
            stop_reason = f"valid checkpoint score did not improve for {no_improve_evals} evals"
            print(
                json.dumps(
                    {
                        "event": "early_stop",
                        "epoch": epoch,
                        "no_improve_evals": no_improve_evals,
                        "best_checkpoint_score": best_checkpoint_score,
                        "reason": stop_reason,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            break

    with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=log_fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)
    (output_dir / "eval_checkpoint_index.json").write_text(
        json.dumps(eval_checkpoint_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.test_best_checkpoint:
        if not best_checkpoint_path.exists():
            raise SystemExit("--test-best-checkpoint requested but no best checkpoint was saved")
        best_state = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(best_state, strict=True)

    test_metrics, prediction_rows = evaluate(
        model,
        test_loader,
        device,
        id_to_token,
        token_list,
        eos_id,
        args.decode_mode,
        args.beam_size,
        args.ctc_weight,
        args.length_bonus,
        args.beam_maxlenratio,
        args.beam_minlenratio,
        test_eval_batches,
        args.eval_progress_every,
        "test",
        route_b_sample_ids,
        args.max_frames,
        args.ctc_temperature,
        args.ctc_blank_penalty,
        args.ctc_pinyin_bonus,
        args.ctc_eos_penalty,
        args.lm_path,
        args.lm_weight,
    )
    test_metrics.update(
        {
            "epochs": args.epochs,
            "train_sample_count": len(train_samples),
            "valid_sample_count": len(valid_samples),
            "test_sample_count": len(test_samples),
            "checkpoint_load": load_audit,
            "route_checkpoint_load": route_checkpoint_load_audit,
            "video_reader_requested": args.video_reader,
            "route_separation": args.route_separation,
            "route_b_sample_ids_count": len(route_b_sample_ids),
            "decode_mode": args.decode_mode,
            "beam_size": args.beam_size,
            "ctc_weight": args.ctc_weight,
            "length_bonus": args.length_bonus,
            "beam_maxlenratio": args.beam_maxlenratio,
            "beam_minlenratio": args.beam_minlenratio,
            "ctc_temperature": args.ctc_temperature,
            "ctc_blank_penalty": args.ctc_blank_penalty,
            "ctc_pinyin_bonus": args.ctc_pinyin_bonus,
            "ctc_eos_penalty": args.ctc_eos_penalty,
            "lm_path": args.lm_path,
            "lm_weight": args.lm_weight,
            "freeze_batchnorm": args.freeze_batchnorm,
            "batchnorm_module_count": batchnorm_module_count,
            "max_valid_eval_batches": valid_eval_batches,
            "max_test_eval_batches": test_eval_batches,
            "best_valid_per": best_valid_per,
            "best_valid_epoch": best_valid_epoch,
            "best_checkpoint_score": best_checkpoint_score,
            "best_checkpoint_selection": "worst_split_per" if args.best_by_worst_split else "valid_per",
            "best_split_metrics": best_split_metrics,
            "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path.exists() else "",
            "tested_best_checkpoint": bool(args.test_best_checkpoint),
            "optimizer_profile": args.optimizer_profile,
            "optimizer_groups": optimizer_group_metadata,
            "eval_checkpoints": eval_checkpoint_index,
            "lr_scheduler": args.lr_scheduler,
            "warmup_ratio": args.warmup_ratio,
            "min_lr_scale": args.min_lr_scale,
            "updates_per_epoch": updates_per_epoch,
            "total_planned_updates": total_updates,
            "total_optimizer_steps": global_step,
            "early_stop_patience": args.early_stop_patience,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
        }
    )
    (output_dir / "metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_predictions(output_dir / "pinyin_predictions.csv", prediction_rows)
    if args.save_checkpoint:
        torch.save(model.state_dict(), output_dir / "cnvsrc_pinyin_checkpoint.pt")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnvsrc-root", required=True)
    parser.add_argument("--config-path")
    parser.add_argument("--model-json")
    parser.add_argument("--model-impl", choices=("cnvsrc_transformer", "autoavsr_conformer"), default="cnvsrc_transformer")
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--units-path", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--valid-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--paired-train-csv-a")
    parser.add_argument("--paired-train-csv-b")
    parser.add_argument("--route-b-sample-csv", action="append", default=[])
    parser.add_argument("--split-valid-csv-a")
    parser.add_argument("--split-valid-csv-b")
    parser.add_argument("--split-valid-csv", dest="split_valid_csv_specs", action="append", default=[])
    parser.add_argument("--split-a-name", default="split_a")
    parser.add_argument("--split-b-name", default="split_b")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--refs-csv")
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--init-mode", choices=("pretrained", "random"), default="pretrained")
    parser.add_argument("--mtlalpha", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--optimizer-profile", choices=("uniform", "encoder_head", "c69_layerwise"), default="uniform")
    parser.add_argument("--encoder-lr", type=float)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--frontend-lr", type=float)
    parser.add_argument("--encoder-bottom-lr", type=float)
    parser.add_argument("--encoder-middle-lr", type=float)
    parser.add_argument("--encoder-top-lr", type=float)
    parser.add_argument("--lr-scheduler", choices=("none", "warmup_cosine"), default="none")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--min-lr-scale", type=float, default=0.0)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=1)
    parser.add_argument(
        "--trainable-scope",
        choices=("all", "decoder_ctc_only", "output_layers_only", "top2_ctc_only", "route_b_only"),
        default="all",
    )
    parser.add_argument("--freeze-batchnorm", action="store_true")
    parser.add_argument("--route-separation", choices=("none", "two_head", "two_tower"), default="none")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-valid-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--max-valid-eval-batches", type=int, default=0)
    parser.add_argument("--max-test-eval-batches", type=int, default=0)
    parser.add_argument("--eval-progress-every", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--frame-size", type=int, default=88)
    parser.add_argument("--video-reader", choices=("auto", "opencv", "torchvision"), default="opencv")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-videos", action="store_true")
    parser.add_argument("--augment-speed-perturb", action="store_true")
    parser.add_argument("--augment-spatial-jitter", type=int, default=0)
    parser.add_argument("--augment-horizontal-flip", action="store_true")
    parser.add_argument("--augment-photometric", type=float, default=0.0)
    parser.add_argument("--augment-temporal-mask", type=int, default=0)
    parser.add_argument("--augment-debug-dir", default="")
    parser.add_argument("--augment-debug-samples", type=int, default=0)
    parser.add_argument("--loader-audit-only", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-every-epochs", type=int, default=1)
    parser.add_argument("--decode-mode", choices=("ctc_greedy", "beam"), default="ctc_greedy")
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--length-bonus", type=float, default=0.0)
    parser.add_argument("--beam-maxlenratio", type=float, default=0.0)
    parser.add_argument("--beam-minlenratio", type=float, default=0.0)
    parser.add_argument("--ctc-temperature", type=float, default=1.0)
    parser.add_argument("--ctc-blank-penalty", type=float, default=0.0)
    parser.add_argument("--ctc-pinyin-bonus", type=float, default=0.0)
    parser.add_argument("--ctc-eos-penalty", type=float, default=0.0)
    parser.add_argument("--lm-path", default="")
    parser.add_argument("--lm-weight", type=float, default=0.0)
    parser.add_argument("--best-by-worst-split", action="store_true")
    parser.add_argument("--distill-checkpoint-path")
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument("--distill-ctc-weight", type=float, default=1.0)
    parser.add_argument("--distill-decoder-weight", type=float, default=0.0)
    parser.add_argument("--distill-split", choices=("a", "b"), default="a")
    parser.add_argument("--distill-on-split-a", dest="distill_split", action="store_const", const="a")
    parser.add_argument("--distill-on-split-b", dest="distill_split", action="store_const", const="b")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--save-best-checkpoint", action="store_true")
    parser.add_argument("--save-eval-checkpoints", action="store_true")
    parser.add_argument("--test-best-checkpoint", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
