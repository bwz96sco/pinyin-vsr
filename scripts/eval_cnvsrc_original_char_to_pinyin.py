#!/usr/bin/env python3
"""Audit original CNVSRC character model on Chinese-LiPS clips.

Modes:
- label: compare manifest pinyin labels against pypinyin conversion from Hanzi.
- decode: run original CNVSRC checkpoint/head, then score predicted Hanzi as pinyin.
- preprocess: inspect video readability, frame stats, crop differences, and T/U ratios.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PINYIN_RE = re.compile(r"^[a-z]+$")
torch = None
torchvision = None


@dataclass
class ManifestSample:
    sample_id: str
    split: str
    video_path: str
    hanzi_text: str
    pinyin_tokens: list[str]
    frame_count: int | None
    status: str


def require_torch():
    global torch, torchvision  # noqa: PLW0603
    if torch is None or torchvision is None:
        try:
            import torch as torch_mod  # type: ignore
            import torchvision as torchvision_mod  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise SystemExit("torch and torchvision required for decode/preprocess modes.") from exc
        torch = torch_mod
        torchvision = torchvision_mod
    return torch, torchvision


def build_video_pipeline():
    torch_mod, torchvision_mod = require_torch()

    class FunctionalModule(torch_mod.nn.Module):
        def __init__(self, functional):
            super().__init__()
            self.functional = functional

        def forward(self, input):  # noqa: ANN001
            return self.functional(input)

    return torch_mod.nn.Sequential(
        FunctionalModule(lambda x: x / 255.0),
        torchvision_mod.transforms.CenterCrop(88),
        torchvision_mod.transforms.Grayscale(),
        torchvision_mod.transforms.Normalize(0.421, 0.165),
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024 * 8) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_cnvsrc_to_path(cnvsrc_root: Path) -> None:
    root = str(cnvsrc_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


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
        raise SystemExit("PyYAML required. Run with uv --with pyyaml.") from exc
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def import_pypinyin():
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with uv --with pypinyin.") from exc
    return Style, lazy_pinyin


def cjk_only(text: str) -> str:
    return "".join(CJK_RE.findall(text or ""))


def hanzi_to_pinyin(text: str) -> tuple[list[str], list[str]]:
    Style, lazy_pinyin = import_pypinyin()
    chars = list(cjk_only(text))
    tokens = lazy_pinyin(chars, style=Style.NORMAL, strict=False, errors=lambda item: [item])
    normalized = [token.lower().replace("u:", "v").replace("ü", "v") for token in tokens if token]
    unknown = [token for token in normalized if not PINYIN_RE.match(token)]
    return normalized, unknown


def edit_counts(ref: list[str], hyp: list[str]) -> dict[str, int]:
    n = len(ref)
    m = len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                candidates = [(dp[i - 1][j - 1], "ok")]
            else:
                candidates = [(dp[i - 1][j - 1] + 1, "sub")]
            candidates.extend(
                [
                    (dp[i - 1][j] + 1, "del"),
                    (dp[i][j - 1] + 1, "ins"),
                ]
            )
            value, op = min(candidates, key=lambda item: item[0])
            dp[i][j] = value
            back[i][j] = op
    i = n
    j = m
    counts = {"edits": dp[n][m], "substitutions": 0, "deletions": 0, "insertions": 0}
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "ok":
            i -= 1
            j -= 1
        elif op == "sub":
            counts["substitutions"] += 1
            i -= 1
            j -= 1
        elif op == "del":
            counts["deletions"] += 1
            i -= 1
        elif op == "ins":
            counts["insertions"] += 1
            j -= 1
        else:
            break
    return counts


def read_manifest(path: Path) -> list[ManifestSample]:
    rows: list[ManifestSample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame_count_text = row.get("frame_count") or ""
            rows.append(
                ManifestSample(
                    sample_id=row["sample_id"],
                    split=row["split"],
                    video_path=row.get("extracted_video_path") or row.get("video_path") or "",
                    hanzi_text=row.get("hanzi_text") or row.get("text") or "",
                    pinyin_tokens=(row.get("pinyin_tokens") or row.get("reference_pinyin") or "").split(),
                    frame_count=int(frame_count_text) if frame_count_text.isdigit() else None,
                    status=row.get("status") or "unknown",
                )
            )
    return rows


def select_samples(
    samples: list[ManifestSample],
    splits: list[str],
    limit_per_split: int,
    max_total_samples: int,
    include_id_contains: list[str],
) -> list[ManifestSample]:
    selected: list[ManifestSample] = []
    seen: set[str] = set()
    for split in splits:
        count = 0
        for sample in samples:
            if sample.split != split or sample.status != "ok":
                continue
            selected.append(sample)
            seen.add(sample.sample_id)
            count += 1
            if limit_per_split and count >= limit_per_split:
                break
            if not limit_per_split and max_total_samples and len(selected) >= max_total_samples:
                break
        if max_total_samples and len(selected) >= max_total_samples:
            break
    for needle in include_id_contains:
        if not needle:
            continue
        for sample in samples:
            if sample.status == "ok" and needle in sample.sample_id and sample.sample_id not in seen:
                selected.append(sample)
                seen.add(sample.sample_id)
    if max_total_samples and not include_id_contains:
        selected = selected[:max_total_samples]
    return selected


def load_video_frames(path: Path, reader: str) -> tuple[torch.Tensor, dict[str, object], str]:
    torch_mod, torchvision_mod = require_torch()
    if reader in {"auto", "torchvision"}:
        try:
            video, _, info = torchvision_mod.io.read_video(str(path), pts_unit="sec")
            if video.numel() == 0:
                raise ValueError("read_video returned empty tensor")
            return video, dict(info), "torchvision"
        except Exception:
            if reader == "torchvision":
                raise
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("OpenCV reader fallback requires cv2 and numpy.") from exc
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No frames read from {path}")
    video = torch_mod.from_numpy(np.stack(frames, axis=0))
    return video, {"video_fps": fps}, "opencv"


def load_video_original(path: Path, device: torch.device, reader: str) -> tuple[torch.Tensor, str]:
    video, _, used_reader = load_video_frames(path, reader)
    if video.numel() == 0:
        raise ValueError(f"No frames read from {path}")
    video = video.permute(0, 3, 1, 2).contiguous().to(device)
    return build_video_pipeline().to(device)(video), used_reader


def current_opencv_first_frame(path: Path) -> torch.Tensor | None:
    torch_mod, _ = require_torch()
    try:
        import cv2  # type: ignore
    except Exception:
        return None
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    crop = min(h, w)
    top = max((h - crop) // 2, 0)
    left = max((w - crop) // 2, 0)
    gray = gray[top : top + crop, left : left + crop]
    if gray.shape != (88, 88):
        gray = cv2.resize(gray, (88, 88), interpolation=cv2.INTER_AREA)
    return torch_mod.from_numpy(gray).float().div(255.0).sub(0.421).div(0.165).unsqueeze(0)


def normalize_state_dict(raw: object) -> dict[str, torch.Tensor]:
    torch_mod, _ = require_torch()
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(raw)}")
    state: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if torch_mod.is_tensor(value):
            state[key[6:] if key.startswith("model.") else key] = value
    return state


def load_original_model(
    cnvsrc_root: Path,
    config_path: Path,
    checkpoint_path: Path,
    device: torch.device,
    strict_load: bool = True,
):
    torch_mod, _ = require_torch()
    add_cnvsrc_to_path(cnvsrc_root)
    from datamodule.transforms import TextTransform  # type: ignore
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # type: ignore

    text_transform = TextTransform()
    cfg = load_yaml(config_path)
    model = E2E(len(text_transform.token_list), to_namespace(cfg["model"]["visual_backbone"])).to(device)
    raw = torch_mod.load(checkpoint_path, map_location=device)
    state = normalize_state_dict(raw)
    incompatible = model.load_state_dict(state, strict=strict_load)
    audit = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "token_count": len(text_transform.token_list),
        "state_tensors": len(state),
        "strict_load": strict_load,
        "strict_load_missing": list(incompatible.missing_keys),
        "strict_load_unexpected": list(incompatible.unexpected_keys),
    }
    model.eval()
    return model, text_transform, audit


def build_beam_search(model: torch.nn.Module, token_list: list[str], ctc_weight: float, beam_size: int):
    from espnet.nets.batch_beam_search import BatchBeamSearch  # type: ignore
    from espnet.nets.scorers.length_bonus import LengthBonus  # type: ignore

    scorers = model.scorers()
    scorers["lm"] = None
    scorers["length_bonus"] = LengthBonus(len(token_list))
    weights = {
        "decoder": 1.0 - ctc_weight,
        "ctc": ctc_weight,
        "lm": 0.0,
        "length_bonus": 0.0,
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


def decode_with_beam(enc_feat: torch.Tensor, beam_search, token_list: list[str]) -> str:  # noqa: ANN001
    from espnet.asr.asr_utils import add_results_to_json  # type: ignore

    nbest = beam_search(enc_feat)
    nbest_hyps = [hyp.asdict() for hyp in nbest[: min(len(nbest), 1)]]
    return add_results_to_json(nbest_hyps, token_list).replace("▁", " ").strip().replace("<eos>", "")


def collapse_ctc(ids: Iterable[int], blank_id: int = 0) -> list[int]:
    out: list[int] = []
    last = None
    for idx in ids:
        if idx != blank_id and idx != last:
            out.append(int(idx))
        last = idx
    return out


def decode_with_ctc(model: torch.nn.Module, enc_feat: torch.Tensor, text_transform) -> str:  # noqa: ANN001
    seq = model.ctc.argmax(enc_feat.unsqueeze(0)).squeeze(0).detach().cpu().tolist()
    ids = [idx for idx in collapse_ctc(seq) if idx != model.odim - 1]
    return text_transform.post_process(ids).strip()


def aggregate_prediction_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    total_char_edits = sum(int(row["char_edits"]) for row in rows)
    total_ref_chars = sum(int(row["ref_chars"]) for row in rows)
    total_pinyin_edits = sum(int(row["pinyin_edits"]) for row in rows)
    total_ref_pinyin = sum(int(row["ref_pinyin_tokens"]) for row in rows)
    exact_chars = sum(1 for row in rows if row["char_sequence_exact"] in (True, "True", "true"))
    exact_pinyin = sum(1 for row in rows if row["pinyin_sequence_exact"] in (True, "True", "true"))
    short_hyp = sum(1 for row in rows if row["short_pinyin_hypothesis"] in (True, "True", "true"))
    return {
        "sample_count": len(rows),
        "char_edits": total_char_edits,
        "ref_chars": total_ref_chars,
        "char_cer": total_char_edits / total_ref_chars if total_ref_chars else None,
        "pinyin_edits": total_pinyin_edits,
        "ref_pinyin_tokens": total_ref_pinyin,
        "pinyin_per": total_pinyin_edits / total_ref_pinyin if total_ref_pinyin else None,
        "char_sequence_exact_rate": exact_chars / len(rows) if rows else None,
        "pinyin_sequence_exact_rate": exact_pinyin / len(rows) if rows else None,
        "short_pinyin_hypothesis_rate": short_hyp / len(rows) if rows else None,
        "avg_hyp_ref_pinyin_length_ratio": (
            sum(float(row["hyp_ref_pinyin_length_ratio"]) for row in rows) / len(rows) if rows else None
        ),
    }


def read_comparison_predictions(path: Path | None) -> dict[str, tuple[int, int]]:
    if path is None or not path.exists():
        return {}
    out: dict[str, tuple[int, int]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                out[row["sample_id"]] = (int(row["edits"]), int(row["ref_tokens"]))
            except Exception:
                continue
    return out


def run_label(args: argparse.Namespace, samples: list[ManifestSample]) -> int:
    selected = select_samples(samples, args.splits, args.limit_per_split, args.max_total_samples, args.include_id_contains)
    rows: list[dict[str, object]] = []
    total_edits = 0
    total_ref = 0
    unknown_tokens: list[str] = []
    for sample in selected:
        derived, unknown = hanzi_to_pinyin(sample.hanzi_text)
        counts = edit_counts(sample.pinyin_tokens, derived)
        total_edits += counts["edits"]
        total_ref += len(sample.pinyin_tokens)
        unknown_tokens.extend(unknown)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "split": sample.split,
                "manifest_pinyin": " ".join(sample.pinyin_tokens),
                "derived_pinyin": " ".join(derived),
                "edits": counts["edits"],
                "ref_tokens": len(sample.pinyin_tokens),
                "per": counts["edits"] / len(sample.pinyin_tokens) if sample.pinyin_tokens else 0.0,
                "unknown_tokens": " ".join(unknown),
            }
        )
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    with (out_dir / "label_sanity.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["sample_id"])
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "mode": "label",
        "sample_count": len(rows),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref,
        "label_per": total_edits / total_ref if total_ref else None,
        "unknown_token_count": len(unknown_tokens),
        "unknown_tokens_sample": unknown_tokens[:40],
        "verdict": "pass" if total_ref > 0 and total_edits / total_ref <= args.label_per_gate and not unknown_tokens else "fail",
        "label_per_gate": args.label_per_gate,
    }
    write_json(out_dir / "label_sanity.json", metrics)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return 0 if metrics["verdict"] == "pass" else 2


def run_decode(args: argparse.Namespace, samples: list[ManifestSample]) -> int:
    torch_mod, torchvision_mod = require_torch()
    selected = select_samples(samples, args.splits, args.limit_per_split, args.max_total_samples, args.include_id_contains)
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    device = torch_mod.device(args.device if args.device else ("cuda" if torch_mod.cuda.is_available() else "cpu"))
    cnvsrc_root = Path(args.cnvsrc_root).expanduser().resolve()
    model, text_transform, load_audit = load_original_model(
        cnvsrc_root,
        Path(args.config_path).expanduser().resolve(),
        Path(args.checkpoint_path).expanduser().resolve(),
        device,
        strict_load=not args.allow_partial_checkpoint,
    )
    write_json(out_dir / "checkpoint_load_audit.json", load_audit)
    token_list = text_transform.token_list
    beam_search = None
    if args.decode_mode == "beam":
        beam_search = build_beam_search(model, token_list, args.ctc_weight, args.beam_size)
    comparison = read_comparison_predictions(Path(args.comparison_predictions) if args.comparison_predictions else None)

    rows: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    started = time.time()
    for index, sample in enumerate(selected, start=1):
        try:
            video, used_reader = load_video_original(Path(sample.video_path), device, args.video_reader)
            with torch_mod.no_grad():
                enc_feat, _ = model.encoder(video.unsqueeze(0), None)
                enc_feat = enc_feat.squeeze(0)
                if args.decode_mode == "beam":
                    assert beam_search is not None
                    pred_text = decode_with_beam(enc_feat, beam_search, token_list)
                else:
                    pred_text = decode_with_ctc(model, enc_feat, text_transform)
            ref_chars = list(cjk_only(sample.hanzi_text))
            hyp_chars = list(cjk_only(pred_text))
            ref_pinyin, ref_unknown = hanzi_to_pinyin(sample.hanzi_text)
            hyp_pinyin, hyp_unknown = hanzi_to_pinyin(pred_text)
            char_counts = edit_counts(ref_chars, hyp_chars)
            pinyin_counts = edit_counts(ref_pinyin, hyp_pinyin)
            comp_edits, comp_ref = comparison.get(sample.sample_id, (0, 0))
            row = {
                "sample_id": sample.sample_id,
                "split": sample.split,
                "video_path": sample.video_path,
                "ref_text": cjk_only(sample.hanzi_text),
                "pred_text": cjk_only(pred_text),
                "raw_pred_text": pred_text,
                "reference_pinyin": " ".join(ref_pinyin),
                "prediction_pinyin": " ".join(hyp_pinyin),
                "ref_chars": len(ref_chars),
                "hyp_chars": len(hyp_chars),
                "char_edits": char_counts["edits"],
                "char_substitutions": char_counts["substitutions"],
                "char_deletions": char_counts["deletions"],
                "char_insertions": char_counts["insertions"],
                "char_cer": char_counts["edits"] / len(ref_chars) if ref_chars else 0.0,
                "char_sequence_exact": ref_chars == hyp_chars,
                "ref_pinyin_tokens": len(ref_pinyin),
                "hyp_pinyin_tokens": len(hyp_pinyin),
                "pinyin_edits": pinyin_counts["edits"],
                "pinyin_substitutions": pinyin_counts["substitutions"],
                "pinyin_deletions": pinyin_counts["deletions"],
                "pinyin_insertions": pinyin_counts["insertions"],
                "pinyin_per": pinyin_counts["edits"] / len(ref_pinyin) if ref_pinyin else 0.0,
                "pinyin_sequence_exact": ref_pinyin == hyp_pinyin,
                "short_pinyin_hypothesis": len(hyp_pinyin) < max(1, int(0.5 * len(ref_pinyin))),
                "hyp_ref_pinyin_length_ratio": len(hyp_pinyin) / len(ref_pinyin) if ref_pinyin else 0.0,
                "input_frames": int(video.shape[0]),
                "encoder_frames": int(enc_feat.shape[0]),
                "t_encoder_over_u_pinyin": int(enc_feat.shape[0]) / len(ref_pinyin) if ref_pinyin else None,
                "video_reader": used_reader,
                "ref_unknown_pinyin": " ".join(ref_unknown),
                "hyp_unknown_pinyin": " ".join(hyp_unknown),
                "comparison_current_pinyin_edits": comp_edits,
                "comparison_current_pinyin_ref_tokens": comp_ref,
            }
            rows.append(row)
            if index % args.progress_every == 0:
                partial = aggregate_prediction_rows(rows)
                print(json.dumps({"progress": f"{index}/{len(selected)}", **partial}, ensure_ascii=False), flush=True)
        except Exception as exc:  # noqa: BLE001
            errors.append({"sample_id": sample.sample_id, "split": sample.split, "error": repr(exc)})
            print(json.dumps({"error_sample": sample.sample_id, "error": repr(exc)}, ensure_ascii=False), flush=True)
            if args.fail_fast:
                raise

    fieldnames = list(rows[0].keys()) if rows else ["sample_id"]
    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    write_json(out_dir / "predictions.json", rows)
    metrics = aggregate_prediction_rows(rows)
    split_metrics = {
        split: aggregate_prediction_rows([row for row in rows if row["split"] == split]) for split in sorted({r["split"] for r in rows})
    }
    comparison_matches = [row for row in rows if int(row["comparison_current_pinyin_ref_tokens"]) > 0]
    comp_edits = sum(int(row["comparison_current_pinyin_edits"]) for row in comparison_matches)
    comp_ref = sum(int(row["comparison_current_pinyin_ref_tokens"]) for row in comparison_matches)
    metrics.update(
        {
            "mode": "decode",
            "decode_mode": args.decode_mode,
            "video_reader_requested": args.video_reader,
            "video_reader_used": sorted({str(row["video_reader"]) for row in rows}),
            "beam_size": args.beam_size,
            "ctc_weight": args.ctc_weight,
            "elapsed_seconds": time.time() - started,
            "requested_sample_count": len(selected),
            "error_count": len(errors),
            "errors": errors[:40],
            "checkpoint_load": load_audit,
            "split_metrics": split_metrics,
            "comparison_current_pinyin_same_ids": {
                "sample_count": len(comparison_matches),
                "edits": comp_edits,
                "ref_tokens": comp_ref,
                "per": comp_edits / comp_ref if comp_ref else None,
            },
        }
    )
    write_json(out_dir / "metrics.json", metrics)
    write_json(
        out_dir / "run_manifest.json",
        {
            "script": __file__,
            "timestamp_unix": time.time(),
            "args": vars(args),
            "selected_sample_count": len(selected),
            "device": str(device),
            "torch_version": torch_mod.__version__,
            "torchvision_version": torchvision_mod.__version__,
        },
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return 0 if rows and not errors else 2


def summarize_values(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "max": None, "mean": None}
    return {"min": min(values), "max": max(values), "mean": sum(values) / len(values)}


def run_preprocess(args: argparse.Namespace, samples: list[ManifestSample]) -> int:
    torch_mod, torchvision_mod = require_torch()
    selected = select_samples(samples, args.splits, args.limit_per_split, args.max_total_samples, args.include_id_contains)
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    rows: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    for sample in selected:
        try:
            path = Path(sample.video_path)
            raw, info, used_reader = load_video_frames(path, args.video_reader)
            if raw.numel() == 0:
                raise ValueError("read_video returned empty tensor")
            video = raw.permute(0, 3, 1, 2).contiguous()
            original_first = build_video_pipeline()(video[:1]).cpu()
            current_first = current_opencv_first_frame(path)
            frame_gray = raw.float().mean(dim=3)
            frame_means = frame_gray.mean(dim=(1, 2)).tolist()
            diff_mean_abs = None
            if current_first is not None:
                diff_mean_abs = float(torch_mod.mean(torch_mod.abs(original_first - current_first.unsqueeze(0))).item())
            pinyin_len = len(sample.pinyin_tokens)
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "split": sample.split,
                    "video_path": sample.video_path,
                    "manifest_frame_count": sample.frame_count or "",
                    "read_frames": int(raw.shape[0]),
                    "height": int(raw.shape[1]),
                    "width": int(raw.shape[2]),
                    "fps": float(info.get("video_fps", 0.0) or 0.0),
                    "video_reader": used_reader,
                    "ref_pinyin_tokens": pinyin_len,
                    "frames_per_pinyin_token": int(raw.shape[0]) / pinyin_len if pinyin_len else None,
                    "raw_mean_min": min(frame_means),
                    "raw_mean_max": max(frame_means),
                    "raw_mean_avg": sum(frame_means) / len(frame_means),
                    "dark_frame_rate": sum(1 for value in frame_means if value < args.dark_frame_mean) / len(frame_means),
                    "original_pipeline_first_frame_mean": float(original_first.mean().item()),
                    "original_pipeline_first_frame_std": float(original_first.std().item()),
                    "opencv_vs_original_first_frame_mean_abs_diff": diff_mean_abs,
                    "is_kj_cluster": "102_24_M_KJ" in sample.sample_id,
                }
            )
        except Exception as exc:  # noqa: BLE001
            errors.append({"sample_id": sample.sample_id, "split": sample.split, "error": repr(exc)})
            if args.fail_fast:
                raise
    fieldnames = list(rows[0].keys()) if rows else ["sample_id"]
    with (out_dir / "preprocess_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "mode": "preprocess",
        "sample_count": len(rows),
        "error_count": len(errors),
        "errors": errors[:40],
        "read_frames": summarize_values([float(row["read_frames"]) for row in rows]),
        "frames_per_pinyin_token": summarize_values(
            [float(row["frames_per_pinyin_token"]) for row in rows if row["frames_per_pinyin_token"] is not None]
        ),
        "dark_frame_rate": summarize_values([float(row["dark_frame_rate"]) for row in rows]),
        "opencv_vs_original_first_frame_mean_abs_diff": summarize_values(
            [
                float(row["opencv_vs_original_first_frame_mean_abs_diff"])
                for row in rows
                if row["opencv_vs_original_first_frame_mean_abs_diff"] is not None
            ]
        ),
        "kj_cluster_count": sum(1 for row in rows if row["is_kj_cluster"]),
        "verdict": "pass"
        if rows
        and not errors
        and max(float(row["dark_frame_rate"]) for row in rows) <= args.max_dark_frame_rate
        and min(float(row["frames_per_pinyin_token"]) for row in rows if row["frames_per_pinyin_token"] is not None)
        >= args.min_frames_per_pinyin_token
        else "review",
        "gates": {
            "max_dark_frame_rate": args.max_dark_frame_rate,
            "min_frames_per_pinyin_token": args.min_frames_per_pinyin_token,
        },
    }
    write_json(out_dir / "preprocess_audit.json", metrics)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return 0 if metrics["verdict"] == "pass" else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("label", "decode", "preprocess"))
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--max-total-samples", type=int, default=0)
    parser.add_argument("--include-id-contains", nargs="*", default=[])
    parser.add_argument("--label-per-gate", type=float, default=0.001)
    parser.add_argument("--cnvsrc-root")
    parser.add_argument("--config-path")
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--allow-partial-checkpoint", action="store_true")
    parser.add_argument("--comparison-predictions")
    parser.add_argument("--device", default="")
    parser.add_argument("--decode-mode", choices=("beam", "ctc_greedy"), default="beam")
    parser.add_argument("--video-reader", choices=("auto", "torchvision", "opencv"), default="auto")
    parser.add_argument("--beam-size", type=int, default=40)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--dark-frame-mean", type=float, default=5.0)
    parser.add_argument("--max-dark-frame-rate", type=float, default=0.25)
    parser.add_argument("--min-frames-per-pinyin-token", type=float, default=2.0)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.mode == "decode":
        missing = [name for name in ("cnvsrc_root", "config_path", "checkpoint_path") if not getattr(args, name)]
        if missing:
            raise SystemExit(f"decode mode requires: {', '.join('--' + name.replace('_', '-') for name in missing)}")
    return args


def main() -> int:
    args = parse_args()
    samples = read_manifest(Path(args.manifest_csv).expanduser().resolve())
    if args.mode == "label":
        return run_label(args, samples)
    if args.mode == "decode":
        return run_decode(args, samples)
    if args.mode == "preprocess":
        return run_preprocess(args, samples)
    raise AssertionError(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
