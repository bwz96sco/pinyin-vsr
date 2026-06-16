#!/usr/bin/env python3
"""R11/R12/R21/R31 LLM correction runner for capped pinyin-VSR campaign."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

import r10_char_baseline as base


def import_pypinyin():
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("pypinyin required. Run with: uv run --with pypinyin python scripts/llm_correction.py ...") from exc
    return Style, lazy_pinyin


def text_to_toneless_pinyin(text: str) -> list[str]:
    Style, lazy_pinyin = import_pypinyin()
    chars = base.cjk_only(text)
    syllables = lazy_pinyin(list(chars), style=Style.NORMAL, strict=False, errors=lambda item: [item])
    return [item.lower().replace("ü", "v").replace("u:", "v") for item in syllables]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    base.ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: Iterable[object]) -> None:
    base.ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def snapshot_environment() -> dict[str, object]:
    return {
        "timestamp_unix": time.time(),
        "host": socket.gethostname(),
        "user": os.environ.get("USER"),
        "cwd": os.getcwd(),
        "python": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "api_url_present": bool(os.environ.get("OPENAI_COMPATIBLE_API_URL")),
        "api_key_present": bool(os.environ.get("OPENAI_COMPATIBLE_API_KEY")),
        "model_present": bool(os.environ.get("OPENAI_COMPATIBLE_MODEL")),
    }


def filter_split(rows: list[dict[str, str]], split: str, limit: int | None) -> list[dict[str, str]]:
    out = rows if split == "all" else [row for row in rows if row.get("split") == split]
    return out[:limit] if limit is not None else out


def pinyin_by_id(path: Path, split: str, limit_ids: set[str]) -> dict[str, str]:
    rows = filter_split(read_csv(path), split, None)
    return {row["id"]: row["prediction_pinyin"] for row in rows if row["id"] in limit_ids}


def load_input_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    if args.mode in {"char_only_cleanup", "char_derived_pinyin_cleanup"}:
        char_rows = filter_split(read_csv(args.char_predictions), args.split, args.limit)
        rows: list[dict[str, object]] = []
        for row in char_rows:
            prediction = row["prediction"]
            pinyin = " ".join(text_to_toneless_pinyin(prediction)) if args.mode == "char_derived_pinyin_cleanup" else ""
            rows.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "reference": row["reference"],
                    "char_prediction": prediction,
                    "pinyin_prediction": pinyin,
                }
            )
        return rows

    if args.mode in {"true_pinyin_cleanup", "shuffled_pinyin_cleanup"}:
        char_rows = filter_split(read_csv(args.char_predictions), args.split, args.limit)
        ids = {row["id"] for row in char_rows}
        pinyin_map = pinyin_by_id(args.pinyin_predictions, args.split, ids)
        pinyin_values = [pinyin_map.get(row["id"], "") for row in char_rows]
        if args.mode == "shuffled_pinyin_cleanup":
            rng = random.Random(args.shuffle_seed)
            rng.shuffle(pinyin_values)
        rows = []
        for row, pinyin in zip(char_rows, pinyin_values):
            rows.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "reference": row["reference"],
                    "char_prediction": row["prediction"],
                    "pinyin_prediction": pinyin,
                }
            )
        return rows
    raise ValueError(args.mode)


def build_messages(mode: str, row: dict[str, object]) -> list[dict[str, str]]:
    system = (
        "You correct Mandarin visual speech recognition output. "
        "Use only provided hypothesis and optional pinyin. "
        "If uncertain, keep the original. Return JSON only: {\"corrected\":\"...\"}. "
        "Do not include markdown, explanations, or extra keys."
    )
    parts = [
        f"Mode: {mode}",
        f"Character hypothesis: {row['char_prediction']}",
    ]
    if row.get("pinyin_prediction"):
        parts.append(f"Toneless pinyin hypothesis: {row['pinyin_prediction']}")
    parts.append("Return corrected Chinese characters only in JSON field corrected.")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(parts)}]


def chat_completion(
    api_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout_sec: int,
) -> dict[str, object]:
    endpoint = api_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as response:  # noqa: S310 - user-configured API endpoint
        return json.loads(response.read().decode("utf-8"))


def response_content(response: dict[str, object]) -> str:
    try:
        choices = response["choices"]  # type: ignore[index]
        return str(choices[0]["message"]["content"])  # type: ignore[index]
    except Exception as exc:  # noqa: BLE001
        return f"response_shape_error: {exc!r}"


def strip_json_candidate(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    left = text.find("{")
    right = text.rfind("}")
    if left >= 0 and right > left:
        return text[left : right + 1]
    return text


def extract_corrected(response: dict[str, object], fallback: str) -> tuple[str, str, str]:
    content = response_content(response)
    try:
        parsed = json.loads(strip_json_candidate(content))
        corrected = base.cjk_only(str(parsed.get("corrected", "")))
        return corrected or fallback, content, ""
    except Exception as exc:  # noqa: BLE001
        return fallback, content, f"parse_error: {exc!r}"


def transformers_chat_completion_factory(
    args: argparse.Namespace,
) -> tuple[
    str,
    Callable[[list[dict[str, str]]], dict[str, object]],
    Callable[[list[list[dict[str, str]]]], list[dict[str, object]]],
]:
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("transformers backend requires torch and transformers in the active env") from exc

    model_name = args.local_model or os.environ.get("OPENAI_COMPATIBLE_MODEL") or "Qwen/Qwen2.5-14B-Instruct"
    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.torch_dtype]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device_map = None if args.device_map == "none" else args.device_map
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    input_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.device_map == "none":
        model.to(input_device)

    def render_prompt(messages: list[dict[str, str]]) -> str:
        template_kwargs: dict[str, object] = {}
        if args.disable_thinking:
            template_kwargs["enable_thinking"] = False
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def complete_many(messages_batch: list[list[dict[str, str]]]) -> list[dict[str, object]]:
        texts = [render_prompt(messages) for messages in messages_batch]
        model_inputs = tokenizer(texts, return_tensors="pt", padding=True)
        model_inputs = {key: value.to(input_device) for key, value in model_inputs.items()}
        generate_kwargs: dict[str, object] = {
            **model_inputs,
            "max_new_tokens": args.max_new_tokens,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if args.temperature > 0:
            generate_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p})
        else:
            generate_kwargs.update({"do_sample": False})
        with torch.inference_mode():
            generated = model.generate(**generate_kwargs)
        prompt_len = model_inputs["input_ids"].shape[1]
        outputs = tokenizer.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
        return [
            {
                "model": model_name,
                "backend": "transformers",
                "choices": [{"message": {"content": content}}],
            }
            for content in outputs
        ]

    def complete(messages: list[dict[str, str]]) -> dict[str, object]:
        return complete_many([messages])[0]

    return model_name, complete, complete_many


def harmful_change_rate(rows: list[dict[str, object]]) -> float:
    already_correct = [row for row in rows if float(row["before_cer"]) == 0.0]
    if not already_correct:
        return 0.0
    harmful = [row for row in already_correct if float(row["after_cer"]) > 0.0]
    return len(harmful) / len(already_correct)


def run(args: argparse.Namespace) -> dict[str, object]:
    run_dir = args.output_root / args.run_id
    base.ensure_dir(run_dir)
    base.write_json(run_dir / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    base.write_json(run_dir / "environment_snapshot.json", snapshot_environment())

    rows = load_input_rows(args)
    prompt_rows = [{"id": row["id"], "messages": build_messages(args.mode, row)} for row in rows]
    write_jsonl(run_dir / "prompts.jsonl", prompt_rows)
    if args.dry_run_prompts:
        out = {
            "run_id": args.run_id,
            "mode": args.mode,
            "status": "dry_run",
            "prompt_count": len(prompt_rows),
            "prompt_preview_path": str(run_dir / "prompts.jsonl"),
        }
        base.write_json(run_dir / "metrics.json", out)
        return out

    api_url = os.environ.get("OPENAI_COMPATIBLE_API_URL", "")
    api_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY", "")
    model = os.environ.get("OPENAI_COMPATIBLE_MODEL", "")
    if args.backend == "openai":
        if not (api_url and api_key and model):
            out = {
                "run_id": args.run_id,
                "mode": args.mode,
                "status": "blocked",
                "blocker": "OPENAI_COMPATIBLE_API_URL, OPENAI_COMPATIBLE_API_KEY, or OPENAI_COMPATIBLE_MODEL missing",
                "input_count": len(rows),
            }
            base.write_json(run_dir / "metrics.json", out)
            (run_dir / "execution_log.md").write_text(
                f"# {args.run_id} Execution Log\n\n- status: blocked\n- blocker: missing OpenAI-compatible env\n",
                encoding="utf-8",
            )
            if args.allow_missing_env:
                return out
            raise SystemExit(out["blocker"])

        def complete(messages: list[dict[str, str]]) -> dict[str, object]:
            return chat_completion(api_url, api_key, model, messages, args.temperature, args.max_new_tokens, args.api_timeout_sec)

        def complete_many(messages_batch: list[list[dict[str, str]]]) -> list[dict[str, object]]:
            return [complete(messages) for messages in messages_batch]

    else:
        model, complete, complete_many = transformers_chat_completion_factory(args)

    result_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    start = time.time()
    batch_size = max(1, args.batch_size)
    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset : offset + batch_size]
        chunk_messages = [build_messages(args.mode, row) for row in chunk]
        try:
            responses = complete_many(chunk_messages)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            responses = []
            batch_error = repr(exc)
        else:
            batch_error = ""

        for idx, row in enumerate(chunk):
            before = base.cjk_only(str(row["char_prediction"]))
            reference = base.cjk_only(str(row["reference"]))
            if batch_error:
                try:
                    response = complete(chunk_messages[idx])
                    corrected, raw_content, error = extract_corrected(response, before)
                    raw_rows.append({"id": row["id"], "response": response})
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
                    corrected = before
                    raw_content = ""
                    error = f"batch_error: {batch_error}; item_error: {exc!r}"
                    raw_rows.append({"id": row["id"], "error": error})
            else:
                response = responses[idx]
                corrected, raw_content, error = extract_corrected(response, before)
                raw_rows.append({"id": row["id"], "response": response})
            before_edits = base.edit_distance(list(reference), list(before))
            after_edits = base.edit_distance(list(reference), list(corrected))
            result_rows.append(
                {
                    "split": row["split"],
                    "id": row["id"],
                    "reference": reference,
                    "before": before,
                    "pinyin_prediction": row.get("pinyin_prediction", ""),
                    "after": corrected,
                    "before_edits": before_edits,
                    "after_edits": after_edits,
                    "ref_chars": len(reference),
                    "before_cer": before_edits / len(reference) if reference else 0.0,
                    "after_cer": after_edits / len(reference) if reference else 0.0,
                    "harmful_change": before_edits == 0 and after_edits > 0,
                    "raw_content": raw_content,
                    "error": error,
                }
            )
        if args.progress_interval and len(result_rows) % args.progress_interval == 0:
            print(
                f"[{args.run_id}] processed {len(result_rows)}/{len(rows)} samples",
                file=sys.stderr,
                flush=True,
            )

    write_csv(
        run_dir / "corrections.csv",
        result_rows,
        [
            "split",
            "id",
            "reference",
            "before",
            "pinyin_prediction",
            "after",
            "before_edits",
            "after_edits",
            "ref_chars",
            "before_cer",
            "after_cer",
            "harmful_change",
            "raw_content",
            "error",
        ],
    )
    base.write_json(run_dir / "corrections.json", result_rows)
    write_jsonl(run_dir / "raw_responses.jsonl", raw_rows)

    total_ref = sum(int(row["ref_chars"]) for row in result_rows)
    total_before = sum(int(row["before_edits"]) for row in result_rows)
    total_after = sum(int(row["after_edits"]) for row in result_rows)
    metrics = {
        "run_id": args.run_id,
        "mode": args.mode,
        "status": "completed",
        "backend": args.backend,
        "model": model,
        "sample_count": len(result_rows),
        "split": args.split,
        "before_cer": total_before / total_ref if total_ref else None,
        "after_cer": total_after / total_ref if total_ref else None,
        "delta_cer": ((total_after - total_before) / total_ref) if total_ref else None,
        "harmful_change_rate": harmful_change_rate(result_rows),
        "error_count": sum(1 for row in result_rows if row["error"]),
        "elapsed_sec": time.time() - start,
        "claim_boundary": "Capped correction evidence only; prompt/model fixed by config and environment.",
    }
    base.write_json(run_dir / "metrics.json", metrics)
    write_csv(run_dir / "metrics.csv", [metrics], list(metrics.keys()))
    (run_dir / "execution_log.md").write_text(
        "\n".join(
            [
                f"# {args.run_id} Execution Log",
                "",
                f"- run_id: {args.run_id}",
                f"- mode: {args.mode}",
                f"- backend: {args.backend}",
                f"- model: {model}",
                f"- sample_count: {len(result_rows)}",
                f"- before_cer: {metrics['before_cer']}",
                f"- after_cer: {metrics['after_cer']}",
                f"- harmful_change_rate: {metrics['harmful_change_rate']}",
                f"- status: {metrics['status']}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--mode",
        choices=["char_only_cleanup", "char_derived_pinyin_cleanup", "true_pinyin_cleanup", "shuffled_pinyin_cleanup"],
        required=True,
    )
    parser.add_argument("--char-predictions", type=Path, required=True)
    parser.add_argument("--pinyin-predictions", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--backend", choices=["openai", "transformers"], default="openai")
    parser.add_argument("--local-model", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--api-timeout-sec", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--progress-interval", type=int, default=64)
    parser.add_argument("--torch-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=20260613)
    parser.add_argument("--dry-run-prompts", action="store_true")
    parser.add_argument("--allow-missing-env", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode in {"true_pinyin_cleanup", "shuffled_pinyin_cleanup"} and args.pinyin_predictions is None:
        raise SystemExit("--pinyin-predictions required for true/shuffled pinyin modes")
    metrics = run(args)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
