#!/usr/bin/env python3
"""Preflight C71D full-recipe training inputs and C71C gate state."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = shlex.split(value, posix=True)[0] if value.strip() else ""
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-c71c-pass", action="store_true")
    parser.add_argument("--c71c-gate", required=True, type=Path)
    parser.add_argument("--c71c-selected-env", required=True, type=Path)
    parser.add_argument("--path", action="append", default=[], help="Required path, can be file or directory.")
    args = parser.parse_args()

    missing = [str(Path(item)) for item in args.path if not Path(item).exists()]
    c71c_gate = load_json(args.c71c_gate)
    selected_env = parse_env(args.c71c_selected_env)

    allow_c71d = bool(c71c_gate.get("allow_c71d"))
    c71c_verdict = c71c_gate.get("verdict")
    blocking: list[str] = []
    if missing:
        blocking.append("missing_required_paths")
    if args.require_c71c_pass and not allow_c71d:
        blocking.append("c71c_gate_not_passed")
    if allow_c71d and not selected_env:
        blocking.append("missing_c71c_selected_config")
    selected_lm_path = selected_env.get("SELECTED_LM_PATH", "")
    if allow_c71d and selected_lm_path and not Path(selected_lm_path).exists():
        blocking.append("missing_selected_lm_path")

    if missing:
        status = "fail_missing_paths"
    elif args.require_c71c_pass and not allow_c71d:
        status = "blocked_waiting_for_c71c"
    elif allow_c71d and not selected_env:
        status = "fail_missing_selected_config"
    elif "missing_selected_lm_path" in blocking:
        status = "fail_missing_selected_lm_path"
    elif not allow_c71d:
        status = "ready_waiting_for_c71c"
    else:
        status = "pass"

    summary = {
        "status": status,
        "require_c71c_pass": args.require_c71c_pass,
        "blocking": blocking,
        "missing_paths": missing,
        "c71c_gate_path": str(args.c71c_gate),
        "c71c_gate_verdict": c71c_verdict,
        "c71c_allow_c71d": allow_c71d,
        "c71c_selected_env_path": str(args.c71c_selected_env),
        "c71c_selected_config": selected_env,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if missing:
        return 2
    if args.require_c71c_pass and not allow_c71d:
        return 3
    if allow_c71d and not selected_env:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
