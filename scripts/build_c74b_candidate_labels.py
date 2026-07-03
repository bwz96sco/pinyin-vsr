#!/usr/bin/env python3
"""Build C74B candidate pinyin refs from reviewed phrase-aware fixes.

This script does not mutate the original refs. It starts from current
char-by-char labels and applies only reviewed high-confidence lexical fixes,
while blocking known phrase-aware false positives.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_REFS = Path("runs/experiments/pinyin-vsr-cnvsrc-scale-full-pinyin-per/R01_full_manifest/pinyin_refs.csv")
DEFAULT_DIFFS = Path("runs/experiments/pinyin-vsr-full-training-readiness-2026/C74_pinyin_label_polyphone_audit/diff_rows.csv")
DEFAULT_OUT = Path("runs/experiments/pinyin-vsr-full-training-readiness-2026/C74B_candidate_label_validation")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def window(text: str, idx: int, left: int = 3, right: int = 4) -> str:
    return text[max(0, idx - left) : min(len(text), idx + right)]


def has_any(text: str, patterns: set[str], idx: int, radius: int = 4) -> str:
    local = window(text, idx, radius, radius + 1)
    for pattern in sorted(patterns, key=len, reverse=True):
        if pattern in local:
            return pattern
    return ""


def decide_rule(text: str, idx: int, char: str, legacy: str, phrase: str) -> tuple[bool, str, str]:
    """Return apply, rule, reason."""
    local = window(text, idx)

    # High-volume false positives from manual review.
    if char == "了" and phrase == "liao" and legacy == "le":
        if has_any(text, {"了解"}, idx):
            return True, "allow_liao_了解", "reviewed lexical fix"
        return False, "block_aspect_le", "aspect/result 了 false positive"

    if char == "的" and phrase == "di" and legacy == "de":
        if has_any(text, {"项目的", "指标的", "品质的", "物质的", "冠军", "咖啡"}, idx):
            return False, "block_attributive_de", "attributive 的 false positive"
        if has_any(text, {"目的地", "目的", "标的"}, idx):
            return True, "allow_di_目的_标的", "reviewed lexical fix"
        return False, "block_de_default", "unreviewed 的"

    if char == "都" and phrase == "du" and legacy == "dou":
        if has_any(text, {"都会"}, idx):
            return False, "block_dou_都会", "都会 should stay dou"
        if has_any(text, {"东京都", "古都", "都市"}, idx):
            return True, "allow_du_place_都市", "reviewed lexical fix"
        return False, "block_du_default", "unreviewed 都"

    if char == "行" and phrase == "hang" and legacy == "xing":
        if has_any(text, {"行为"}, idx):
            return False, "block_xing_行为", "行为 should stay xing"
        if has_any(text, {"行业", "行当", "各行各业"}, idx):
            return True, "allow_hang_industry_profession", "reviewed lexical fix"
        return False, "block_hang_default", "unreviewed 行"

    allow_patterns: dict[str, tuple[set[str], str]] = {
        "调": ({"调整", "调节", "调料", "协调"}, "allow_tiao_adjust"),
        "长": ({"长期", "延长", "漫长", "长江", "长沙", "擅长", "长途", "长足", "长河", "长时间", "长度", "长安"}, "allow_chang_length_place"),
        "角": ({"角色"}, "allow_jue_role"),
        "乐": ({"音乐", "雅乐", "礼乐", "乐器", "乐曲", "乐理", "古琴音乐"}, "allow_yue_music"),
        "重": ({"重复", "重新", "重建", "重启", "重组", "三重"}, "allow_chong_repeat_layer"),
        "佛": ({"佛教", "佛陀"}, "allow_fo_buddhist"),
        "薄": ({"薄荷"}, "allow_bo_mint"),
        "蔓": ({"藤蔓"}, "allow_wan_vine"),
        "便": ({"便宜"}, "allow_pian_cheap"),
        "给": ({"供给", "给予"}, "allow_ji_supply_give"),
        "率": ({"率先"}, "allow_shuai_first"),
        "塞": ({"鼻塞"}, "allow_se_nasal"),
        "传": ({"水浒传"}, "allow_zhuan_book"),
        "似": ({"似乎", "好似"}, "allow_si_seem"),
        "弹": ({"弹性", "弹簧"}, "allow_tan_elastic_spring"),
        "着": ({"沉着", "着火"}, "allow_zhuo_zhao_reviewed"),
        "露": ({"泄露"}, "allow_lou_leak"),
        "还": ({"还原"}, "allow_huan_restore"),
        "勒": ({"勾勒"}, "allow_le_outline"),
    }

    if char in allow_patterns:
        patterns, rule = allow_patterns[char]
        matched = has_any(text, patterns, idx)
        if matched:
            return True, rule, f"matched {matched}"
        return False, f"block_{char}_unreviewed", f"unreviewed context {local}"

    return False, f"block_{char}_not_whitelisted", f"not in C74B whitelist: {local}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs-csv", type=Path, default=DEFAULT_REFS)
    parser.add_argument("--diff-rows-csv", type=Path, default=DEFAULT_DIFFS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    refs = read_csv(args.refs_csv)
    diffs = read_csv(args.diff_rows_csv)
    diff_by_sample = {row["sample_id"]: row for row in diffs}

    output_rows: list[dict[str, Any]] = []
    change_rows: list[dict[str, Any]] = []
    rule_counts: Counter[str] = Counter()
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    applied_tokens = 0
    blocked_tokens = 0

    for ref_row in refs:
        sample_id = ref_row["sample_id"]
        tokens = ref_row["reference_pinyin"].split()
        candidate = list(tokens)
        applied_for_sample = 0
        blocked_for_sample = 0
        if sample_id in diff_by_sample:
            diff_row = diff_by_sample[sample_id]
            text = diff_row["cjk_text"]
            for diff in json.loads(diff_row["diffs_json"]):
                idx = int(diff["idx"])
                char = str(diff["char"])
                legacy = str(diff["legacy"])
                phrase = str(diff["phrase"])
                if idx >= len(candidate):
                    rule = "block_index_out_of_range"
                    apply = False
                    reason = "diff index beyond token list"
                elif candidate[idx] != legacy:
                    rule = "block_legacy_mismatch"
                    apply = False
                    reason = f"candidate token {candidate[idx]} != legacy {legacy}"
                else:
                    apply, rule, reason = decide_rule(text, idx, char, legacy, phrase)
                if apply:
                    candidate[idx] = phrase
                    applied_for_sample += 1
                    applied_tokens += 1
                    status = "applied"
                else:
                    blocked_for_sample += 1
                    blocked_tokens += 1
                    status = "blocked"
                rule_counts[rule] += 1
                split_counts[ref_row["split"]][status] += 1
                change_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": ref_row["split"],
                        "idx": idx,
                        "char": char,
                        "context": diff.get("context", window(text, idx)),
                        "legacy": legacy,
                        "phrase": phrase,
                        "candidate": candidate[idx],
                        "status": status,
                        "rule": rule,
                        "reason": reason,
                        "hanzi_text": ref_row["hanzi_text"],
                    }
                )

        out = dict(ref_row)
        out["reference_pinyin"] = " ".join(candidate)
        out["legacy_reference_pinyin"] = ref_row["reference_pinyin"]
        out["candidate_changed_token_count"] = sum(1 for a, b in zip(tokens, candidate, strict=True) if a != b)
        out["candidate_applied_token_count"] = applied_for_sample
        out["candidate_blocked_token_count"] = blocked_for_sample
        output_rows.append(out)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_csv = args.output_dir / "pinyin_refs_candidate.csv"
    audit_csv = args.output_dir / "candidate_label_changes.csv"
    write_csv(
        candidate_csv,
        [
            "sample_id",
            "split",
            "hanzi_text",
            "reference_pinyin",
            "legacy_reference_pinyin",
            "candidate_changed_token_count",
            "candidate_applied_token_count",
            "candidate_blocked_token_count",
        ],
        output_rows,
    )
    write_csv(
        audit_csv,
        [
            "sample_id",
            "split",
            "idx",
            "char",
            "context",
            "legacy",
            "phrase",
            "candidate",
            "status",
            "rule",
            "reason",
            "hanzi_text",
        ],
        change_rows,
    )

    total_tokens = sum(len(row["reference_pinyin"].split()) for row in refs)
    changed_rows = sum(1 for row in output_rows if int(row["candidate_changed_token_count"]) > 0)
    summary = {
        "run_id": "C74B_candidate_label_validation",
        "refs_csv": str(args.refs_csv),
        "diff_rows_csv": str(args.diff_rows_csv),
        "candidate_csv": str(candidate_csv),
        "audit_csv": str(audit_csv),
        "rows": len(refs),
        "total_reference_tokens": total_tokens,
        "applied_tokens": applied_tokens,
        "blocked_tokens": blocked_tokens,
        "candidate_changed_rows": changed_rows,
        "candidate_changed_row_rate": changed_rows / len(refs) if refs else 0.0,
        "candidate_changed_token_rate": applied_tokens / total_tokens if total_tokens else 0.0,
        "rule_counts": dict(rule_counts.most_common()),
        "split_counts": {split: dict(counts) for split, counts in split_counts.items()},
        "verdict": "candidate_refs_built",
        "next_action": "re-score existing validation predictions against legacy and candidate refs before training",
    }
    (args.output_dir / "candidate_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report = [
        "# C74B Candidate Label Build",
        "",
        f"Rows: `{len(refs)}`",
        f"Applied token changes: `{applied_tokens}` / `{total_tokens}` (`{applied_tokens / total_tokens:.4%}`)",
        f"Blocked reviewed differences: `{blocked_tokens}`",
        f"Changed rows: `{changed_rows}` (`{changed_rows / len(refs):.4%}`)",
        "",
        "## Outputs",
        "",
        "- `pinyin_refs_candidate.csv`",
        "- `candidate_label_changes.csv`",
        "- `candidate_summary.json`",
        "",
        "## Next",
        "",
        "Re-score existing validation predictions against current and candidate refs. Do not train yet.",
    ]
    (args.output_dir / "candidate_label_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
