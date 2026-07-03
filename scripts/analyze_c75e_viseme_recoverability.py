#!/usr/bin/env python3
"""C75E viseme recoverability analysis for CNVSRC-road pinyin predictions."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PINYIN_INITIALS = (
    "zh",
    "ch",
    "sh",
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "j",
    "q",
    "x",
    "r",
    "z",
    "c",
    "s",
)

APICAL_I_INITIALS = {"z", "c", "s", "zh", "ch", "sh", "r"}
PALATAL_UMLAUT_INITIALS = {"j", "q", "x"}

INITIAL_VISEME_MAIN = {
    "": "ZERO",
    "b": "BILABIAL",
    "p": "BILABIAL",
    "m": "BILABIAL",
    "f": "LABIODENTAL",
    "d": "ALV_CORONAL",
    "t": "ALV_CORONAL",
    "n": "ALV_CORONAL",
    "l": "ALV_CORONAL",
    "g": "VEL_GLOTTAL",
    "k": "VEL_GLOTTAL",
    "h": "VEL_GLOTTAL",
    "j": "PALATAL",
    "q": "PALATAL",
    "x": "PALATAL",
    "zh": "RETROFLEX",
    "ch": "RETROFLEX",
    "sh": "RETROFLEX",
    "r": "RETROFLEX",
    "z": "DENTAL_SIBILANT",
    "c": "DENTAL_SIBILANT",
    "s": "DENTAL_SIBILANT",
}

Y_FINALS = {
    "yi": "i",
    "yin": "in",
    "ying": "ing",
    "ya": "ia",
    "yan": "ian",
    "yang": "iang",
    "yao": "iao",
    "ye": "ie",
    "you": "iu",
    "yong": "iong",
    "yo": "io",
    "yu": "v",
    "yue": "ve",
    "yuan": "van",
    "yun": "vn",
}

W_FINALS = {
    "wu": "u",
    "wa": "ua",
    "wai": "uai",
    "wan": "uan",
    "wang": "uang",
    "wei": "ui",
    "wen": "un",
    "weng": "ueng",
    "wo": "uo",
}


@dataclass(frozen=True)
class PinyinParts:
    token: str
    initial: str
    final: str
    initial_exact: str
    initial_vis: str
    initial_vis_merge_sibilants: str
    initial_vis_coarse_nonlabial: str
    final_visual: str
    final_visual_no_coda: str
    if_exact_tuple: str
    if_vis_tuple: str
    if_vis_tuple_no_coda: str
    if_vis_tuple_merge_sibilants: str


def safe_ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def normalize_token(token: str) -> str:
    return token.strip().lower().replace("u:", "v").replace("\u00fc", "v")


def canonical_final(final: str) -> str:
    final = final.replace("iou", "iu").replace("uei", "ui").replace("uen", "un")
    if final == "uei":
        return "ui"
    if final == "iou":
        return "iu"
    if final == "uen":
        return "un"
    return final


def split_pinyin(token: str) -> tuple[str, str]:
    token = normalize_token(token)
    if not token:
        return "", ""
    if token.startswith("y"):
        return "", canonical_final(Y_FINALS.get(token, "i" + token[1:]))
    if token.startswith("w"):
        return "", canonical_final(W_FINALS.get(token, "u" + token[1:]))
    for initial in PINYIN_INITIALS:
        if token.startswith(initial):
            final = token[len(initial) :]
            if initial in PALATAL_UMLAUT_INITIALS and final.startswith("u"):
                final = "v" + final[1:]
            return initial, canonical_final(final)
    return "", canonical_final(token)


def initial_viseme(initial: str) -> str:
    return INITIAL_VISEME_MAIN.get(initial, "UNKNOWN")


def initial_viseme_merge_sibilants(initial: str) -> str:
    main = initial_viseme(initial)
    if main in {"RETROFLEX", "DENTAL_SIBILANT"}:
        return "CORONAL_SIBILANT"
    return main


def initial_viseme_coarse_nonlabial(initial: str) -> str:
    main = initial_viseme(initial)
    if main == "ZERO":
        return "ZERO"
    if main in {"BILABIAL", "LABIODENTAL"}:
        return "LABIAL"
    return "NONLABIAL"


def final_coda(final: str) -> str:
    if final.endswith("ng"):
        return "nasal"
    if final.endswith("n"):
        return "nasal"
    return "none"


def strip_coda(final: str) -> str:
    if final.endswith("ng"):
        return final[:-2]
    if final.endswith("n"):
        return final[:-1]
    return final


def final_visual_tuple(initial: str, final: str, *, drop_coda: bool = False) -> tuple[str, str, str]:
    if final == "er":
        return ("none", "er", "none")
    coda = "none" if drop_coda else final_coda(final)
    stem = strip_coda(final)

    if final == "i" and initial in APICAL_I_INITIALS:
        return ("none", "apical_i", coda)

    medial = "none"
    core = stem
    if stem.startswith("v"):
        medial = "v"
        core = stem[1:]
    elif stem.startswith("i") and not (final == "i" and initial in APICAL_I_INITIALS):
        medial = "i"
        core = stem[1:]
    elif stem.startswith("u"):
        medial = "u"
        core = stem[1:]

    if not core:
        if medial == "u" or medial == "v":
            nucleus = "rounded_u_o"
        elif medial == "i":
            nucleus = "high_i"
        else:
            nucleus = "high_i"
    elif core in {"ai", "ei", "ao", "ou", "iu", "ui"}:
        nucleus = "diphthong_closing"
    elif "a" in core:
        nucleus = "open_a"
    elif core in {"o", "uo", "ong"} or "o" in core:
        nucleus = "rounded_u_o"
    elif "e" in core:
        nucleus = "mid_e_o"
    elif "i" in core:
        nucleus = "high_i"
    elif "u" in core or "v" in core:
        nucleus = "rounded_u_o"
    else:
        nucleus = "mid_e_o"

    return (medial, nucleus, coda)


def encode_parts(token: str) -> PinyinParts:
    initial, final = split_pinyin(token)
    initial_exact = initial or "ZERO"
    init_vis = initial_viseme(initial)
    init_merge = initial_viseme_merge_sibilants(initial)
    init_coarse = initial_viseme_coarse_nonlabial(initial)
    final_vis = "|".join(final_visual_tuple(initial, final, drop_coda=False))
    final_no_coda = "|".join(final_visual_tuple(initial, final, drop_coda=True))
    exact_tuple = f"{initial_exact}+{final}"
    vis_tuple = f"{init_vis}+{final_vis}"
    vis_tuple_no_coda = f"{init_vis}+{final_no_coda}"
    vis_tuple_merge = f"{init_merge}+{final_vis}"
    return PinyinParts(
        token=normalize_token(token),
        initial=initial,
        final=final,
        initial_exact=initial_exact,
        initial_vis=init_vis,
        initial_vis_merge_sibilants=init_merge,
        initial_vis_coarse_nonlabial=init_coarse,
        final_visual=final_vis,
        final_visual_no_coda=final_no_coda,
        if_exact_tuple=exact_tuple,
        if_vis_tuple=vis_tuple,
        if_vis_tuple_no_coda=vis_tuple_no_coda,
        if_vis_tuple_merge_sibilants=vis_tuple_merge,
    )


def edit_alignment(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int, list[tuple[str, str, str]]]:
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
            candidates = [(dist[i - 1][j - 1], "M")] if ref_tok == hyp_tok else [(dist[i - 1][j - 1] + 1, "S")]
            candidates.extend([(dist[i - 1][j] + 1, "D"), (dist[i][j - 1] + 1, "I")])
            best_cost, best_op = min(candidates, key=lambda item: (item[0], "MSDI".index(item[1])))
            dist[i][j] = best_cost
            op[i][j] = best_op

    i = len(ref)
    j = len(hyp)
    subs = dels = ins = 0
    aligned: list[tuple[str, str, str]] = []
    while i > 0 or j > 0:
        current = op[i][j]
        if current == "M":
            aligned.append(("M", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif current == "S":
            subs += 1
            aligned.append(("S", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif current == "D":
            dels += 1
            aligned.append(("D", ref[i - 1], ""))
            i -= 1
        elif current == "I":
            ins += 1
            aligned.append(("I", "", hyp[j - 1]))
            j -= 1
        else:
            break
    aligned.reverse()
    return dist[len(ref)][len(hyp)], subs, dels, ins, aligned


PROJECTION_FIELDS = {
    "syl": "token",
    "init_exact": "initial_exact",
    "init_vis": "initial_vis",
    "final_exact": "final",
    "final_vis": "final_visual",
    "final_vis_no_coda": "final_visual_no_coda",
    "if_exact_tuple": "if_exact_tuple",
    "if_vis_tuple": "if_vis_tuple",
    "if_vis_tuple_no_coda": "if_vis_tuple_no_coda",
    "if_vis_tuple_merge_sibilants": "if_vis_tuple_merge_sibilants",
    "init_vis_merge_sibilants": "initial_vis_merge_sibilants",
    "init_vis_coarse_nonlabial": "initial_vis_coarse_nonlabial",
}


def project(parts: list[PinyinParts], key: str) -> list[str]:
    field = PROJECTION_FIELDS[key]
    return [str(getattr(item, field)) for item in parts]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def speaker_id(sample_id: str) -> str:
    if "_" not in sample_id:
        return sample_id
    return sample_id.rsplit("_", 1)[0]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_projection_counts(edits: int, subs: int, dels: int, ins: int, ref_len: int, hyp_len: int) -> dict[str, Any]:
    return {
        "edits": edits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_tokens": ref_len,
        "hyp_tokens": hyp_len,
        "per": safe_ratio(edits, ref_len),
        "substitution_rate": safe_ratio(subs, ref_len),
        "deletion_rate": safe_ratio(dels, ref_len),
        "insertion_rate": safe_ratio(ins, ref_len),
        "hyp_ref_length_ratio": safe_ratio(hyp_len, ref_len),
    }


def row_stats(row: dict[str, str]) -> dict[str, Any]:
    ref_tokens = [tok for tok in row.get("reference_pinyin", "").split() if tok]
    hyp_tokens = [tok for tok in row.get("prediction_pinyin", "").split() if tok]
    ref_parts = [encode_parts(tok) for tok in ref_tokens]
    hyp_parts = [encode_parts(tok) for tok in hyp_tokens]
    stats: dict[str, Any] = {
        "sample_id": row.get("sample_id", ""),
        "speaker_id": speaker_id(row.get("sample_id", "")),
        "ref_len": len(ref_tokens),
        "hyp_len": len(hyp_tokens),
        "projection_counts": {},
        "substitution_flags": Counter(),
        "confusions": defaultdict(Counter),
    }

    for key in PROJECTION_FIELDS:
        ref_proj = project(ref_parts, key)
        hyp_proj = project(hyp_parts, key)
        edits, subs, dels, ins, _aligned = edit_alignment(ref_proj, hyp_proj)
        stats["projection_counts"][key] = summarize_projection_counts(edits, subs, dels, ins, len(ref_proj), len(hyp_proj))

    _edits, _subs, _dels, _ins, syl_aligned = edit_alignment(ref_tokens, hyp_tokens)
    ref_i = ref_h = 0
    for op, ref_tok, hyp_tok in syl_aligned:
        ref_part = encode_parts(ref_tok) if ref_tok else None
        hyp_part = encode_parts(hyp_tok) if hyp_tok else None
        if op in {"M", "S"}:
            assert ref_part is not None and hyp_part is not None
            for key, field in (
                ("init_vis", "initial_vis"),
                ("final_vis", "final_visual"),
                ("final_vis_no_coda", "final_visual_no_coda"),
                ("if_vis_tuple", "if_vis_tuple"),
            ):
                ref_class = str(getattr(ref_part, field))
                hyp_class = str(getattr(hyp_part, field))
                stats["confusions"][key][(ref_class, hyp_class)] += 1
            if op == "S":
                stats["substitution_flags"]["total_subs"] += 1
                for name, field in (
                    ("init_exact", "initial_exact"),
                    ("init_vis", "initial_vis"),
                    ("final_exact", "final"),
                    ("final_vis", "final_visual"),
                    ("final_vis_no_coda", "final_visual_no_coda"),
                    ("if_vis_tuple", "if_vis_tuple"),
                ):
                    same_key = f"same_{name}"
                    cross_key = f"cross_{name}"
                    same = getattr(ref_part, field) == getattr(hyp_part, field)
                    stats["substitution_flags"][same_key if same else cross_key] += 1
        elif op == "D":
            assert ref_part is not None
            for key, field in (
                ("init_vis", "initial_vis"),
                ("final_vis", "final_visual"),
                ("final_vis_no_coda", "final_visual_no_coda"),
                ("if_vis_tuple", "if_vis_tuple"),
            ):
                ref_class = str(getattr(ref_part, field))
                stats["confusions"][key][(ref_class, "<DEL>")] += 1
        elif op == "I":
            assert hyp_part is not None
            for key, field in (
                ("init_vis", "initial_vis"),
                ("final_vis", "final_visual"),
                ("final_vis_no_coda", "final_visual_no_coda"),
                ("if_vis_tuple", "if_vis_tuple"),
            ):
                hyp_class = str(getattr(hyp_part, field))
                stats["confusions"][key][("<INS>", hyp_class)] += 1
        if op in {"M", "S", "D"}:
            ref_i += 1
        if op in {"M", "S", "I"}:
            ref_h += 1
    return stats


def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {
        "sample_count": len(items),
        "ref_tokens": sum(item["ref_len"] for item in items),
        "hyp_tokens": sum(item["hyp_len"] for item in items),
        "projection_metrics": {},
        "substitution_decomposition": Counter(),
        "confusions": defaultdict(Counter),
    }
    for key in PROJECTION_FIELDS:
        counts = Counter()
        for item in items:
            counts.update(item["projection_counts"][key])
        totals["projection_metrics"][key] = summarize_projection_counts(
            int(counts["edits"]),
            int(counts["substitutions"]),
            int(counts["deletions"]),
            int(counts["insertions"]),
            int(counts["ref_tokens"]),
            int(counts["hyp_tokens"]),
        )
    for item in items:
        totals["substitution_decomposition"].update(item["substitution_flags"])
        for key, matrix in item["confusions"].items():
            totals["confusions"][key].update(matrix)
    return totals


def add_derived_metrics(summary: dict[str, Any]) -> None:
    sub = summary["substitution_decomposition"]
    total_subs = int(sub["total_subs"])
    ref_tokens = summary["ref_tokens"]
    derived = {
        "S_total": total_subs,
        "S_same_init_exact_over_S": safe_ratio(sub["same_init_exact"], total_subs),
        "S_same_init_vis_over_S": safe_ratio(sub["same_init_vis"], total_subs),
        "S_same_final_exact_over_S": safe_ratio(sub["same_final_exact"], total_subs),
        "S_same_final_vis_over_S": safe_ratio(sub["same_final_vis"], total_subs),
        "S_same_final_vis_no_coda_over_S": safe_ratio(sub["same_final_vis_no_coda"], total_subs),
        "S_same_IF_vis_tuple_over_S": safe_ratio(sub["same_if_vis_tuple"], total_subs),
        "S_cross_init_vis_over_N": safe_ratio(sub["cross_init_vis"], ref_tokens),
        "S_cross_final_vis_over_N": safe_ratio(sub["cross_final_vis"], ref_tokens),
        "S_cross_final_vis_no_coda_over_N": safe_ratio(sub["cross_final_vis_no_coda"], ref_tokens),
        "S_cross_IF_vis_tuple_over_N": safe_ratio(sub["cross_if_vis_tuple"], ref_tokens),
        "S_cross_IF_vis_tuple_over_S": safe_ratio(sub["cross_if_vis_tuple"], total_subs),
    }
    summary["substitution_decomposition"] = dict(sub)
    summary["derived_metrics"] = derived


def compact_confusions(matrix: Counter[tuple[str, str]], top_k: int) -> dict[str, Any]:
    row_totals: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for (ref_class, hyp_class), count in matrix.items():
        row_totals[ref_class] += count
        if ref_class == hyp_class:
            correct[ref_class] += count
    recalls = [
        {
            "class": cls,
            "support": count,
            "recall": safe_ratio(correct[cls], count),
        }
        for cls, count in row_totals.items()
        if cls != "<INS>"
    ]
    recalls.sort(key=lambda item: (-item["support"], item["class"]))
    top_confusions = [
        {
            "reference": ref,
            "hypothesis": hyp,
            "count": count,
            "row_normalized": safe_ratio(count, row_totals[ref]),
        }
        for (ref, hyp), count in matrix.most_common(top_k)
    ]
    return {"class_recalls": recalls, "top_confusions": top_confusions}


def bootstrap_ci(
    items: list[dict[str, Any]],
    *,
    mode: str,
    iterations: int,
    seed: int,
    metrics: list[str],
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    if mode == "speaker":
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            groups[item["speaker_id"]].append(item)
        units = list(groups.values())
    else:
        units = [[item] for item in items]
    if not units or iterations <= 0:
        return {}
    values: dict[str, list[float]] = {metric: [] for metric in metrics}
    for _ in range(iterations):
        sampled: list[dict[str, Any]] = []
        for _j in range(len(units)):
            sampled.extend(rng.choice(units))
        agg = aggregate(sampled)
        for metric in metrics:
            values[metric].append(agg["projection_metrics"][metric]["per"])
    return {
        metric: {
            "mean": sum(vals) / len(vals),
            "ci95_low": percentile(vals, 0.025),
            "ci95_high": percentile(vals, 0.975),
        }
        for metric, vals in values.items()
    }


def summarize_prediction(name: str, path: Path, args: argparse.Namespace) -> dict[str, Any]:
    rows = read_rows(path)
    items = [row_stats(row) for row in rows]
    summary = aggregate(items)
    add_derived_metrics(summary)
    projection_metrics = summary["projection_metrics"]
    structural_checks = {
        "IF_exact_equals_syllable_PER": abs(projection_metrics["if_exact_tuple"]["per"] - projection_metrics["syl"]["per"]) < 1e-12,
        "initial_vis_not_worse_than_initial_exact": projection_metrics["init_vis"]["per"] <= projection_metrics["init_exact"]["per"],
        "final_vis_no_coda_not_worse_than_final_exact": projection_metrics["final_vis_no_coda"]["per"] <= projection_metrics["final_exact"]["per"],
        "IF_vis_not_worse_than_syllable": projection_metrics["if_vis_tuple"]["per"] <= projection_metrics["syl"]["per"],
        "PER_projection_above_DI_floor_0.131": projection_metrics["if_vis_tuple"]["per"] >= 0.131,
    }
    consult_anchor_checks = {
        "PER_final_exact_expected_0.390_pm_0.020": 0.370 <= projection_metrics["final_exact"]["per"] <= 0.410,
        "PER_init_exact_expected_0.504_pm_0.020": 0.484 <= projection_metrics["init_exact"]["per"] <= 0.524,
    }
    gate = classify_gate(summary)
    confusions = {
        key: compact_confusions(matrix, args.top_confusions)
        for key, matrix in summary["confusions"].items()
    }
    summary["confusions"] = confusions
    return {
        "name": name,
        "predictions_csv": str(path),
        "sample_count": summary["sample_count"],
        "ref_tokens": summary["ref_tokens"],
        "hyp_tokens": summary["hyp_tokens"],
        "projection_metrics": projection_metrics,
        "derived_metrics": summary["derived_metrics"],
        "substitution_decomposition": summary["substitution_decomposition"],
        "structural_checks": structural_checks,
        "structural_status": "pass" if all(structural_checks.values()) else "audit_required",
        "consult_anchor_checks": consult_anchor_checks,
        "consult_anchor_status": "pass" if all(consult_anchor_checks.values()) else "caution",
        "anchor_audit_note": (
            "Consult final-exact anchor is retained as a caution, but it can be conservative: "
            "the earlier C75A same-final value was a fraction of substitutions, not an absolute PER component. "
            "Use structural projection checks for code validity."
        ),
        "gate": gate,
        "bootstrap_ci_by_utterance": bootstrap_ci(
            items,
            mode="utterance",
            iterations=args.bootstrap_iterations,
            seed=args.seed,
            metrics=["syl", "init_vis", "final_vis_no_coda", "if_vis_tuple"],
        ),
        "bootstrap_ci_by_speaker": bootstrap_ci(
            items,
            mode="speaker",
            iterations=args.bootstrap_iterations,
            seed=args.seed + 17,
            metrics=["syl", "init_vis", "final_vis_no_coda", "if_vis_tuple"],
        ),
        "confusions": confusions,
    }


def classify_gate(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = summary["projection_metrics"]
    derived = summary["derived_metrics"]
    per_init_vis = metrics["init_vis"]["per"]
    per_final_no_coda = metrics["final_vis_no_coda"]["per"]
    per_if_vis = metrics["if_vis_tuple"]["per"]
    same_if = derived["S_same_IF_vis_tuple_over_S"]
    cross_if = derived["S_cross_IF_vis_tuple_over_S"]
    weak_features = per_if_vis >= 0.50 or cross_if >= 0.45
    visual_ceiling = (
        per_init_vis <= 0.25
        and per_final_no_coda <= 0.30
        and per_if_vis <= 0.35
        and same_if >= 0.45
    )
    if visual_ceiling:
        regime = "visual_ceiling"
        decision = "Stop local unit tinkering if C75C/D/F also fail; prefer external visual data or semantic recovery."
    elif weak_features:
        regime = "weak_features"
        decision = "Auxiliary/intermediate visual-subunit CTC is justified after pure CTC-heavy probe."
    else:
        regime = "mixed"
        decision = "Run C75D/C75F first; use C75G aux only if C75F fails and weak-feature evidence strengthens."
    return {
        "regime": regime,
        "weak_features": weak_features,
        "visual_ceiling": visual_ceiling,
        "thresholds": {
            "weak_features": "PER_IF_vis_tuple >= 0.50 or S_cross_IF_vis_tuple/S >= 0.45",
            "visual_ceiling": "PER_init_vis <= 0.25 and PER_final_vis_no_coda <= 0.30 and PER_IF_vis_tuple <= 0.35 and S_same_IF_vis_tuple/S >= 0.45",
        },
        "decision": decision,
    }


def parse_prediction_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"Bad --prediction spec: {spec!r}")
        name, path_text = spec.split("=", 1)
        parsed.append((name, Path(path_text).expanduser().resolve()))
    return parsed


def write_report(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# C75E Viseme Recoverability",
        "",
        f"- primary: `{report['primary_name']}`",
        f"- gate: `{report['gate']['regime']}`",
        f"- decision: {report['gate']['decision']}",
        "",
        "## Summary",
        "",
        "| run | syl PER | init vis PER | final no-coda PER | IF vis PER | cross IF/S | same IF/S | anchor | regime |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in report["runs"]:
        pm = item["projection_metrics"]
        dm = item["derived_metrics"]
        lines.append(
            f"| {item['name']} | {pm['syl']['per']:.6f} | {pm['init_vis']['per']:.6f} | "
            f"{pm['final_vis_no_coda']['per']:.6f} | {pm['if_vis_tuple']['per']:.6f} | "
            f"{dm['S_cross_IF_vis_tuple_over_S']:.6f} | {dm['S_same_IF_vis_tuple_over_S']:.6f} | "
            f"{item['structural_status']} / {item['consult_anchor_status']} | {item['gate']['regime']} |"
        )
    primary = report["primary"]
    lines.extend(
        [
            "",
            "## Primary Metrics",
            "",
            "| metric | PER | S | D | I | hyp/ref |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in (
        "syl",
        "init_exact",
        "init_vis",
        "final_exact",
        "final_vis",
        "final_vis_no_coda",
        "if_exact_tuple",
        "if_vis_tuple",
        "if_vis_tuple_no_coda",
        "if_vis_tuple_merge_sibilants",
    ):
        item = primary["projection_metrics"][key]
        lines.append(
            f"| {key} | {item['per']:.6f} | {item['substitution_rate']:.6f} | "
            f"{item['deletion_rate']:.6f} | {item['insertion_rate']:.6f} | {item['hyp_ref_length_ratio']:.6f} |"
        )
    lines.extend(["", "## Substitution Split", ""])
    for key, value in primary["derived_metrics"].items():
        lines.append(f"- `{key}`: `{value:.6f}`")
    lines.extend(["", "## Bootstrap 95% CI", ""])
    lines.append("| mode | metric | mean | low | high |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for mode_key, mode_name in (
        ("bootstrap_ci_by_utterance", "utterance"),
        ("bootstrap_ci_by_speaker", "speaker"),
    ):
        for metric, ci in primary[mode_key].items():
            lines.append(
                f"| {mode_name} | {metric} | {ci['mean']:.6f} | {ci['ci95_low']:.6f} | {ci['ci95_high']:.6f} |"
            )
    lines.extend(["", "## Mapping", ""])
    lines.append("- Initial main map: ZERO, BILABIAL, LABIODENTAL, ALV_CORONAL, VEL_GLOTTAL, PALATAL, RETROFLEX, DENTAL_SIBILANT.")
    lines.append("- Sensitivity map merges RETROFLEX and DENTAL_SIBILANT.")
    lines.append("- Final visual map is medial + nucleus shape + nasal coda; no-coda drops the nasal flag.")
    lines.extend(["", "## Anchor Audit", ""])
    lines.append(f"- Structural status: `{primary['structural_status']}`.")
    lines.append(f"- Consult-anchor status: `{primary['consult_anchor_status']}`.")
    lines.append(f"- Note: {primary['anchor_audit_note']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", action="append", required=True, help="name=path. Repeatable.")
    parser.add_argument("--primary-name", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=300)
    parser.add_argument("--top-confusions", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260703)
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    missing = []
    for name, path in parse_prediction_specs(args.prediction):
        if not path.exists():
            missing.append(f"{name}={path}")
            continue
        runs.append(summarize_prediction(name, path, args))

    by_name = {item["name"]: item for item in runs}
    primary = by_name.get(args.primary_name)
    if primary is None:
        gate = {
            "campaign_id": "C75E",
            "verdict": "incomplete",
            "blocking_failures": ["missing_primary_prediction"],
            "missing_predictions": missing,
            "decision": "C75E incomplete; provide primary prediction CSV.",
        }
    else:
        gate = {
            "campaign_id": "C75E",
            "verdict": "pass" if primary["structural_status"] == "pass" else "audit_required",
            "primary_name": args.primary_name,
            "regime": primary["gate"]["regime"],
            "weak_features": primary["gate"]["weak_features"],
            "visual_ceiling": primary["gate"]["visual_ceiling"],
            "structural_status": primary["structural_status"],
            "structural_checks": primary["structural_checks"],
            "consult_anchor_status": primary["consult_anchor_status"],
            "consult_anchor_checks": primary["consult_anchor_checks"],
            "anchor_audit_note": primary["anchor_audit_note"],
            "decision": primary["gate"]["decision"],
        }

    report = {
        "primary_name": args.primary_name,
        "gate": gate,
        "primary": primary,
        "runs": runs,
        "missing_predictions": missing,
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "gate_summary.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if primary is not None:
        write_report(output_dir / "c75e_viseme_recoverability.md", report)
    print(json.dumps(gate, indent=2, ensure_ascii=False), flush=True)
    return 0 if primary is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
