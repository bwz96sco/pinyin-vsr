#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-C45_cnvsrc2024_native_char_decode_sweep}"
OUT="${1:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/${RUN_ID}}"
ROOT="${ROOT:-$HOME/project/pinyin-vsr-research}"
UV="${UV:-$HOME/.local/bin/uv}"
PYTHON_BIN="${PYTHON_BIN:-.venv-avhubert/bin/python}"
CNVSRC_ROOT="${CNVSRC_ROOT:-code/worktrees/cnvsrc2024-baseline}"
CONFIG="${CONFIG:-$CNVSRC_ROOT/conf/train_cncvs_4s_30s.yaml}"
C44_ROOT="${C44_ROOT:-runs/experiments/packs/pinyin-vsr-full-training-readiness-2026/C44_cnvsrc2024_native_char_capped_gate}"
C44_VARIANT="${C44_VARIANT:-train512_valid128_test128_nativechar_mtlalpha0p1_e20_all_freeze1_beam_ctc0p3}"
CHECKPOINT="${CHECKPOINT:-$C44_ROOT/$C44_VARIANT/best_valid_checkpoint.pt}"
DERIVED_MANIFEST="${DERIVED_MANIFEST:-$C44_ROOT/c5r_valid_test_fixed_manifest.csv}"
C44_GATE_SUMMARY="${C44_GATE_SUMMARY:-$C44_ROOT/gate_summary.json}"
LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:-128}"
PREPROCESS_LIMIT_PER_SPLIT="${PREPROCESS_LIMIT_PER_SPLIT:-16}"
VIDEO_READER="${VIDEO_READER:-opencv}"
VARIANTS="${VARIANTS:-ctc_greedy:1.0:10 beam:0.9:10 beam:0.7:10 beam:0.5:10 beam:0.3:10 beam:0.1:10 beam:0.0:10}"
BASELINE_NAME="${BASELINE_NAME:-C41_cnvsrc2024_original_char_decode_sweep}"
BASELINE_TEST_PER="${BASELINE_TEST_PER:-0.8190184049079755}"
C44_TEST_PER="${C44_TEST_PER:-0.7832310838445807}"
GATE_MAX_TEST_PER="${GATE_MAX_TEST_PER:-0.75}"
GATE_MIN_IMPROVEMENT="${GATE_MIN_IMPROVEMENT:-0.05}"
GATE_MAX_SHORT="${GATE_MAX_SHORT:-0.20}"
GATE_MIN_LEN_RATIO="${GATE_MIN_LEN_RATIO:-0.70}"
GATE_MAX_LEN_RATIO="${GATE_MAX_LEN_RATIO:-1.30}"

cd "$ROOT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"

for path in "$UV" "$PYTHON_BIN" "$CNVSRC_ROOT" "$CONFIG" "$CHECKPOINT" "$DERIVED_MANIFEST" "$C44_GATE_SUMMARY" code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py; do
  if [[ ! -e "$path" ]]; then
    printf "MISSING %s\n" "$path" | tee -a "$OUT/preflight.log"
    exit 2
  fi
done

UV_RUN=("$UV" run --python "$PYTHON_BIN" --with pyyaml --with pypinyin --with opencv-python-headless --with numpy --with torch --with torchvision)

{
  printf "run_id=%s\n" "$RUN_ID"
  printf "started_at=%s\n" "$(date -Iseconds)"
  printf "checkpoint=%s\n" "$CHECKPOINT"
  printf "c44_gate_summary=%s\n" "$C44_GATE_SUMMARY"
  printf "config=%s\n" "$CONFIG"
  printf "derived_manifest=%s\n" "$DERIVED_MANIFEST"
  printf "limit_per_split=%s\n" "$LIMIT_PER_SPLIT"
  printf "video_reader=%s\n" "$VIDEO_READER"
  printf "variants=%s\n" "$VARIANTS"
  printf "baseline_name=%s\n" "$BASELINE_NAME"
  printf "baseline_test_per=%s\n" "$BASELINE_TEST_PER"
  printf "c44_test_per=%s\n" "$C44_TEST_PER"
  printf "gate_max_test_per=%s\n" "$GATE_MAX_TEST_PER"
  printf "gate_min_improvement=%s\n" "$GATE_MIN_IMPROVEMENT"
  printf "gate_max_short=%s\n" "$GATE_MAX_SHORT"
  printf "gate_len_ratio_range=%s..%s\n" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO"
  sha256sum "$CHECKPOINT"
  git -C "$CNVSRC_ROOT" rev-parse HEAD
  wc -l "$DERIVED_MANIFEST"
  cat "$C44_GATE_SUMMARY"
} | tee "$OUT/preflight.log"

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  label \
  --manifest-csv "$DERIVED_MANIFEST" \
  --output-dir "$OUT/label_sanity" \
  --splits valid test \
  --label-per-gate 0.001

"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  preprocess \
  --manifest-csv "$DERIVED_MANIFEST" \
  --output-dir "$OUT/preprocess_probe" \
  --splits valid test \
  --limit-per-split "$PREPROCESS_LIMIT_PER_SPLIT" \
  --video-reader "$VIDEO_READER"

for spec in $VARIANTS; do
  IFS=: read -r mode ctc_weight beam_size <<<"$spec"
  ctc_slug="${ctc_weight//./p}"
  dir="$OUT/valid_${mode}_ctc${ctc_slug}_beam${beam_size}"
  mkdir -p "$dir"
  "${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
    decode \
    --manifest-csv "$DERIVED_MANIFEST" \
    --output-dir "$dir" \
    --splits valid \
    --limit-per-split "$LIMIT_PER_SPLIT" \
    --cnvsrc-root "$CNVSRC_ROOT" \
    --config-path "$CONFIG" \
    --checkpoint-path "$CHECKPOINT" \
    --device cuda \
    --decode-mode "$mode" \
    --beam-size "$beam_size" \
    --ctc-weight "$ctc_weight" \
    --video-reader "$VIDEO_READER" \
    --progress-every 32 \
    2>&1 | tee "$dir/eval.log"
done

BEST_SPEC="$("${UV_RUN[@]}" python - "$OUT" "$VARIANTS" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
variants = sys.argv[2].split()
items = []
for spec in variants:
    mode, ctc_weight, beam_size = spec.split(":")
    ctc_slug = ctc_weight.replace(".", "p")
    metrics_path = out / f"valid_{mode}_ctc{ctc_slug}_beam{beam_size}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    items.append(
        {
            "spec": spec,
            "mode": mode,
            "ctc_weight": float(ctc_weight),
            "beam_size": int(beam_size),
            "valid_pinyin_per": metrics.get("pinyin_per"),
            "valid_short_rate": metrics.get("short_pinyin_hypothesis_rate"),
            "valid_length_ratio": metrics.get("avg_hyp_ref_pinyin_length_ratio"),
            "valid_sample_count": metrics.get("sample_count"),
            "metrics_path": str(metrics_path),
        }
    )
items.sort(key=lambda item: (float("inf") if item["valid_pinyin_per"] is None else float(item["valid_pinyin_per"])))
(out / "valid_sweep_summary.json").write_text(json.dumps({"variants": items, "best": items[0]}, indent=2), encoding="utf-8")
print(items[0]["spec"])
PY
)"
IFS=: read -r best_mode best_ctc best_beam <<<"$BEST_SPEC"
best_ctc_slug="${best_ctc//./p}"
TEST_DIR="$OUT/test_best_${best_mode}_ctc${best_ctc_slug}_beam${best_beam}"
mkdir -p "$TEST_DIR"
"${UV_RUN[@]}" python code/pinyin-vsr/scripts/eval_cnvsrc_original_char_to_pinyin.py \
  decode \
  --manifest-csv "$DERIVED_MANIFEST" \
  --output-dir "$TEST_DIR" \
  --splits test \
  --limit-per-split "$LIMIT_PER_SPLIT" \
  --cnvsrc-root "$CNVSRC_ROOT" \
  --config-path "$CONFIG" \
  --checkpoint-path "$CHECKPOINT" \
  --device cuda \
  --decode-mode "$best_mode" \
  --beam-size "$best_beam" \
  --ctc-weight "$best_ctc" \
  --video-reader "$VIDEO_READER" \
  --progress-every 32 \
  2>&1 | tee "$TEST_DIR/eval.log"

"${UV_RUN[@]}" python - "$OUT" "$TEST_DIR" "$BASELINE_NAME" "$BASELINE_TEST_PER" "$C44_TEST_PER" "$GATE_MAX_TEST_PER" "$GATE_MIN_IMPROVEMENT" "$GATE_MAX_SHORT" "$GATE_MIN_LEN_RATIO" "$GATE_MAX_LEN_RATIO" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
test_dir = Path(sys.argv[2])
baseline_name = sys.argv[3]
baseline_per = float(sys.argv[4])
c44_per = float(sys.argv[5])
max_per = float(sys.argv[6])
min_improvement = float(sys.argv[7])
max_short = float(sys.argv[8])
min_ratio = float(sys.argv[9])
max_ratio = float(sys.argv[10])
label = json.loads((out / "label_sanity" / "label_sanity.json").read_text(encoding="utf-8"))
pre = json.loads((out / "preprocess_probe" / "preprocess_audit.json").read_text(encoding="utf-8"))
valid_sweep = json.loads((out / "valid_sweep_summary.json").read_text(encoding="utf-8"))
metrics = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
per = metrics.get("pinyin_per")
short = metrics.get("short_pinyin_hypothesis_rate")
ratio = metrics.get("avg_hyp_ref_pinyin_length_ratio")
improvement = None if per is None else baseline_per - float(per)
improvement_over_c44 = None if per is None else c44_per - float(per)
pass_core = (
    label.get("verdict") == "pass"
    and pre.get("verdict") == "pass"
    and per is not None
    and short is not None
    and ratio is not None
    and float(per) <= max_per
    and float(short) <= max_short
    and min_ratio <= float(ratio) <= max_ratio
)
pass_improvement = improvement is not None and improvement >= min_improvement
summary = {
    "run_id": "C45_cnvsrc2024_native_char_decode_sweep",
    "status": "passed" if pass_core and pass_improvement else "failed",
    "pass": pass_core and pass_improvement,
    "pass_core": pass_core,
    "pass_improvement": pass_improvement,
    "label_verdict": label.get("verdict"),
    "preprocess_verdict": pre.get("verdict"),
    "valid_sweep": valid_sweep,
    "best_valid_spec": valid_sweep.get("best", {}).get("spec"),
    "test_metrics_path": str(test_dir / "metrics.json"),
    "test_pinyin_per": per,
    "test_short_rate": short,
    "test_length_ratio": ratio,
    "test_sequence_exact_rate": metrics.get("pinyin_sequence_exact_rate"),
    "test_char_cer": metrics.get("char_cer"),
    "baseline_name": baseline_name,
    "baseline_test_per": baseline_per,
    "c44_test_per": c44_per,
    "absolute_improvement_vs_baseline": improvement,
    "absolute_improvement_vs_c44": improvement_over_c44,
    "gate_max_test_per": max_per,
    "gate_min_improvement": min_improvement,
    "gate_max_short": max_short,
    "gate_min_length_ratio": min_ratio,
    "gate_max_length_ratio": max_ratio,
    "decision": (
        "decode-rescued C44; next step is midscale route gate, not direct full training"
        if pass_core and pass_improvement
        else "do not run midscale/full training from C44 decode sweep; redesign model/training mechanism"
    ),
}
(out / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
PY

date -Iseconds > "$OUT/finished_at.txt"
