#!/usr/bin/env bash
# Full rerun of every Swin ImageNet experiment with the current ops.py.
# Run inside the existing myenv Conda environment. Restartable: completed
# sweep outputs are skipped; the other runners validate and reuse their own outputs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
R=swin_imagenet/results
mkdir -p "$R/sweep" "$R/logs"

run_eval() {  # output, then evaluate.py args
    local out=$1; shift
    if [[ -f $out ]]; then echo "skip $out"; return; fi
    "$PYTHON_BIN" swin_imagenet/evaluate.py --huggingface --batch-size 32 --output "$out" "$@" \
        > "$R/logs/$(basename "$out" .json).log" 2>&1
    echo "done $out"
}

echo "== [1/6] single-operator sweep (37 runs)"
run_eval "$R/baseline.json" --mode baseline
for mode in gelu softmax layernorm; do
    for e in 8 10 12 16; do
        for b in 8 10 12; do
            if [[ $e == 8 && $b == 8 ]]; then out="$R/$mode.json"; else out="$R/sweep/${mode}_e${e}b${b}.json"; fi
            run_eval "$out" --mode "$mode" --entries "$e" --bits "$b"
        done
    done
done

echo "== [2/6] follow-up combinations (5 runs + GELU input analysis)"
if [[ -f $R/followup/comparison.json ]]; then echo "skip followup"; else bash swin_imagenet/run_followup.sh; fi

echo "== [3/6] GELU tail-control sweep (12 runs)"
"$PYTHON_BIN" swin_imagenet/run_tail_analysis.py

echo "== [4/6] compact e10b8 combinations (2 runs)"
"$PYTHON_BIN" swin_imagenet/run_small_combinations.py

echo "== [5/6] other Swin models (4 runs)"
for model in swin_s swin_v2_t; do
    "$PYTHON_BIN" swin_imagenet/evaluate_other_swin.py --model "$model" --batch-size 8
done

echo "== [6/6] summary and figures"
"$PYTHON_BIN" swin_imagenet/summarize_results.py --plot --audit-primitives
echo "ALL DONE"
