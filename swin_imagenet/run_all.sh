#!/usr/bin/env bash
# Run every Swin ImageNet experiment with the current ops.py (GELU uses tail control).
# Run inside the existing myenv Conda environment. Restartable: an existing output is
# reused only if it matches the current code, LUT files and settings; otherwise it stops.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
INPUT_BITS="${INPUT_BITS:-8}"
R="swin_imagenet/results/reproductions/input${INPUT_BITS}"
mkdir -p "$R/sweep" "$R/combinations" "$R/logs"

run_eval() {  # output, then evaluate.py args
    local out=$1; shift
    "$PYTHON_BIN" swin_imagenet/evaluate.py --huggingface --batch-size 32 --reuse --input-bits "$INPUT_BITS" --output "$out" "$@" \
        > "$R/logs/$(basename "$out" .json).log" 2>&1
    echo "done $out ($(tail -n 1 "$R/logs/$(basename "$out" .json).log" | grep -o 'Reusing validated' || echo new))"
}

echo "== [1/5] single-operator sweep (37 runs)"
run_eval "$R/baseline.json" --mode baseline --save-predictions
for mode in gelu softmax layernorm; do
    for e in 8 10 12 16; do
        for b in 8 10 12; do
            if [[ $e == 8 && $b == 8 ]]; then out="$R/$mode.json"; else out="$R/sweep/${mode}_e${e}b${b}.json"; fi
            run_eval "$out" --mode "$mode" --entries "$e" --bits "$b"
        done
    done
done

echo "== [2/5] combinations (4 runs; rsqrt e8b8) and paired comparison"
runs=()
for cfg in "10 8" "16 10"; do
    read -r e b <<< "$cfg"
    for mode in gelu_softmax all; do
        out="$R/combinations/${mode}_e${e}b${b}.json"
        run_eval "$out" --mode "$mode" --entries "$e" --bits "$b" --ln-entries 8 --ln-bits 8 --save-predictions
        runs+=("$out")
    done
done
"$PYTHON_BIN" swin_imagenet/compare_predictions.py --baseline "$R/baseline.json" --runs "${runs[@]}" \
    --output "$R/combinations/comparison.json" > "$R/logs/combinations_comparison.log" 2>&1

echo "== [3/5] GELU input range analysis (2,048 random images)"
if [[ -f $R/gelu_input_ranges.json ]]; then echo "skip gelu_input_ranges.json (exists)"; else
    "$PYTHON_BIN" swin_imagenet/analyze_gelu_inputs.py --images 2048 --batch-size 8 \
        --output "$R/gelu_input_ranges.json" > "$R/logs/gelu_input_ranges.log" 2>&1
fi

echo "== [4/5] other Swin models (4 runs)"
for model in swin_s swin_v2_t; do
    "$PYTHON_BIN" swin_imagenet/evaluate_other_swin.py --model "$model" --batch-size 8 \
        --input-bits "$INPUT_BITS" --output-dir "$R/other_swin/$model/e10b8" > "$R/logs/other_${model}.log" 2>&1
    echo "done $model"
done

echo "== [5/5] summary and figures"
"$PYTHON_BIN" swin_imagenet/summarize_results.py --results "$R" --plot --audit-primitives
echo "ALL DONE"
