#!/usr/bin/env bash
# Run from any working directory, inside the existing myenv Conda environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-swin_imagenet/results/followup}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WORKERS="${WORKERS:-4}"
GELU_IMAGES="${GELU_IMAGES:-2048}"
mkdir -p -- "$OUTPUT_DIR"

# Reference runs save predictions needed for per-image comparisons.
for mode in baseline gelu gelu_softmax all; do
    "$PYTHON_BIN" swin_imagenet/evaluate.py --huggingface --device cuda \
        --mode "$mode" --entries 16 --bits 10 --ln-entries 8 --ln-bits 8 \
        --batch-size "$BATCH_SIZE" --workers "$WORKERS" --save-predictions \
        --output "$OUTPUT_DIR/$mode.json" 2>&1 | tee "$OUTPUT_DIR/$mode.log"
done

"$PYTHON_BIN" swin_imagenet/evaluate.py --huggingface --device cuda \
    --mode gelu --entries 16 --bits 10 --gelu-tail asymptotic \
    --ln-entries 8 --ln-bits 8 --batch-size "$BATCH_SIZE" --workers "$WORKERS" \
    --save-predictions --output "$OUTPUT_DIR/gelu_asymptotic.json" \
    2>&1 | tee "$OUTPUT_DIR/gelu_asymptotic.log"

"$PYTHON_BIN" swin_imagenet/analyze_gelu_inputs.py --device cuda --images "$GELU_IMAGES" \
    --batch-size 8 --workers "$WORKERS" --output "$OUTPUT_DIR/gelu_input_ranges.json" \
    2>&1 | tee "$OUTPUT_DIR/gelu_input_ranges.log"

"$PYTHON_BIN" swin_imagenet/compare_predictions.py --baseline "$OUTPUT_DIR/baseline.json" \
    --gelu-reference "$OUTPUT_DIR/gelu.json" \
    --runs "$OUTPUT_DIR/gelu.json" "$OUTPUT_DIR/gelu_softmax.json" \
           "$OUTPUT_DIR/all.json" "$OUTPUT_DIR/gelu_asymptotic.json" \
    --output "$OUTPUT_DIR/comparison.json" 2>&1 | tee "$OUTPUT_DIR/comparison.log"
