#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

experiment=${1:-int32}
precision=$experiment
layernorm_args=()
case "$experiment" in
    reference|int32|f4) ;;
    layernorm12) precision=int32; layernorm_args=(--layernorm-input-bits 12) ;;
    layernorm12_f5) precision=int32; layernorm_args=(--layernorm-input-bits 12 --layernorm-input-fraction 5) ;;
    *) echo "Usage: $0 [reference|int32|f4|layernorm12|layernorm12_f5]" >&2; exit 2 ;;
esac
out=${OUTPUT_DIR:-swin_imagenet/results/main/$experiment}
mkdir -p "$out"
"${PYTHON_BIN:-python}" swin_imagenet/evaluate.py --huggingface --device cuda --batch-size 32 \
    --mode all --entries 12 --bits 10 --ln-entries 8 --ln-bits 10 --input-bits 8 \
    --fixed-operators softmax layernorm --softmax-precision "$precision" --save-predictions --reuse \
    "${layernorm_args[@]}" --output "$out/result.json" 2>&1 | tee -a "$out/run.log"
