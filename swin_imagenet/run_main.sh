#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

experiment=${1:-int32}
precision=$experiment
layernorm_args=()
gelu_args=()
fixed_operators=(softmax layernorm)
case "$experiment" in
    reference|int32|f4) ;;
    layernorm12) precision=int32; layernorm_args=(--layernorm-input-bits 12) ;;
    layernorm12_f5) precision=int32; layernorm_args=(--layernorm-input-bits 12 --layernorm-input-fraction 5) ;;
    gelu16_f5|gelu12_f5)
        precision=int32
        layernorm_args=(--layernorm-input-bits 12 --layernorm-input-fraction 5)
        fixed_operators+=(gelu)
        if [[ "$experiment" == gelu12_f5 ]]; then gelu_args=(--gelu-input-bits 12); fi
        ;;
    *) echo "Usage: $0 [reference|int32|f4|layernorm12|layernorm12_f5|gelu16_f5|gelu12_f5]" >&2; exit 2 ;;
esac
out=${OUTPUT_DIR:-swin_imagenet/results/main/$experiment}
mkdir -p "$out"
"${PYTHON_BIN:-python}" swin_imagenet/evaluate.py --huggingface --device cuda --batch-size 32 \
    --mode all --entries 12 --bits 10 --ln-entries 8 --ln-bits 10 --input-bits 8 \
    --fixed-operators "${fixed_operators[@]}" --softmax-precision "$precision" --save-predictions --reuse \
    "${layernorm_args[@]}" "${gelu_args[@]}" --output "$out/result.json" 2>&1 | tee -a "$out/run.log"
