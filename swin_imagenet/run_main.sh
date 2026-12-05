#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

precision=${1:-int32}
case "$precision" in
    reference|int32|f4) ;;
    *) echo "Usage: $0 [reference|int32|f4]" >&2; exit 2 ;;
esac
out=${OUTPUT_DIR:-swin_imagenet/results/main/$precision}
mkdir -p "$out"
"${PYTHON_BIN:-python}" swin_imagenet/evaluate.py --huggingface --device cuda --batch-size 32 \
    --mode all --entries 12 --bits 10 --ln-entries 8 --ln-bits 10 --input-bits 8 \
    --fixed-operators softmax layernorm --softmax-precision "$precision" --save-predictions --reuse \
    --output "$out/result.json" 2>&1 | tee -a "$out/run.log"
