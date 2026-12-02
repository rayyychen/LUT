#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

out=swin_imagenet/results/main/reference
mkdir -p "$out"
"${PYTHON_BIN:-python}" swin_imagenet/evaluate.py --huggingface --device cuda --batch-size 32 \
    --mode all --entries 12 --bits 10 --ln-entries 8 --ln-bits 10 --input-bits 8 \
    --fixed-operators softmax layernorm --save-predictions --reuse \
    --output "$out/result.json" 2>&1 | tee -a "$out/run.log"
