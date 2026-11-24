# Swin ImageNet evaluation with NQA-LUT

Pretrained torchvision Swin models (ImageNet-1K `IMAGENET1K_V1` weights and preprocessing) are evaluated on the full 50,000-image ImageNet validation set with GELU, softmax and/or LayerNorm cores replaced by NQA-LUT integer piecewise-linear tables. No Swin or LUT training happens here; LUTs are read from the `output_dir` of each `NQA-LUT/experiments/norm_benchmark/configs/<func>/e<E>b<B>.yaml` (GELU e8b8/e16b8 resolve to `experiments/table_retrain/training/`).

## Environment and data

Use the existing `myenv` Conda environment (CUDA PyTorch + torchvision). Weights are downloaded by torchvision on first use.

Data comes from either:

- `--huggingface`: `ILSVRC/imagenet-1k`, validation parquet files only (requires `datasets`, accepted access conditions and `hf auth login`). Metadata verification is disabled because train/test files are intentionally excluded; the loader checks 50,000 rows and 1,000 classes.
- `--data PATH`: an ImageFolder with 1,000 synset-named directories (`val/n01440764/...`).

`--max-images N` is a first-N smoke test only; it is not a representative accuracy (images are ordered by class).

## Numerical behavior

- **LUT core** (`ops.IntegerPWL`): integer breakpoints, slopes, intercepts and per-piece shifts come from the exported JSON. Input is rounded to signed Q16; segment selection and `k*x + b` use integer arithmetic with int64 intermediates; the result is converted to FP32. Q16/int64 are simulation choices, not a claim of an INT8-only datapath. `bits` is the coefficient/breakpoint bit width.
- **GELU**: replaces every `nn.GELU`. Tail policy `extrapolate` uses the outer segments beyond [-4,4]; `asymptotic` (tail control) uses the LUT inside [-4,4], 0 below -4 and identity above 4.
- **Softmax**: replaces `torch.nn.functional.softmax` (the only softmax call in torchvision Swin attention). FP32 row max is subtracted, inputs below -8 become 0 (shifted-window masks fall here), exp uses the LUT with negative outputs clamped to 0, the sum is FP32, and the reciprocal uses the div LUT.
- **LayerNorm**: replaces every `nn.LayerNorm`; mean, variance, epsilon and affine stay FP32, only rsqrt uses the LUT.
- **Range reduction for div / rsqrt** follows the paper's fixed power-of-two shifts (GQA-LUT Table 2, same as `NQA-LUT/experiments/norm_benchmark/benchmark.py`), so scaled inputs cover the full trained LUT range:
  - div: [0.5,4) direct; [4,32) / [32,256) / [256,2048) shifted right by 3 / 6 / 9 bits (Table 2's repeated 6 is treated as a typo).
  - rsqrt: [0.25,4) direct; [4,64) / [64,1024) / [1024,16384) shifted right by 4 / 8 / 12 bits; output restored by half the shift.
  - Inputs below the LUT lower bound (common for LayerNorm variance) are shifted left by the smallest power of two (even for rsqrt). This small-input amplification is our extension; the paper does not specify it.
  - Inputs beyond the last stage would extrapolate and are counted in `outside` (zero in every completed run). Shifts are emulated with FP32 `ldexp`.
- Everything else in the model is FP32 with TF32 disabled. Timings include data loading and PyTorch integer emulation; they are not hardware latency estimates.

## Running

Regenerate every result (about 60 full-validation runs, several hours on a laptop GPU):

```bash
conda activate myenv
bash swin_imagenet/run_all.sh
```

Per-run logs go to `results/logs/`. The script is restartable: completed outputs are validated (dataset fingerprint, preprocessing, versions, batch size, source and LUT hashes, prediction checksums) and reused. Changing `evaluate.py`, `ops.py` or a LUT file invalidates reuse. A single run:

```bash
python swin_imagenet/evaluate.py --huggingface --mode softmax --entries 10 --bits 8 --batch-size 32 --output /tmp/softmax_e10b8.json
```

Modes: `baseline`, `gelu`, `softmax`, `layernorm`, `gelu_softmax`, `all`. Options: `--entries {8,10,12,16}`, `--bits {8,10,12}`, `--ln-entries/--ln-bits` (independent rsqrt table), `--gelu-tail {extrapolate,asymptotic}`, `--save-predictions` (ordered top-5 CSV beside the JSON).

Tests (CPU, no downloads; the tail/combination tests also read the completed results):

```bash
python -m unittest discover -s swin_imagenet -p 'test*.py' -v
```

## Experiments and outputs (`results/`)

| Step in `run_all.sh` | Script | Output |
|---|---|---|
| 1. Single-operator sweep: baseline + GELU (extrapolate) / softmax / LayerNorm × entries {8,10,12,16} × bits {8,10,12} | `evaluate.py` | `baseline.json`, `{gelu,softmax,layernorm}.json` (e8b8), `sweep/{mode}_e{E}b{B}.json` |
| 2. Paired references and combinations at GELU/softmax e16b10, rsqrt e8b8: baseline, GELU, GELU+softmax, all three (GELU extrapolate), GELU tail control; GELU input tail counts on 2,048 random images; per-image comparison | `run_followup.sh`, `analyze_gelu_inputs.py`, `compare_predictions.py` | `followup/` |
| 3. GELU tail control for all 12 settings, and all three operators with tail control (e16b10 / rsqrt e8b8) | `run_tail_analysis.py` | `tail_control/` (`gelu_tail_summary.csv`, `tail_comparison.json`, three PNGs) |
| 4. GELU+softmax and all three at e10b8 / rsqrt e8b8 with tail control | `run_small_combinations.py` | `small_combinations/` |
| 5. Swin-S and Swin-V2-T: own baseline vs all three (e10b8 / rsqrt e8b8, tail control) | `evaluate_other_swin.py` | `other_swin/<model>/e10b8/` |
| 6. Sweep table, accuracy-drop figure, LUT error audit | `summarize_results.py --plot --audit-primitives` | `summary.md`, `summary.csv`, `accuracy_drop.png`, `lut_audit.csv`, `audit_manifest.json` |

Notes:

- Drop = baseline − replacement in percentage points; 0.002 pp is one net image out of 50,000.
- Runs with `--save-predictions` store ordered top-5 CSVs; `comparison.json` files report correct→wrong / wrong→correct counts against the baseline.
- `gelu_raw_tail_counts` counts original GELU inputs outside [-4,4]; `lut_stats.gelu.outside` counts what actually reached the LUT (zero with tail control).
- `gelu_input_ranges.json` is an exact count over every channel of all 12 GELU layers for the 2,048 selected images, not a full-validation estimate.
- `evaluate_other_swin.py` supports `swin_s`, `swin_b`, `swin_v2_t`, `swin_v2_s`, `swin_v2_b`; rsqrt is fixed at e8b8. V2-specific arithmetic outside GELU / attention softmax / LayerNorm stays FP32. Compare each model only with its own baseline.
- All settings were chosen on the validation set, so scores are benchmark development results; a final generalization claim needs held-out data.
