# Swin ImageNet evaluation with NQA-LUT

Pretrained torchvision Swin models (ImageNet-1K `IMAGENET1K_V1` weights and preprocessing) are evaluated on the full 50,000-image ImageNet validation set with GELU, softmax and/or LayerNorm cores replaced by NQA-LUT integer piecewise-linear tables. No Swin or LUT training happens here; LUTs are read from the `output_dir` of each `NQA-LUT/experiments/norm_benchmark/configs/<func>/e<E>b<B>.yaml` (GELU e8b8/e16b8 resolve to `experiments/table_retrain/training/`).

## Environment and data

Use the existing `myenv` Conda environment (Python 3.10 and CUDA-capable PyTorch). From the repository root, install the Python dependencies with `python -m pip install -r requirements.txt`. The GPU runs were smoke-tested with the PyTorch CUDA 13.0 build. Weights are downloaded by torchvision on first use.

Data comes from either:

- `--huggingface`: `ILSVRC/imagenet-1k`, validation parquet files only (requires `datasets`, accepted access conditions and `hf auth login`). Metadata verification is disabled because train/test files are intentionally excluded; the loader checks 50,000 rows and 1,000 classes.
- `--data PATH`: an ImageFolder with 1,000 synset-named directories (`val/n01440764/...`).

`--max-images N` is a first-N smoke test only; it is not a representative accuracy (images are ordered by class).

## Numerical behavior

- **LUT core** (`ops.IntegerPWL`): `--input-bits` sets the input width (8 by default, or 10). GELU and EXP use signed inputs. DIV and RSQRT use unsigned inputs. The power-of-two step comes from the exported range. Rounded inputs above the largest representable code saturate to that code. For GELU, DIV and RSQRT, that code is one step below the upper endpoint. The evaluator compares inputs and breakpoints at a common scale and selects the left segment at equality to match training. It arithmetically shifts the integer product before adding the intercept. The integer result uses the selected segment's scale and is converted to FP32 at the operator boundary. The simulator uses wide intermediates. `--bits` sets the independent coefficient and breakpoint width.
- Each run records the input signedness, shift and saturation count for each LUT. Layers using the same LUT share its scale.
- **GELU**: replaces every `nn.GELU` with tail control: the LUT inside its trained range [-4,4], 0 below -4 and identity above 4 (GELU's asymptotes). `gelu_raw_tail_counts` records how many inputs fell in each tail.
- **Softmax**: replaces `torch.nn.functional.softmax` (the only softmax call in torchvision Swin attention). FP32 row max is subtracted, inputs below -8 become 0 (shifted-window masks fall here), exp uses the LUT with negative outputs clamped to 0, the sum is FP32, and the reciprocal uses the div LUT.
- **LayerNorm**: replaces every `nn.LayerNorm`; mean, variance, epsilon and affine stay FP32, only rsqrt uses the LUT.
- **Range reduction for div / rsqrt** follows the paper's fixed power-of-two shifts (GQA-LUT Table 2, same as `NQA-LUT/experiments/norm_benchmark/benchmark.py`), so scaled inputs cover the full trained LUT range:
  - div: [0.5,4) direct; [4,32) / [32,256) / [256,2048) shifted right by 3 / 6 / 9 bits (Table 2's repeated 6 is treated as a typo).
  - rsqrt: [0.25,4) direct; [4,64) / [64,1024) / [1024,16384) shifted right by 4 / 8 / 12 bits; output restored by half the shift.
  - Inputs below the LUT lower bound (common for LayerNorm variance) are shifted left by the smallest power of two (even for rsqrt). This small-input amplification is our extension; the paper does not specify it.
  - Inputs beyond the last stage would extrapolate and are counted in `outside`. Shifts are emulated with FP32 `ldexp`.
- Every LUT input stays inside its trained range (`outside` = 0); the summary script asserts this for every run.
- Everything else in the model is FP32 with TF32 disabled. Timings include data loading and PyTorch integer emulation; they are not hardware latency estimates.

## Main Swin-T configuration

Use 8-bit LUT inputs, `e12b10` for GELU, EXP and DIV, and `e8b10` for RSQRT.
The reference Softmax and LayerNorm use integer interiors with signed 16-bit inputs.
The [repository README](../README.md) presents the main results, how the LUTs
were selected, and how to rerun the experiments.

The prototype quantizes the FP32 operator inputs to signed 16-bit with seven
fractional bits for Softmax and six for LayerNorm. Both paths use int64
intermediates, including LUT range reduction and integer rescaling. LayerNorm
stores variance and epsilon at 24 fractional bits and quantizes its affine
parameters to signed 16-bit once. The operator outputs are converted to FP32.
Results record input saturation, Softmax row-sum error and the LayerNorm scales.
LayerNorm accumulates squares around the nearest F6 code to the F14 mean, then
restores the mean's fractional contribution before rounding to F24. The
unsigned square accumulator needs at most 41 bits for Swin-T's widest
LayerNorm (1,536 elements). The evaluator reports this bound per layer and
uses PyTorch int64 tensors to simulate the arithmetic.

The two precision runs change only Softmax. `int32` keeps the 16-bit F7 input
and uses signed int32 for the Softmax arithmetic, including both LUTs.
`f4` subtracts the row maximum at the FP32 boundary, clips the EXP tail to
zero probability, and quantizes the remaining differences to signed 8-bit F4
before using the same int32 arithmetic. Both use the e12b10 EXP and DIV tables
with up to 49 elements per attention row.

`layernorm12` uses the `int32` Softmax setting and changes only the signed
LayerNorm activation input to 12-bit F6 (−32 to 31.984375). At 1,536 channels,
the unsigned square-sum bound drops from 41 to 33 bits. The evaluator still
uses int64 for LayerNorm and reports activation saturation per layer.
`layernorm12_f5` keeps the 12-bit input and uses F5 (−64 to 63.96875),
with the same 33-bit bound, F14 mean and F24 variance.

`gelu16_f5` starts from `layernorm12_f5` and quantizes GELU activations to
signed 16-bit F5 before testing the ±4 thresholds in integer codes. The
center uses the same 8-bit F5 LUT. The positive tail carries the F5 input
code through and the negative tail returns zero. The operator converts
its output to FP32 for the following layer.
`gelu12_f5` keeps the same F5 step and narrows the GELU input to signed
12-bit (−64 to 63.96875). The evaluator records the largest raw input and
both total and positive input saturation per GELU layer.

On a CUDA machine, run from the repository root.

```bash
conda activate myenv
bash swin_imagenet/run_main.sh int32
bash swin_imagenet/run_main.sh f4
bash swin_imagenet/run_main.sh layernorm12
bash swin_imagenet/run_main.sh layernorm12_f5
bash swin_imagenet/run_main.sh gelu16_f5
bash swin_imagenet/run_main.sh gelu12_f5
```

Outputs go to `results/main/<experiment>/` under `swin_imagenet/`. To
reproduce recorded results with a different source revision, set `OUTPUT_DIR`
to a fresh directory. For a fresh int64 reproduction, set
`OUTPUT_DIR=swin_imagenet/results/reproductions/main/reference` and run
`bash swin_imagenet/run_main.sh reference`.

Run the CPU tests with random weights using the command below.

```bash
python -m unittest discover -s swin_imagenet -p 'test*.py' -v
```

## Reproducing earlier experiments

See the [results index](results/README.md) for the original LUT sweeps and the
[13 completed RSQRT and integer operator runs](results/archive/rsqrt_b10/summary.md).
The original suite runs 45 full validations per LUT input width and writes to
`results/reproductions/input8/` or `results/reproductions/input10/`.

```bash
INPUT_BITS=8 bash swin_imagenet/run_all.sh
INPUT_BITS=10 bash swin_imagenet/run_all.sh
```

`evaluate.py --reuse` validates the settings, source and LUT hashes, and
prediction checksum before reusing an output. With `--mode all`, omit
`--fixed-operators` for the LUT-core comparison. The flag also accepts one
operator for reproducing the Softmax-only or LayerNorm-only integer runs.

| Step in `run_all.sh` | Script | Output |
|---|---|---|
| 1. Single-operator sweep: baseline (with predictions) + GELU / softmax / LayerNorm × entries {8,10,12,16} × bits {8,10,12} | `evaluate.py` | `baseline.json`, `{gelu,softmax,layernorm}.json` (e8b8), `sweep/{mode}_e{E}b{B}.json` |
| 2. Combinations: GELU+softmax and all three at e10b8 and e16b10 (rsqrt e8b8), with per-image comparison against the baseline | `evaluate.py`, `compare_predictions.py` | `combinations/` |
| 3. GELU input tail counts beyond ±4/5/6 on 2,048 random images (all channels, all 12 GELU layers) | `analyze_gelu_inputs.py` | `gelu_input_ranges.json` |
| 4. Swin-S and Swin-V2-T: own baseline vs all three (e10b8, rsqrt e8b8) | `evaluate_other_swin.py` | `other_swin/<model>/e10b8/` |
| 5. Summary tables, Top-1 / Top-5 accuracy-drop figures, LUT error audit | `summarize_results.py --plot --audit-primitives` | `summary.md`, `summary.csv`, `accuracy_drop.png` (Top-1), `accuracy_drop_top5.png` (Top-5), `lut_audit.csv`, `audit_manifest.json` |

Notes:

- Drop = baseline − replacement in percentage points; 0.002 pp is one net image out of 50,000.
- Runs with `--save-predictions` store ordered top-5 CSVs; `comparison.json` files report correct→wrong / wrong→correct counts against the baseline, and `combinations/comparison.json` also isolates the effect of adding LayerNorm to GELU+softmax.
- `gelu_input_ranges.json` is an exact count over every channel of all 12 GELU layers for the 2,048 selected images, not a full-validation estimate.
- `evaluate_other_swin.py` supports `swin_s`, `swin_b`, `swin_v2_t`, `swin_v2_s`, `swin_v2_b`; rsqrt is fixed at e8b8. V2-specific arithmetic outside GELU / attention softmax / LayerNorm stays FP32. Compare each model only with its own baseline.
- All settings were chosen on the validation set, so scores are benchmark development results; a final generalization claim needs held-out data.
