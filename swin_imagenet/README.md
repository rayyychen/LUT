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

## Running

Regenerate every result (45 full-validation runs, about 6–7 hours on a laptop GPU):

```bash
conda activate myenv
python -m pip install -r requirements.txt
hf auth login
INPUT_BITS=8 bash swin_imagenet/run_all.sh
INPUT_BITS=10 bash swin_imagenet/run_all.sh
```

Runs and logs go to `results/input8/` or `results/input10/`. Use those folders for the valid LUT results and the unmodified FP32 baseline. The top-level results are an archive of the earlier Q16 implementation. The script is restartable. `evaluate.py --reuse` keeps an existing output only if its settings, source hashes, LUT file hashes and prediction checksum match. To run one configuration, use the command below.

```bash
python swin_imagenet/evaluate.py --huggingface --mode softmax --entries 10 --bits 8 --input-bits 10 --batch-size 32 --output /tmp/softmax_e10b8_input10.json
```

Modes: `baseline`, `gelu`, `softmax`, `layernorm`, `gelu_softmax`, `all`. Options: `--entries {8,10,12,16}`, `--bits {8,10,12}`, `--ln-entries/--ln-bits` (independent rsqrt table), `--save-predictions` (ordered top-5 CSV beside the JSON), `--reuse`.

### Integer Softmax and LayerNorm prototype

For Swin-T, `--fixed-operators softmax`, `--fixed-operators layernorm`, and
`--fixed-operators softmax layernorm` select the integer interiors independently.
With `--mode all`, omitting the flag gives the LUT-core-only control with the same
three operator replacements. Use new output paths for these runs.

```bash
python swin_imagenet/evaluate.py --huggingface --mode all --entries 16 --bits 10 \
  --ln-entries 8 --ln-bits 10 --input-bits 8 --fixed-operators softmax layernorm \
  --save-predictions --output swin_imagenet/results/rsqrt_b10/input8/fixed_both.json
```

The prototype quantizes the FP32 operator inputs to signed 16-bit with seven
fractional bits for Softmax and six for LayerNorm. Both paths use int64
intermediates, including LUT range reduction and integer rescaling. LayerNorm
stores variance and epsilon at 24 fractional bits and quantizes its affine
parameters to signed 16-bit once. The operator outputs are converted to FP32.
Results record input saturation, Softmax row-sum error and the LayerNorm scales.

### Swin-T experiment plan

Use the full 50,000-image ImageNet-1K validation set, with the same weights,
transforms and batch size for each run. Record Top-1, Top-5 and per-image
predictions. Store the new runs under `results/rsqrt_b10/`.

| Runs | GELU / EXP / DIV | RSQRT | LUT input width | Integer interiors |
|---|---|---|---|---|
| 4 combination reruns | `e10b8` and `e16b10` | Native LayerNorm | 8 and 10 bit | Neither |
| 4 full-replacement reruns | `e10b8` and `e16b10` | `e8b10` | 8 and 10 bit | Neither |
| 1 matched RSQRT control | `e16b10` | `e8b8` | 8 bit | Neither |
| 1 larger RSQRT candidate | `e16b10` | `e12b10` | 8 bit | Neither |
| 3 full-replacement integer runs | `e16b10` | `e8b10` | 8 bit | Softmax only, LayerNorm only, both |

With 8-bit LUT inputs, `e16b10` had the highest Top-1 among the tested 10-bit
coefficient tables for GELU and Softmax in the single-operator sweep. For
LayerNorm, `e12b10` scored 81.442% and `e8b10` scored 81.438%, a difference of
two net images. Use the smaller RSQRT table for the integer prototype and test
the effect of four more segments in the LUT-core configuration.

Use the saved unmodified FP32 Swin-T score to report the total change.
Use the matching full-replacement runs to measure the effect of the RSQRT
table and the additional change from integerizing each operator.

Run the CPU tests with random weights using the command below.

```bash
python -m unittest discover -s swin_imagenet -p 'test*.py' -v
```

## Experiments and outputs (`results/input8/` or `results/input10/`)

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
