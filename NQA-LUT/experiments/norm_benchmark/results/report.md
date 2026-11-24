# Softmax / LayerNorm benchmark

FP32 inputs and surrounding arithmetic; FP64 reference on the same inputs.
Synthetic data, one training seed (train.py: 42); not a model accuracy result.
Training uses the original train.py and YAML hyperparameters (see settings.json).
DIV third-range shift is corrected from 6 to 9 (input/output scaled by 1/512).
Small inputs are amplified dynamically. Scaled inputs outside IR are rejected.
Additional dynamic variants map all positive inputs into IR using power-of-two scaling.
Exp below -8 is zeroed; negative in-range exp approximations are zeroed.
LayerNorm uses centered variance, epsilon=1e-05, gamma=1, beta=0.

| Operator / variant | Bits | Entries | Mean case RMSE | Max abs error | Outside IR |
|---|---:|---:|---:|---:|---:|
| softmax / both | 8 | 8 | 0.000157 | 0.0223891 | 0.00% |
| softmax / both | 8 | 10 | 0.000123624 | 0.027959 | 0.00% |
| softmax / both | 8 | 12 | 0.000151939 | 0.0482404 | 0.00% |
| softmax / both | 8 | 16 | 9.02727e-05 | 0.0179848 | 0.00% |
| softmax / both | 10 | 8 | 0.000152525 | 0.0205525 | 0.00% |
| softmax / both | 10 | 10 | 9.85944e-05 | 0.0150765 | 0.00% |
| softmax / both | 10 | 12 | 6.76303e-05 | 0.0142313 | 0.00% |
| softmax / both | 10 | 16 | 5.74588e-05 | 0.0128374 | 0.00% |
| softmax / both | 12 | 8 | 0.00014658 | 0.0171806 | 0.00% |
| softmax / both | 12 | 10 | 9.81966e-05 | 0.016277 | 0.00% |
| softmax / both | 12 | 12 | 6.8267e-05 | 0.0155009 | 0.00% |
| softmax / both | 12 | 16 | 6.33038e-05 | 0.0159981 | 0.00% |
| softmax / both_dynamic | 8 | 8 | 0.000126565 | 0.017236 | 0.00% |
| softmax / both_dynamic | 8 | 10 | 9.55679e-05 | 0.0165631 | 0.00% |
| softmax / both_dynamic | 8 | 12 | 0.000133064 | 0.041284 | 0.00% |
| softmax / both_dynamic | 8 | 16 | 7.57656e-05 | 0.0150886 | 0.00% |
| softmax / both_dynamic | 10 | 8 | 0.000115006 | 0.013545 | 0.00% |
| softmax / both_dynamic | 10 | 10 | 9.06381e-05 | 0.0119224 | 0.00% |
| softmax / both_dynamic | 10 | 12 | 7.38192e-05 | 0.0129541 | 0.00% |
| softmax / both_dynamic | 10 | 16 | 6.77468e-05 | 0.00964757 | 0.00% |
| softmax / both_dynamic | 12 | 8 | 0.000112621 | 0.0118939 | 0.00% |
| softmax / both_dynamic | 12 | 10 | 9.10176e-05 | 0.0135521 | 0.00% |
| softmax / both_dynamic | 12 | 12 | 7.35414e-05 | 0.0146716 | 0.00% |
| softmax / both_dynamic | 12 | 16 | 7.33956e-05 | 0.0128207 | 0.00% |
| layernorm / rsqrt_only | 8 | 8 | 0.00347792 | 0.0491825 | 0.00% |
| layernorm / rsqrt_only | 8 | 10 | 0.00303735 | 0.0491825 | 0.00% |
| layernorm / rsqrt_only | 8 | 12 | 0.00242191 | 0.0312718 | 0.00% |
| layernorm / rsqrt_only | 8 | 16 | 0.00133732 | 0.0180875 | 0.00% |
| layernorm / rsqrt_only | 10 | 8 | 0.00319222 | 0.035583 | 0.00% |
| layernorm / rsqrt_only | 10 | 10 | 0.00175682 | 0.033751 | 0.00% |
| layernorm / rsqrt_only | 10 | 12 | 0.00136237 | 0.0292744 | 0.00% |
| layernorm / rsqrt_only | 10 | 16 | 0.000988175 | 0.0292744 | 0.00% |
| layernorm / rsqrt_only | 12 | 8 | 0.0031199 | 0.029896 | 0.00% |
| layernorm / rsqrt_only | 12 | 10 | 0.00179427 | 0.0293004 | 0.00% |
| layernorm / rsqrt_only | 12 | 12 | 0.00127556 | 0.0262932 | 0.00% |
| layernorm / rsqrt_only | 12 | 16 | 0.000803124 | 0.0219392 | 0.00% |
| layernorm / rsqrt_dynamic | 8 | 8 | 0.00252071 | 0.0378933 | 0.00% |
| layernorm / rsqrt_dynamic | 8 | 10 | 0.00200383 | 0.0357613 | 0.00% |
| layernorm / rsqrt_dynamic | 8 | 12 | 0.00213722 | 0.0249618 | 0.00% |
| layernorm / rsqrt_dynamic | 8 | 16 | 0.00113436 | 0.0180875 | 0.00% |
| layernorm / rsqrt_dynamic | 10 | 8 | 0.00285446 | 0.0303685 | 0.00% |
| layernorm / rsqrt_dynamic | 10 | 10 | 0.00210576 | 0.0337512 | 0.00% |
| layernorm / rsqrt_dynamic | 10 | 12 | 0.00167745 | 0.0292744 | 0.00% |
| layernorm / rsqrt_dynamic | 10 | 16 | 0.0015089 | 0.0292744 | 0.00% |
| layernorm / rsqrt_dynamic | 12 | 8 | 0.00267967 | 0.029896 | 0.00% |
| layernorm / rsqrt_dynamic | 12 | 10 | 0.00141815 | 0.0281755 | 0.00% |
| layernorm / rsqrt_dynamic | 12 | 12 | 0.00103092 | 0.0219394 | 0.00% |
| layernorm / rsqrt_dynamic | 12 | 16 | 0.000923874 | 0.0219394 | 0.00% |

Case means weight every synthetic case equally, including stress cases.
These synthetic inputs are exploratory and do not represent model activation distributions.
Primitive LUT errors: [MSE](primitive_mse.png) | [MAE](primitive_mae.png).
The supplementary [error heatmaps](error_heatmaps.png) summarize these synthetic cases.
See metrics.csv for per-case ablations, FP32 baseline, tail-only error, input ranges,
shift-region fractions and invalid-output diagnostics.
