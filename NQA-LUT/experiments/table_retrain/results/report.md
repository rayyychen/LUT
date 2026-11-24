# Original tables rerun with training/export fixes

Original YAML settings and seed 42; only output directories differ.
FP32 inputs, target functions and PWL arithmetic; 1,000 uniform evaluation points.
Table 1 reports MAE; Table 2 reports MSE. Lower is better.
Old recorded metrics may precede export; exported metrics are recomputed from actual JSON parameters.
New exported LUTs retain the integer values and shifts selected during QAT.

| Group | Function | Entries | Bits | Metric | Old recorded | Old export | New export | Change vs old export |
|---|---|---:|---:|---|---:|---:|---:|---:|
| table1 | elu | 10 | 9 | MAE | 1.589934e-03 | 2.568502e-03 | 1.589934e-03 | -38.1% |
| table1 | gelu | 7 | 11 | MAE | 2.713627e-03 | 2.713616e-03 | 2.712825e-03 | -0.0% |
| table1 | sigmoid | 10 | 10 | MAE | 1.625857e-03 | 1.625857e-03 | 1.598574e-03 | -1.7% |
| table1 | silu | 10 | 11 | MAE | 3.412276e-03 | 3.412276e-03 | 3.392852e-03 | -0.6% |
| table1 | tanh | 10 | 10 | MAE | 3.229054e-03 | 3.229055e-03 | 3.251161e-03 | +0.7% |
| table2_e8 | div | 8 | 8 | MSE | 2.503135e-05 | 2.503136e-05 | 2.503136e-05 | +0.0% |
| table2_e8 | exp | 8 | 8 | MSE | 6.471296e-06 | 6.471294e-06 | 5.532712e-06 | -14.5% |
| table2_e8 | gelu | 8 | 8 | MSE | 7.019060e-05 | 2.906616e-04 | 7.018678e-05 | -75.9% |
| table2_e8 | hswish | 8 | 8 | MSE | 1.248336e-04 | 2.281004e-04 | 1.248336e-04 | -45.3% |
| table2_e8 | rsqrt | 8 | 8 | MSE | 2.772389e-05 | 2.772389e-05 | 2.772389e-05 | +0.0% |
| table2_e16 | div | 16 | 8 | MSE | 1.226697e-05 | 1.514991e-05 | 1.331652e-05 | -12.1% |
| table2_e16 | exp | 16 | 8 | MSE | 3.125383e-06 | 3.125385e-06 | 1.642064e-06 | -47.5% |
| table2_e16 | gelu | 16 | 8 | MSE | 7.679294e-06 | 8.217282e-05 | 7.679147e-06 | -90.7% |
| table2_e16 | hswish | 16 | 8 | MSE | 1.414740e-05 | 1.062064e-04 | 1.414737e-05 | -86.7% |
| table2_e16 | rsqrt | 16 | 8 | MSE | 6.331426e-06 | 1.783186e-05 | 6.396982e-06 | -64.1% |

## Original export audit

Original exports whose coefficients differ from the QAT model saved beside them: 7 of 15 (table1/elu, table2_e8/gelu, table2_e8/hswish, table2_e16/div, table2_e16/gelu, table2_e16/hswish, table2_e16/rsqrt).
Breakpoints reproduce the saved model in every original export: yes.
