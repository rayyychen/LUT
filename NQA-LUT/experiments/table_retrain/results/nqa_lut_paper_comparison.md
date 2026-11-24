# NQA-LUT paper values vs exported LUTs

Paper values are the repo README tables (Table 1 MAE, Table 2 INT8 MSE).

| Group | Function | Metric | Paper | Original export | Retrained export | Retrained / paper |
|---|---|---|---:|---:|---:|---:|
| table1 | elu | MAE | 1.59e-03 | 2.569e-03 | 1.590e-03 | 1.00x |
| table1 | gelu | MAE | 2.71e-03 | 2.714e-03 | 2.713e-03 | 1.00x |
| table1 | sigmoid | MAE | 1.63e-03 | 1.626e-03 | 1.599e-03 | 0.98x |
| table1 | silu | MAE | 3.41e-03 | 3.412e-03 | 3.393e-03 | 0.99x |
| table1 | tanh | MAE | 3.23e-03 | 3.229e-03 | 3.251e-03 | 1.01x |
| table2_e8 | div | MSE | 2.50e-05 | 2.503e-05 | 2.503e-05 | 1.00x |
| table2_e8 | exp | MSE | 6.50e-06 | 6.471e-06 | 5.533e-06 | 0.85x |
| table2_e8 | gelu | MSE | 7.00e-05 | 2.907e-04 | 7.019e-05 | 1.00x |
| table2_e8 | hswish | MSE | 1.20e-04 | 2.281e-04 | 1.248e-04 | 1.04x |
| table2_e8 | rsqrt | MSE | 2.80e-05 | 2.772e-05 | 2.772e-05 | 0.99x |
| table2_e16 | div | MSE | 1.20e-05 | 1.515e-05 | 1.332e-05 | 1.11x |
| table2_e16 | exp | MSE | 3.10e-06 | 3.125e-06 | 1.642e-06 | 0.53x |
| table2_e16 | gelu | MSE | 7.70e-06 | 8.217e-05 | 7.679e-06 | 1.00x |
| table2_e16 | hswish | MSE | 1.40e-05 | 1.062e-04 | 1.415e-05 | 1.01x |
| table2_e16 | rsqrt | MSE | 6.30e-06 | 1.783e-05 | 6.397e-06 | 1.02x |
