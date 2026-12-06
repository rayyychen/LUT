# Swin ImageNet 實驗結果

完整主線報告在 [repo 根目錄的 README](../../README.md)。圖表、同批 FP32 基準、逐圖預測和各輪原始結果放在 [`main/`](main/)。

| 資料夾 | 內容 |
|---|---|
| [`archive/input8/`](archive/input8/summary.md) | 8-bit LUT 輸入的單算子 sweep、組合替換、其他 Swin 模型，以及 [Swin-T 原生 FP32 基準](archive/input8/baseline.json) |
| [`archive/input10/`](archive/input10/summary.md) | 10-bit LUT 輸入的同一套 sweep 和組合 |
| [`archive/rsqrt_b10/`](archive/rsqrt_b10/summary.md) | 已完成的 13 組 RSQRT 與整數算子對照，包含折線圖及逐圖預測 |
| [`archive/q16/`](archive/q16/README.md) | 早期有誤的 Q16 實作，供歷史追溯 |

封存資料保留原始內容，JSON 和日誌中的路徑反映當時的目錄結構。重跑舊 sweep 的新產物會寫到 `reproductions/`。
