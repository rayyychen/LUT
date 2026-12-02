# Swin ImageNet 實驗結果

從 [`main/`](main/README.md) 開始。這裡收錄 72 組單算子比較與折線圖、三個選定點的原始 JSON、原生 FP32 基準與逐圖預測，以及主線執行指令和位寬驗證計畫。

| 資料夾 | 內容 |
|---|---|
| [`archive/input8/`](archive/input8/summary.md) | 8-bit LUT 輸入的單算子 sweep、組合替換、其他 Swin 模型，以及 [Swin-T 原生 FP32 基準](archive/input8/baseline.json) |
| [`archive/input10/`](archive/input10/summary.md) | 10-bit LUT 輸入的同一套 sweep 和組合 |
| [`archive/rsqrt_b10/`](archive/rsqrt_b10/summary.md) | 已完成的 13 組 RSQRT 與整數算子對照，包含折線圖及逐圖預測 |
| [`archive/q16/`](archive/q16/README.md) | 早期有誤的 Q16 實作，供歷史追溯 |

封存資料保留原始內容，JSON 和日誌中的路徑反映當時的目錄結構。重跑舊 sweep 的新產物會寫到 `reproductions/`。
