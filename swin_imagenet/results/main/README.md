# Swin-T 主線實驗

**目前的結論**　LUT 入口統一 8-bit，GELU／EXP／DIV 採 `e12b10`，RSQRT 採 `e8b10`。三個單算子的選型已完成。完整 e12 整數組合的 50,000 張結果待跑。

## 單算子結果一覽

以下各列使用相同的 50,000 張驗證圖。原生 FP32 為 **81.470% Top-1／95.768% Top-5**。每次只換一個算子，表中的張數是較大 LUT 比主線選型淨多答對的張數。

| 單獨替換 | 主線選型 | Top-1／Top-5 | 較大 LUT | Top-1／Top-5 | 較大 LUT 的 Top-1 增益 |
|---|---|---:|---|---:|---:|
| GELU | **`e12b10`** | 81.438%／95.780% | `e16b10` | 81.448%／95.758% | 5 張 |
| Softmax（EXP／DIV） | **`e12b10`** | 81.434%／95.772% | `e16b10` | 81.452%／95.780% | 9 張 |
| LayerNorm（RSQRT） | **`e8b10`** | 81.438%／95.758% | `e12b10` | 81.442%／95.760% | 2 張 |

因此三個算子都選少四段的表格往下測。下圖的星號是選定點。上排是 8-bit LUT 入口，下排是 10-bit。橫軸是 LUT 段數（e），線條顏色是係數與斷點位寬（b）。縱軸越低，分數越高；0 表示與 FP32 持平。

![三個單算子相對 FP32 的 Top-1 下降幅度，上排為 8-bit LUT 入口，下排為 10-bit](selection/accuracy_drop.png)

<details>
<summary>展開 Top-5 折線圖</summary>

![三個單算子相對 FP32 的 Top-5 下降幅度](selection/accuracy_drop_top5.png)

</details>

[72 組完整比較表](selection/comparison.csv) · [三個選定點的原始 JSON](selection/) · [FP32 基準與逐圖預測](fp32/)

## 從原始結果選定操作點

先看 [8-bit](../archive/input8/summary.md) 與 [10-bit](../archive/input10/summary.md) LUT 輸入的完整 sweep。兩套都在相同的 ImageNet-1K 驗證集上分別替換 GELU、Softmax、LayerNorm，測了 8／10／12／16 段和 b8／b10／b12。[原生 FP32 基準](fp32/baseline.json)為 **81.470% Top-1／95.768% Top-5**。

1. **先固定 8-bit LUT 輸入。** [後續組合對照](../archive/rsqrt_b10/summary.md)顯示，輸入升到 10-bit 後，在 `e16b10` 全替換組的 Top-1／Top-5 增加 0.016／0.024 pp，在 `e10b8` 全替換組則下降 0.022／0.010 pp。這些既有組合的結果支持先以資料路徑較窄的 8-bit 往下做。
2. **用單算子結果挑表。** 在 8-bit LUT 輸入下，`e12b10` 的 GELU 和 Softmax Top-1 各距 `e16b10` 5 張和 9 張，每張 LUT 可少 4 段。Softmax 的 `e10b10` Top-1 其實多 1 張，Top-5 同分。GELU 從 `e10b10` 到 `e12b10` 則多 13 張，因此採一組共用的 GELU／EXP／DIV 設定 `e12b10`。LayerNorm 採 `e8b10`，升到 `e12b10` 只多 2 張 Top-1。b12 仍有可見的個別增益，例如 GELU 的 `e12b12` 比 `e12b10` 多 16 張 Top-1，Top-5 少 5 張。這裡選 b10，取捨是較窄的係數與斷點，以及三個算子接近 FP32 的單獨替換分數。
3. **從選定點往下做整數化。** 先前 `e16b10` 原型把 Softmax、LayerNorm 都整數化後，相對同表格 LUT-core，Top-1 +0.002 pp、Top-5 −0.048 pp。這提供了下一步的量級，也顯示完整組合仍要量 Top-5。本輪會直接測所選 LUT 的完整組合，建立後續縮位寬的參考點。

## 組合替換與跨模型結果

Swin-T 先比較了 **GELU＋Softmax** 和 **GELU＋Softmax＋LayerNorm**。例如固定 8-bit LUT 入口、GELU／EXP／DIV `e16b10`，前者是 81.440%／95.782%，加入 `e8b10` RSQRT 後是 81.400%／95.756%。加入 LayerNorm 時 Top-1／Top-5 分別少 0.040／0.026 pp。完整的組別與逐圖變化見 [Swin-T 組合對照](../archive/rsqrt_b10/summary.md)。

接著看已完成的**跨模型全替換**。三個模型都用 GELU／EXP／DIV `e10b8`、RSQRT `e8b8`，在 50,000 張驗證圖上各自對照自己的原生 FP32。表中「Δ」是全替換分數減去該模型的 FP32 分數。

| 模型 | 原生 FP32 Top-1／Top-5 | 8-bit LUT 全替換 Top-1／Top-5 | 8-bit Δ Top-1／Top-5（pp） | 10-bit LUT 全替換 Top-1／Top-5 | 10-bit Δ Top-1／Top-5（pp） |
|---|---:|---:|---:|---:|---:|
| Swin-T | 81.470%／95.768% | 81.366%／95.782% | −0.104／+0.014 | 81.364%／95.776% | −0.106／+0.008 |
| Swin-S | 83.190%／96.360% | 83.212%／96.414% | +0.022／+0.054 | 83.212%／96.406% | +0.022／+0.046 |
| Swin-V2-T | 82.068%／96.132% | 82.020%／96.082% | −0.048／−0.050 | 82.022%／96.072% | −0.046／−0.060 |

這批結果顯示，同一組 LUT 全替換能在三個 backbone 上運行，三者的 Top-1 與各自 FP32 相差至多 0.106 pp。Swin-S 兩項略升，Swin-V2-T 兩項略降。這批跨模型結果對應較早的 LUT-core 設定，主線 e12 的完整整數組合目前待跑。 [8-bit 原始結果](../archive/input8/summary.md) · [10-bit 原始結果](../archive/input10/summary.md)

## 接下來的實驗順序

| 順序 | 實驗 | 完成條件 |
|---|---|---|
| 1 | **建立 e12 整數參考點。** Swin-T 預訓練權重 `IMAGENET1K_V1`，8-bit LUT 輸入，GELU／EXP／DIV `e12b10`，RSQRT `e8b10`。Softmax、LayerNorm 都整數化，保留 signed 16-bit 算子入口（F7／F6），LayerNorm 採用上界為 41-bit unsigned 的新版平方累加。 | 完成 50,000 張，報告相對 [原生 FP32](fp32/baseline.json) 的 Top-1、Top-5 和逐圖變化。保存設定、預測、日誌及飽和數。 |
| 2 | **只縮 Softmax 的中間資料路徑到 32-bit。** 沿用步驟 1 的表格、輸入位寬、捨入和 LayerNorm。按目前 e12 表格與 49 元素視窗計算，EXP 和最多 21 bits，EXP × reciprocal 的未縮放乘積上界為 23 bits。 | 核對各中間階段的位寬，包含位移、遮罩、全遮罩列及 LUT 邊界。驗證輸出與原版逐值相同。通過後把 32-bit 納入主線；只有在發現數值變動時，才另做完整準確率對照。 |
| 3（依硬體需求） | **若介面還要更窄，只測一個 Softmax 8-bit 候選。** 在減去列最大值後量化，以固定的 `[-8, 0]` EXP 區間設計量化，LayerNorm 維持 16-bit。 | 先核對遮罩和尾端截斷，再與步驟 2 逐圖配對，報告 Top-1、Top-5 及列和誤差。LayerNorm 的 41-bit 平方累加若在硬體實作中成為瓶頸，再單獨設計縮減。 |

步驟 1 的執行腳本已就緒。這組設定已用 12 張 ImageNet 驗證圖確認路徑可執行，完整分數待測。步驟 2 已有位寬推算與驗證條件，32-bit 資料路徑待實作。步驟 3 視硬體需求啟動。41-bit 是平方累加器的硬體位寬上界，現行 PyTorch 參考程式使用 int64 模擬。

## 主線執行指令

在儲存庫根目錄、具備 CUDA 的機器上執行。JSON、逐圖預測 CSV 和執行日誌會放在 `main/reference/`。

```bash
conda activate myenv
bash swin_imagenet/run_main.sh
```
