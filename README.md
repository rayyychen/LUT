# LUT 近似與 Swin-T 定點化實驗

目前驗證完成的縮位寬組合在 ImageNet-1K 的 50,000 張驗證圖上達到 **81.266% Top-1／95.614% Top-5**，相對原生 FP32 下降 **0.204／0.154 個百分點**。

| 算子 | 已驗證的縮位寬設定 | 驗證結果 |
|---|---|---|
| Softmax | 16-bit F7 入口，int32 中間運算 | 逐圖排名與 int64 版一致 |
| LayerNorm | 12-bit F5 入口，最大平方累加器上界 33 bits | 相對 16-bit F6 參考下降 0.142／0.134 個百分點 |
| GELU | 12-bit F5 入口與正尾端直通碼 | 逐圖排名與 16-bit F5 版一致，全量零飽和 |

各組都使用 **8-bit LUT 入口**。GELU／EXP／DIV 採 `e12b10`，RSQRT 採 `e8b10`。算子輸出轉回 FP32，LayerNorm 仍以 int64 模擬。 [重現方式](#重現主線實驗) · [評估程式與歷史實驗指令](swin_imagenet/README.md) · [原始結果索引](swin_imagenet/results/README.md) · [NQA-LUT 訓練](NQA-LUT/README.md)

## 單算子結果一覽

以下各列使用相同的 50,000 張驗證圖。原生 FP32 為 **81.470% Top-1／95.768% Top-5**。每次只換一個算子，表中的張數是較大 LUT 比主線選型淨多答對的張數。

| 單獨替換 | 主線選型 | Top-1／Top-5 | 較大 LUT | Top-1／Top-5 | 較大 LUT 的 Top-1 增益 |
|---|---|---:|---|---:|---:|
| GELU | **`e12b10`** | 81.438%／95.780% | `e16b10` | 81.448%／95.758% | 5 張 |
| Softmax（EXP／DIV） | **`e12b10`** | 81.434%／95.772% | `e16b10` | 81.452%／95.780% | 9 張 |
| LayerNorm（RSQRT） | **`e8b10`** | 81.438%／95.758% | `e12b10` | 81.442%／95.760% | 2 張 |

因此三個算子都選少四段的表格往下測。下圖的星號是選定點。上排是 8-bit LUT 入口，下排是 10-bit。橫軸是 LUT 段數（e），線條顏色是係數與斷點位寬（b）。縱軸越低，分數越高；0 表示與 FP32 持平。

![三個單算子相對 FP32 的 Top-1 下降幅度，上排為 8-bit LUT 入口，下排為 10-bit](swin_imagenet/results/main/selection/accuracy_drop.png)

<details>
<summary>展開 Top-5 折線圖</summary>

![三個單算子相對 FP32 的 Top-5 下降幅度](swin_imagenet/results/main/selection/accuracy_drop_top5.png)

</details>

[72 組完整比較表](swin_imagenet/results/main/selection/comparison.csv) · [三個選定點的原始 JSON](swin_imagenet/results/main/selection/) · [FP32 基準與逐圖預測](swin_imagenet/results/main/fp32/)

## 從原始結果選定操作點

先看 [8-bit](swin_imagenet/results/archive/input8/summary.md) 與 [10-bit](swin_imagenet/results/archive/input10/summary.md) LUT 輸入的完整 sweep。兩套都在相同的 ImageNet-1K 驗證集上分別替換 GELU、Softmax、LayerNorm，測了 8／10／12／16 段和 b8／b10／b12。[原生 FP32 基準](swin_imagenet/results/main/fp32/baseline.json)為 **81.470% Top-1／95.768% Top-5**。

1. **先固定 8-bit LUT 輸入。** [後續組合對照](swin_imagenet/results/archive/rsqrt_b10/summary.md)顯示，輸入升到 10-bit 後，在 `e16b10` 全替換組的 Top-1／Top-5 增加 0.016／0.024 pp，在 `e10b8` 全替換組則下降 0.022／0.010 pp。這些既有組合的結果支持先以資料路徑較窄的 8-bit 往下做。
2. **用單算子結果挑表。** 在 8-bit LUT 輸入下，`e12b10` 的 GELU 和 Softmax Top-1 各距 `e16b10` 5 張和 9 張，每張 LUT 可少 4 段。Softmax 的 `e10b10` Top-1 其實多 1 張，Top-5 同分。GELU 從 `e10b10` 到 `e12b10` 則多 13 張，因此採一組共用的 GELU／EXP／DIV 設定 `e12b10`。LayerNorm 採 `e8b10`，升到 `e12b10` 只多 2 張 Top-1。b12 仍有可見的個別增益，例如 GELU 的 `e12b12` 比 `e12b10` 多 16 張 Top-1，Top-5 少 5 張。這裡選 b10，取捨是較窄的係數與斷點，以及三個算子接近 FP32 的單獨替換分數。
3. **從選定點往下做整數化。** 先前 `e16b10` 原型把 Softmax、LayerNorm 都整數化後，相對同表格 LUT-core，Top-1 +0.002 pp、Top-5 −0.048 pp，因此完整組合也一起量測 Top-5。現在以所選 LUT 的完整整數組合建立後續縮位寬的參考點。

## 組合替換與跨模型結果

Swin-T 先比較了 **GELU＋Softmax** 和 **GELU＋Softmax＋LayerNorm**。例如固定 8-bit LUT 入口、GELU／EXP／DIV `e16b10`，前者是 81.440%／95.782%，加入 `e8b10` RSQRT 後是 81.400%／95.756%。加入 LayerNorm 時 Top-1／Top-5 分別少 0.040／0.026 pp。完整的組別與逐圖變化見 [Swin-T 組合對照](swin_imagenet/results/archive/rsqrt_b10/summary.md)。

接著看已完成的**跨模型全替換**。三個模型都用 GELU／EXP／DIV `e10b8`、RSQRT `e8b8`，在 50,000 張驗證圖上各自對照自己的原生 FP32。表中「Δ」是全替換分數減去該模型的 FP32 分數。

| 模型 | 原生 FP32 Top-1／Top-5 | 8-bit LUT 全替換 Top-1／Top-5 | 8-bit Δ Top-1／Top-5（pp） | 10-bit LUT 全替換 Top-1／Top-5 | 10-bit Δ Top-1／Top-5（pp） |
|---|---:|---:|---:|---:|---:|
| Swin-T | 81.470%／95.768% | 81.366%／95.782% | −0.104／+0.014 | 81.364%／95.776% | −0.106／+0.008 |
| Swin-S | 83.190%／96.360% | 83.212%／96.414% | +0.022／+0.054 | 83.212%／96.406% | +0.022／+0.046 |
| Swin-V2-T | 82.068%／96.132% | 82.020%／96.082% | −0.048／−0.050 | 82.022%／96.072% | −0.046／−0.060 |

這批結果顯示，同一組 LUT 全替換能在三個 backbone 上運行，三者的 Top-1 與各自 FP32 相差至多 0.106 pp。Swin-S 兩項略升，Swin-V2-T 兩項略降。這批跨模型結果對應較早的 LUT-core 設定。 [8-bit 原始結果](swin_imagenet/results/archive/input8/summary.md) · [10-bit 原始結果](swin_imagenet/results/archive/input10/summary.md)

## 主線 e12 完整整數組合

Swin-T 使用 ImageNet-1K 的 50,000 張驗證圖。Softmax 和 LayerNorm 內部整數化，算子入口都是 signed 16-bit（Softmax F7、LayerNorm F6），邊界維持 FP32，中間運算以 int64 模擬。以下 Δ 為實驗分數減去同批原生 FP32。

| 組別 | Top-1 | Top-5 | Δ Top-1／Top-5（pp） |
|---|---:|---:|---:|
| 同批原生 FP32 | 81.470% | 95.768% | — |
| 主線 e12 整數組合 | 81.396% | 95.756% | **−0.074／−0.012** |

| 逐圖配對 | 對 → 錯 | 錯 → 對 | 淨變動 |
|---|---:|---:|---:|
| Top-1 | 213 | 176 | −37 張 |
| Top-5 | 81 | 75 | −6 張 |

共有 649 張（1.298%）的首選類別變了。兩組逐圖預測的 SHA-256、索引、標籤和準確率皆已核對。同批 FP32 與先前基準的逐圖預測檔位元組完全一致，主線已合併為一份基準，並採用這次補跑的執行紀錄。 [同批 FP32](swin_imagenet/results/main/fp32/baseline.json) · [主線原始結果](swin_imagenet/results/main/reference/result.json) · [逐圖配對統計](swin_imagenet/results/main/reference/comparison.json)

- **與前一版 e16 整數組合相比**，Top-1 從 81.402% 到 81.396%（−0.006 pp，淨少 3 張），Top-5 從 95.708% 到 95.756%（+0.048 pp，淨多 24 張）。GELU／EXP／DIV 的 LUT 都各少四段，LayerNorm 同時換用了新版平方累加公式。這組比較支持用 e12 往下做，分數差異對應整套設定。 [e16 原始結果](swin_imagenet/results/archive/rsqrt_b10/input8/fixed_both.json)
- **算子入口與 LUT 入口各自統計。** Softmax 和 29 個 LayerNorm 的 16-bit 入口都零飽和。四張 LUT 的 `outside` 計數均為 0，8-bit 量化仍有端點飽和，例如 DIV 約 0.115%。Softmax 約 22.344 億列，列和距 1 的平均絕對誤差是 0.005365，最大 0.022016。LayerNorm 最大的平方累加器設計上界是 unsigned 41-bit。 [主線原始結果](swin_imagenet/results/main/reference/result.json)

## Softmax 縮位寬結果

兩個新設定各跑完同一套 50,000 張，沿用相同的 LUT、LayerNorm 與 Q24 輸出。下表的 Δ 以 e12 整數參考為準。

| Softmax 設定 | Top-1 | Top-5 | Δ Top-1／Top-5（pp） |
|---|---:|---:|---:|
| 16-bit F7 輸入、int64 中間運算 | 81.396% | 95.756% | — |
| 16-bit F7 輸入、int32 中間運算 | **81.396%** | **95.756%** | 0.000／0.000 |
| 減最大值後 8-bit F4、int32 中間運算 | 81.354% | 95.750% | −0.042／−0.006 |

- **32-bit 等值組**的 50,000 張 Top-5 排名檔與 int64 版位元組完全一致，因此兩組共用一份預測檔。Softmax 算術與 EXP／DIV LUT 使用 int32，統計計數器使用 int64。 [32-bit 結果](swin_imagenet/results/main/int32/result.json)
- **8-bit F4 組**在 FP32 邊界先減去列最大值，再量化 `[-8, 0]` 內的差值。相對同機的 32-bit F7 組，214 張首選類別改變。Top-1 有 75 張對→錯、54 張錯→對，淨少 21 張；Top-5 有 33 張對→錯、30 張錯→對，淨少 3 張。兩組列和平均絕對誤差取六位小數都是 0.005365。對原生 FP32，F4 的 Top-1／Top-5 分別下降 0.116／0.018 pp。 [F4 結果](swin_imagenet/results/main/f4/result.json) · [F4 逐圖預測](swin_imagenet/results/main/f4/result.predictions.csv)

### 32-bit 位寬驗證

目前 e12 表格與 49 元素視窗下，枚舉 F7 的有效 EXP 輸入碼與所有可能分母的整數區間，得到這幾個非負中間值的保守上界。列內所有機率共用同一個倒數與縮放位移，利用這點可以直接對列和設上界，再計入每一項的捨入誤差。

| Softmax 階段 | 整數上界 | 可容納上界的 unsigned 位寬 |
|---|---:|---:|
| F15 EXP 累加 | 1,596,224 | 21 bits |
| EXP × 倒數（重新縮放前） | 8,339,456 | 23 bits |
| Q24 機率碼列和（含捨入） | 17,049,611 | 25 bits |

第一輪以 signed 32-bit 驗證等值。已枚舉 1,025 個有效 EXP 差值碼與 1,563,649 個分母碼，兩種位寬的 LUT 結果和縮放位移都相同。CUDA 上另取 64 張分散在驗證集各處的影像，96 次 attention 呼叫的 Softmax 整數機率碼與兩版模型的 logits 都完全相同。若硬體針對各階段配置暫存器，可用表中的 unsigned 位寬作為設計起點。LayerNorm 的 41-bit 平方累加先維持。

## LayerNorm 12-bit 入口

固定主線的 Softmax、LUT、F24 變異數與 epsilon，只把 LayerNorm 的 signed 入口由 16-bit 降到 12-bit。量化步長仍為 1/64，可表示範圍縮到 −32 至 31.984375。最大 1,536 通道的平方累加器設計上界由 41 降到 33 個 unsigned bits，其餘 28 層降到 29–32 bits。LayerNorm 仍用 int64 進行軟體模擬。

| Swin-T，50,000 張 | Top-1 | Top-5 | 相對主線 Δ（百分點） |
|---|---:|---:|---:|
| 16-bit F6 主線 | 81.396% | 95.756% | — |
| 12-bit F6 | 79.942% | 94.562% | −1.454／−1.194 |
| 12-bit F5 | 81.254% | 95.622% | −0.142／−0.134 |

- **逐圖變動。** Top-1 有 1,637 張對→錯、910 張錯→對，淨少 727 張。Top-5 有 816 張對→錯、219 張錯→對，淨少 597 張。相對原生 FP32 分別下降 1.528／1.206 個百分點。 [逐圖配對統計](swin_imagenet/results/main/layernorm12/comparison.json)
- **入口飽和。** 全模型有 0.0279% 的 LayerNorm 輸入飽和，主要集中在後段。最後的 `norm` 與 `features.6.norm` 分別達 0.6691% 和 0.6366%，合計占全部飽和值約七成。另取 64 張影像，29 層的 12-bit 輸出碼都與先裁切到相同範圍的 16-bit 路徑一致。 [各層完整統計](swin_imagenet/results/main/layernorm12/result.json)

### 12-bit F5

F5 把可表示範圍擴到 −64 至 63.96875，量化步長從 1/64 變為 1/32。F14 平均值、F24 變異數和 epsilon 沿用主線設定，平方累加器的保守上界維持 **33 bits**。軟體仍以 int64 模擬 LayerNorm。

- **64 張 CUDA 小測。** 從驗證集索引 0 開始，每隔 782 張取一張。將同一層的輸入先捨入並裁切到 F5 格式，再送進 16-bit 參考路徑，29 層的輸出和 F5 路徑一致。F5 的飽和值總數與兩個主要飽和層各至少減半，再進入全量驗證。
- **全量的入口飽和。** 12-bit F6 到 F5，全模型的 LayerNorm 入口飽和率從 0.0279% 降到 0.00612%，飽和值減少 78.1%。`features.6.norm` 從 0.6366% 降到 0.1359%，最後的 `norm` 從 0.6691% 降到 0.1607%。 [F5 各層統計](swin_imagenet/results/main/layernorm12_f5/result.json)
- **全量的逐圖變動。** 相對 12-bit F6，F5 淨多答對 656 張 Top-1 和 530 張 Top-5。相對 16-bit 主線，Top-1 有 514 張對→錯、443 張錯→對，淨少 71 張；Top-5 淨少 67 張。F5 是目前表現較好的 33-bit 候選，預設仍保留 16-bit F6。 [F5 逐圖配對統計](swin_imagenet/results/main/layernorm12_f5/comparison.json)

## GELU 16-bit F5 入口與整數尾端

沿用 LayerNorm 12-bit F5 和 Softmax 16-bit F7／int32。GELU 先量化成 signed 16-bit F5，再用整數碼判斷尾端。小於 −4 的值歸零，大於 +4 的值保留輸入碼，`[-4, 4]` 使用原本的 `e12b10` LUT 和 8-bit F5 入口。落在邊界附近的值按捨入後的碼選分支。算子輸出轉回 FP32 供下一層使用。

| Swin-T，50,000 張 | Top-1 | Top-5 | 相對 FP32 GELU 入口 Δ（百分點） |
|---|---:|---:|---:|
| LayerNorm F5，GELU FP32 入口 | 81.254% | 95.622% | — |
| LayerNorm F5，GELU 16-bit F5 入口 | 81.266% | 95.614% | +0.012／−0.008 |

- **入口飽和。** 全量 2,860.032 億個 GELU 輸入的 16-bit 量化零飽和，約 1.65 億個值走正尾端直通。64 張 CUDA 小測中，12 層的整數路徑都與先量化到 F5 再走原 GELU 的輸出一致。相對原始輸入直接走原 GELU，小測的最大單值差異為 0.050768，兩組首選類別全數一致。 [GELU 各層統計](swin_imagenet/results/main/gelu16_f5/result.json)
- **逐圖變動。** 相對 GELU FP32 入口組，270 張的首選類別改變，Top-1 淨多答對 6 張，Top-5 淨少 4 張。整套組合距原生 FP32 為 −0.204／−0.154 個百分點。 [GELU 逐圖配對統計](swin_imagenet/results/main/gelu16_f5/comparison.json)

### GELU 12-bit F5

保持 F5 的 1/32 步長、8-bit LUT 和其餘算子設定，將 GELU 入口與正尾端直通碼從 16 縮到 12 bits。50,000 張的 Top-5 排名檔與 16-bit 組位元組完全一致，因此共用一份預測檔。兩組 Top-1／Top-5 同為 **81.266%／95.614%**。另在 64 張 CUDA 小測中，兩組模型的 logits 逐值一致。 [逐圖比較](swin_imagenet/results/main/gelu12_f5/comparison.json)

全量 2,860.032 億個 GELU 輸入在 signed 12-bit F5 下零飽和。最大正輸入 **49.124** 出現在 `features.5.5.mlp.1`，距 12-bit 上限 **63.96875** 還有約 **14.845**，且超過 11-bit F5 的上限 **31.96875**。因此 12-bit F5 可作為目前這套組合的硬體入口與直通路徑規格。LUT 中心輸出仍有分段尺度，與正尾端合併成單一輸出格式的位寬需另外驗證。 [各層最大值與飽和統計](swin_imagenet/results/main/gelu12_f5/result.json)

## 重現主線實驗

在 repo 根目錄使用已有的 Conda 環境與 CUDA。用新的輸出目錄保留已提交的實驗結果。

```bash
conda activate myenv
OUTPUT_DIR=swin_imagenet/results/reproductions/main/gelu12_f5 bash swin_imagenet/run_main.sh gelu12_f5
```

更換指令中的實驗名稱和輸出目錄即可重跑其他設定。

| 實驗名稱 | 設定 |
|---|---|
| `reference` | e12 組合，Softmax 與 LayerNorm 以 int64 模擬 |
| `int32`、`f4` | Softmax 縮位寬，LayerNorm 16-bit F6 |
| `layernorm12`、`layernorm12_f5` | LayerNorm 12-bit F6／F5，Softmax F7／int32 |
| `gelu16_f5`、`gelu12_f5` | GELU 16-bit／12-bit F5，LayerNorm 12-bit F5，Softmax F7／int32 |
