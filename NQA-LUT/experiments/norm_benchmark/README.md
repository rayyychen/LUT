# Softmax / LayerNorm LUT 實驗

目前只保留修正後重新訓練的結果，統一使用 `configs/`、`training/`、`results/`。
舊版訓練產物、舊結果與新舊比較／診斷檔已移除，不再使用 `_fixed` 路徑。

## 設定與訓練流程

- Primitive：GELU、EXP、DIV（1/x）、RSQRT（1/sqrt(x)）。
- bits：8、10、12；entries：8、10、12、16，共 48 組 LUT 設定。
- 沿用原 repo 的 MSE loss、40,000 epochs pretrain、每段 5,000 epochs QAT 與 seed 42。
- 新訓練的 `output_dir` 指向本實驗的 `training/`；GELU 的 8-bit／8、16 entries
  直接沿用 `experiments/table_retrain/training/table2_e8/gelu/` 與 `table2_e16/gelu/` 的修正版結果。
- pretrain 獨立複製產生最低 total loss 的權重，在 optimizer 更新之前保存。
- QAT 保存選中的整數值與 shift，匯出直接沿用並驗證與模型數值一致。
- 新 QAT checkpoint 包含整數值與 shift buffers；JSON 的 `quantization_version` 為 2。

## 執行

在 repo 根目錄使用既有 Conda 環境：

```bash
conda activate myenv
python experiments/norm_benchmark/benchmark.py
```

上述指令沿用已完成的 36 組 EXP／DIV／RSQRT 與 2 組 GELU，只訓練缺少的
10 組 GELU。每組沿用原 Table 2 的 MSE、[-4, 4] 範圍、40,000 epochs pretrain
與每段 5,000 epochs QAT。完成後會更新全部 48 組 primitive 指標與 2×2 PNG，
並重新評估 Softmax／LayerNorm。中斷後重跑相同指令即可沿用已完成的設定。

全部訓練完成後，只重新評估：

```bash
python experiments/norm_benchmark/benchmark.py --eval-only
```

若要明確重新訓練某一組，直接使用原訓練入口（會覆寫該組現有產物）：

```bash
python train.py --config experiments/norm_benchmark/configs/div/e12b8.yaml
```

修改 YAML 後若結果 metadata 不符，批次程式會報錯。

## 目前產物

- `configs/{gelu,exp,div,rsqrt}/e{entries}b{bits}.yaml`：48 份訓練設定。
- `training/{gelu,exp,div,rsqrt}/e{entries}b{bits}/`：checkpoint、log、JSON 與 PNG；
  其中已有兩組 GELU 的產物位置依 YAML 指向 `table_retrain/`。
- `results/lut_errors.csv`：從實際匯出 LUT 重算的 primitive MAE／MSE，以及 pretrain MSE。
- `results/metrics.csv`：1,872 筆 operator 逐案例／消融版本指標。
- `results/report.md`：組合運算誤差摘要。
- `results/settings.json`：評估與訓練設定。
- `results/primitive_mse.png`、`primitive_mae.png`：primitive 誤差圖。
- `results/error_heatmaps.png`：組合運算 bits × entries 誤差圖。
## 評估定義

輸入、乘加、統計量及輸出維持 FP32；只有 LUT breakpoint、斜率與截距依 bits 量化。
評估解碼 JSON 的整數參數與 shift，不模擬整數 overflow。

Primitive 在各函數指定範圍內均勻取 1,000 點，以 FP32 target function 作為參考。
Softmax／LayerNorm 使用同一份 FP32 輸入轉為 FP64 計算 reference。
報告是每個案例 RMSE 的等權平均；資料為合成輸入，尚未衡量真實模型準確率。

Softmax 先減最大值，exp 小於 -8 截成 0，範圍內負 exp 近似也截成 0。
測試長度 128／512／2048，包含 spread 0／1／4 與半數 masked，共 12 案例。
比較 FP32、只截尾端、只換 EXP、只換 DIV、EXP＋DIV，以及動態 scaling 對照。

LayerNorm 先減平均，再計算中心化平方的平均作為 variance，加 epsilon=1e-5 後做 RSQRT。
gamma=1、beta=0；維度 128／768、平均 0／16、標準差 0／0.001／0.1／1／8／64，共 24 案例。
每個案例預設 64 rows，資料 seed 43；可用 `--rows` 和 `--data-seed` 調整。

## Scaling

固定區間主設定採 DIV 大輸入 shift 3／6／9：256 以上輸入除以 512，LUT 輸出也除以 512 還原。
第三段依本實驗假設，將 GQA-LUT Table 2 重複的 shift 6 視為筆誤並改成 9。
RSQRT 採 shift 4／8／12；小於 LUT 下限的正輸入額外使用 power-of-two 放大，RSQRT 使用偶數位 shift。

縮放後若仍超出 LUT 範圍會報錯，不外插或 clamp。固定區間 DIV 可處理至 2048，RSQRT 至 16384。
動態對照版本則對所有正輸入使用 power-of-two scaling 搬回 LUT 範圍。
CSV 保留原始／縮放輸入範圍、區間歸屬與範圍外比例。

## 繪圖與測試

重新產生 primitive 圖，只輸出 PNG：

```bash
python experiments/norm_benchmark/plot_primitives.py
```

每張圖以 2×2 排列 GELU、EXP、DIV、RSQRT，橫軸為 entries，曲線區分 bits；
縱軸使用對數刻度，各子圖尺度獨立。若 primitive CSV 沒有 GELU，繪圖程式會讀取
`experiments/table_retrain/results/comparison.csv` 的修正版 Table 2 結果。
若 GELU 尚未補齊，圖中會標示可用資料範圍；完整批次訓練後，四個子圖皆有
8／10／12 bits × 8／10／12／16 entries 的相同設定。

```bash
python -m unittest discover -s experiments/norm_benchmark/tests -p 'test_*.py'
```

測試涵蓋 scaling、原始匯出格式、mask／常數輸入，以及修正後的匯出與 checkpoint 保存。
訓練回歸測試僅使用臨時檔案和 1～3 步小型測試，不執行完整實驗。
