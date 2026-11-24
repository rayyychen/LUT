# 原始 Table 1／Table 2 重訓

使用修正匯出與最佳 checkpoint 保存後的 `train.py`，重新執行 repo 原始 table 設定。
所有原始訓練參數保持一致，只新增獨立的 `output_dir`，不覆寫原始 table 產物。

- Table 1：ELU、GELU、Sigmoid、SiLU、Tanh，共 5 組，各自沿用原 entries／bits 與 MAE loss。
- Table 2：DIV、EXP、GELU、HardSwish、RSQRT，各跑 8／16 entries，皆 8-bit、MSE loss，共 10 組。
- 全部沿用 40,000 epochs pretrain、每段 5,000 epochs QAT、seed 42 及原本的範圍與其他超參數。

在 repo 根目錄與既有 Conda 環境執行：

```bash
conda activate myenv
python experiments/table_retrain/run.py
```

預設執行全部 15 組。中斷後可重跑相同指令，會沿用本資料夾內已完成的修正版結果。
只執行其中一張表：

```bash
python experiments/table_retrain/run.py --table table1
python experiments/table_retrain/run.py --table table2
```

只建立 YAML／只重新彙整：

```bash
python experiments/table_retrain/run.py --prepare-only
python experiments/table_retrain/run.py --eval-only
```

檔案全部集中在此實驗資料夾：

- `configs/{table1,table2_e8,table2_e16}/`：原 YAML 的獨立副本。
- `training/{table1,table2_e8,table2_e16}/`：新的 checkpoint、log、JSON、PNG。
- `results/comparison.csv`：新舊的 MAE／MSE，包含舊紀錄值與重新解碼匯出 LUT 後的值。
- `results/report.md`：Table 1 用 MAE、Table 2 用 MSE 的新舊比較。
- `results/nqa_lut_paper_comparison.md`：論文 Table 1／Table 2 與重訓匯出值的文字表格。
- `results/original_export_audit.csv`：原始 15 組的匯出一致性檢查，已確認 7 組的係數改變。
