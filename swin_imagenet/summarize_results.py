"""Validate and summarize the completed 36-configuration ImageNet sweep."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


MODES = ('gelu', 'softmax', 'layernorm')
ENTRIES = (8, 10, 12, 16)
BITS = (8, 10, 12)
PER_IMAGE = {'gelu': 5720064, 'exp': 2189712, 'div': 44688, 'rsqrt': 22442}


def audit_primitives(root):
    import torch
    from ops import IntegerPWL

    rows = []
    targets = {'gelu': torch.nn.functional.gelu, 'exp': torch.exp,
               'div': torch.reciprocal, 'rsqrt': torch.rsqrt}
    for name, target in targets.items():
        for entries in ENTRIES:
            for bits in BITS:
                lut = IntegerPWL(name, entries, bits)
                p = json.loads(lut.path.read_text())
                x = torch.linspace(lut.lo, lut.hi, 1000)
                points = torch.tensor(p['point']['int_vals']) * 2.0 ** -p['point']['shift']
                k = torch.tensor([v['k'] * 2.0 ** -v['shift'] for v in p['piece']])
                b = torch.tensor([v['b'] * 2.0 ** -v['shift'] for v in p['piece']])
                index = torch.searchsorted(points, x, right=False)
                decoded = k[index] * x + b[index]
                truth = target(x)
                rows.append({'name': name, 'entries': entries, 'bits': bits,
                             'recorded_mse': p['mse'],
                             'decoded_fp32_mse': (decoded - truth).square().mean().item(),
                             'integer_q16_mse': (lut(x) - truth).square().mean().item(),
                             'lut_path': str(lut.path)})
    with (root / 'lut_audit.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--plot', action='store_true', help='Also save a PNG using matplotlib')
    parser.add_argument('--audit-primitives', action='store_true', help='Recompute exported LUT errors using PyTorch')
    args = parser.parse_args()
    root = args.results.resolve()
    baseline_path = root / 'baseline.json'
    baseline = json.loads(baseline_path.read_text())
    assert baseline['mode'] == 'baseline' and not baseline['lut_stats']
    assert baseline['module_replacements'] == 0
    assert baseline['image_count'] == 50000 and baseline['subset_first_n'] is None
    rows, manifest = [], {}
    fields = ('model', 'weights_url', 'data', 'image_count', 'subset_first_n', 'batch_size', 'device', 'torch')
    for mode, entries, bits in [('baseline', 8, 8)] + [(m, e, b) for m in MODES for e in ENTRIES for b in BITS]:
        path = root / f'{mode}.json' if (entries, bits) == (8, 8) else root / 'sweep' / f'{mode}_e{entries}b{bits}.json'
        d = json.loads(path.read_text())
        assert (d['mode'], d['entries'], d['bits']) == (mode, entries, bits), path
        assert all(d[k] == baseline[k] for k in fields), path
        assert d['module_replacements'] == {'baseline': 0, 'gelu': 12, 'softmax': 0, 'layernorm': 29}[mode], path
        assert set(d['lut_stats']) == {'baseline': set(), 'gelu': {'gelu'}, 'softmax': {'exp', 'div'}, 'layernorm': {'rsqrt'}}[mode], path
        assert 0 <= d['top1_percent'] <= d['top5_percent'] <= 100, path
        assert d['seconds'] > 0, path
        for key in ('top1_percent', 'top5_percent'):
            correct = d[key] * d['image_count'] / 100
            assert abs(correct - round(correct)) < 1e-6, path
        for name, stats in d['lut_stats'].items():
            assert stats['inputs'] == PER_IMAGE[name] * d['image_count'], path
            assert 0 <= stats['outside'] <= stats['inputs'], path
            if name != 'gelu':
                assert stats['outside'] == 0, path
            lut_path = Path(stats['path'])
            p = json.loads(lut_path.read_text())
            assert (p['func_name'], p['num_entries'], p['bits']) == (name, entries, bits), path
            manifest[str(lut_path)] = {'sha256': hashlib.sha256(lut_path.read_bytes()).hexdigest()}
        if mode == 'softmax':
            assert d['softmax_input_count'] == d['lut_stats']['exp']['inputs'], path
            assert 0 <= d['softmax_tail_count'] <= d['softmax_input_count'], path
        manifest[str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        row = {k: d[k] for k in ('mode', 'entries', 'bits', 'image_count', 'top1_percent', 'top5_percent', 'seconds')}
        row.update(top1_drop_pp=round(baseline['top1_percent'] - d['top1_percent'], 6),
                   top5_drop_pp=round(baseline['top5_percent'] - d['top5_percent'], 6),
                   top1_net_fewer_correct=round((baseline['top1_percent'] - d['top1_percent']) * d['image_count'] / 100),
                   result_file=str(path.relative_to(root)),
                   lut_paths=';'.join(v['path'] for v in d['lut_stats'].values()))
        rows.append(row)
    with (root / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Swin-T ImageNet-1K 結果統整', '',
             '37 份結果：1 組 baseline + 3 種單獨替換 × 4 種 entries × 3 種 bits。', '',
             f"Baseline Top-1 **{baseline['top1_percent']:.3f}%**，Top-5 **{baseline['top5_percent']:.3f}%**。",
             '全部使用相同權重 URL、HF validation 50,000 張、batch size 32、CUDA、PyTorch 版本；無 first-N 子集。',
             'Drop = baseline − replacement，單位為百分點（pp）；負值代表提升。', '']
    for mode in MODES:
        lines += [f'## {mode}', '', '| Entries | Bits | Top-1 (%) | Top-1 drop (pp) | Top-5 (%) | Top-5 drop (pp) |',
                  '|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['mode'] == mode:
                lines.append(f"| {r['entries']} | {r['bits']} | {r['top1_percent']:.3f} | {r['top1_drop_pp']:.3f} | {r['top5_percent']:.3f} | {r['top5_drop_pp']:.3f} |")
        lines.append('')
    lines += ['## 實驗檢查與解讀', '',
              '- 評估程式固定 IMAGENET1K_V1 及官方 transforms，eval + inference_mode，未訓練 Swin，未啟用 autocast，TF32 關閉。',
              '- GELU 替換 12 個模組；LayerNorm 替換 29 個模組；softmax 透過 F.softmax 攔截，故 module_replacements=0 正常。',
              '- 各 LUT 的全資料輸入計數符合 Swin-T 架構：每張 GELU 5,720,064、exp 2,189,712、div 44,688、rsqrt 22,442 個值。',
              '- div / rsqrt 採 paper（GQA-LUT Table 2）固定 shift：div [0.5,4) 直接查，[4,32)/[32,256)/[256,2048) 右移 3/6/9；rsqrt [0.25,4) 直接查，[4,64)/[64,1024)/[1024,16384) 右移 4/8/12。縮放後輸入涵蓋完整訓練區間，所有設定 outside=0。',
              '- 小於 LUT 下限的輸入（LayerNorm 變異數常見）以最小的 2 的次方放大（rsqrt 為偶數次方），此為本實驗補充，paper 未規定。',
              '- 整數路徑是 Q16 輸入、整數比較及 int64 乘加；輸出恢復 FP32。bits 是 LUT 係數/斷點位數，並非整個運算單元採用該位數。',
              '- softmax 的減最大值、加總、輸出乘法仍用 FP32；LayerNorm 的均值、變異數與 affine 仍用 FP32；shift 以 FP32 ldexp 模擬。',
              '- softmax 同時替換 exp 與 reciprocal，且 z < -8 的 tail 歸零、負 exp 近似值截為零；drop 包含這些處理，未分離 exp / div 貢獻。',
              '- LUT 以 MSE（絕對誤差）訓練；1/x 在 [2,4) 值小，相對誤差較大，softmax 對相對誤差敏感。',
              '- 本表 GELU 為外推版本（超出 [-4,4] 沿最外側直線），drop 主要來自外推；tail control 結果見 tail_control/。',
              '- 本表為單獨替換；組合結果見 followup/、tail_control/、small_combinations/，drop 不能相加。',
              '- 50,000 張中 0.002 pp 等於淨 1 張；逐圖比較見各 predictions.csv 與 comparison.json。',
              '- 全 validation 適合 benchmark；用它挑設定後，同一分數屬開發結果。若要最終泛化結論，需額外保留資料。',
              '- seconds 含資料讀取及 PyTorch 整數模擬成本，未設計為硬體 latency / speedup benchmark，也無硬體面積量測。', '',
              '## 建議候選', '',
              '- GELU 必須搭配 tail control（x<-4 為 0、x>4 為 x）；有 tail control 時各設定 drop 皆約 0.01–0.06 pp。',
              '- softmax：e8 的 drop 約 0.06 pp，e10 以上約 0.01–0.04 pp；LayerNorm 各設定約 0.01–0.04 pp。',
              '- 若要正式面積/誤差 trade-off，需再加入硬體成本資料與周邊運算的定點模擬。', '',
              '官方權重參考 Top-1 81.474%、Top-5 95.776%；本次 baseline 差異分別為 -0.004 / -0.008 pp。',
              '來源：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.swin_t.html', '']
    (root / 'summary.md').write_text('\n'.join(lines))
    for path in Path(__file__).resolve().parent.glob('*.py'):
        manifest[str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (root / 'audit_manifest.json').write_text(json.dumps({'scope': 'current files; not historical execution provenance', 'files': manifest}, indent=2) + '\n')
    if args.audit_primitives:
        audit_primitives(root)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
        for ax, mode in zip(axes, MODES):
            for bits in BITS:
                selected = [r for r in rows if r['mode'] == mode and r['bits'] == bits]
                ax.plot(ENTRIES, [r['top1_drop_pp'] for r in selected], marker='o', label=f'{bits} bits')
            ax.set(title=mode, xlabel='LUT entries', ylabel='Top-1 drop (percentage points)', xticks=ENTRIES)
            ax.axhline(0, color='gray', lw=.7)
            ax.grid(alpha=.25)
            ax.legend()
        fig.suptitle('Swin-T / ImageNet-1K validation (50,000 images); independent y scales')
        fig.savefig(root / 'accuracy_drop.png', dpi=180)
        plt.close(fig)
    print(f'Validated {len(rows)} runs. Saved summary.csv, summary.md, audit_manifest.json' + (', accuracy_drop.png' if args.plot else ''))


if __name__ == '__main__':
    main()
