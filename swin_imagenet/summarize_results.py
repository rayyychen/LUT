"""Validate and summarize the Swin ImageNet sweep, combinations and cross-model runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


MODES = ('gelu', 'softmax', 'layernorm')
ENTRIES = (8, 10, 12, 16)
BITS = (8, 10, 12)
PER_IMAGE = {'gelu': 5720064, 'exp': 2189712, 'div': 44688, 'rsqrt': 22442}


def audit_primitives(root, input_bits):
    import torch
    from ops import IntegerPWL

    rows = []
    targets = {'gelu': torch.nn.functional.gelu, 'exp': torch.exp,
               'div': torch.reciprocal, 'rsqrt': torch.rsqrt}
    for name, target in targets.items():
        for entries in ENTRIES:
            for bits in BITS:
                lut = IntegerPWL(name, entries, bits, input_bits=input_bits)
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
                             'input_bits': input_bits, 'input_shift': lut.input_shift,
                             'input_signed': lut.input_signed,
                             'integer_mse': (lut(x) - truth).square().mean().item(),
                             'lut_path': str(lut.path)})
    with (root / 'lut_audit.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



def transition_text(c):
    t = c['top1_transitions']
    return f"{t['correct_to_wrong']} / {t['wrong_to_correct']}"


def combination_lines(root, baseline):
    path = root / 'combinations' / 'comparison.json'
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    lines = ['## 組合替換（GELU tail control；rsqrt 固定 e8b8）', '',
             '| Mode | GELU/exp/div | Top-1 (%) | Top-1 drop (pp) | Top-5 (%) | Top-5 drop (pp) | 對→錯 / 錯→對 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for c in data['comparisons']:
        lines.append(f"| {c['mode']} | e{c['entries']}b{c['bits']} | {c['top1_percent']:.3f} | {c['top1_drop_pp']:.3f} | "
                     f"{c['top5_percent']:.3f} | {c['top5_drop_pp']:.3f} | {transition_text(c)} |")
    for name, c in data['incremental_comparisons'].items():
        lines.append(f"\n加入 LayerNorm（{name.removeprefix('add_layernorm_')}）：Top-1 再下降 {c['top1_drop_pp']:+.3f} pp（負值為提升），"
                     f"對→錯 / 錯→對 = {transition_text(c)}。")
    return lines + ['']


def other_swin_lines(root):
    """All-three replacement (GELU/exp/div e10b8, rsqrt e8b8) for Swin-T and every other model run."""
    rows = []
    combinations = root / 'combinations' / 'comparison.json'
    if combinations.exists():
        rows += [('swin_t', c) for c in json.loads(combinations.read_text())['comparisons']
                 if (c['mode'], c['entries'], c['bits']) == ('all', 10, 8)]
    for path in sorted((root / 'other_swin').glob('*/e10b8/comparison.json')):
        rows.append((path.parent.parent.name, json.loads(path.read_text())))
    if not rows:
        return []
    lines = ['## 不同 Swin 模型（三個單元全替換，GELU/exp/div e10b8、rsqrt e8b8）', '',
             '| Model | Baseline Top-1 (%) | 替換後 Top-1 (%) | Top-1 drop (pp) | Top-5 drop (pp) | 對→錯 / 錯→對 |',
             '|---|---:|---:|---:|---:|---:|']
    for model, c in rows:
        lines.append(f"| {model} | {c['top1_percent'] + c['top1_drop_pp']:.3f} | {c['top1_percent']:.3f} | "
                     f"{c['top1_drop_pp']:.3f} | {c['top5_drop_pp']:.3f} | {transition_text(c)} |")
    return lines + ['', 'swin_t 與上方組合替換表的 all e10b8 為同一份結果；每個模型只與自己的 baseline 比較。', '']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path,
                        default=Path(__file__).resolve().parent / 'results' / 'reproductions' / 'input8')
    parser.add_argument('--plot', action='store_true', help='Also save a PNG using matplotlib')
    parser.add_argument('--audit-primitives', action='store_true', help='Recompute exported LUT errors using PyTorch')
    args = parser.parse_args()
    root = args.results.resolve()
    baseline_path = root / 'baseline.json'
    baseline = json.loads(baseline_path.read_text())
    input_bits = baseline['input_bits']
    assert baseline['mode'] == 'baseline' and not baseline['lut_stats']
    assert baseline['module_replacements'] == 0
    assert baseline['image_count'] == 50000 and baseline['subset_first_n'] is None
    rows, manifest = [], {}
    fields = ('model', 'weights_url', 'data', 'image_count', 'subset_first_n', 'batch_size', 'device', 'torch',
              'input_bits')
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
            # GELU tail control and div/rsqrt shifts keep every LUT input inside its trained range.
            assert stats['outside'] == 0, path
            lut_path = Path(stats['path'])
            p = json.loads(lut_path.read_text())
            assert (p['func_name'], p['num_entries'], p['bits']) == (name, entries, bits), path
            manifest[str(lut_path)] = {'sha256': hashlib.sha256(lut_path.read_bytes()).hexdigest()}
        if mode == 'softmax':
            assert d['softmax_input_count'] == d['lut_stats']['exp']['inputs'], path
            assert 0 <= d['softmax_tail_count'] <= d['softmax_input_count'], path
        manifest[str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        row = {k: d[k] for k in ('mode', 'entries', 'bits', 'input_bits', 'image_count', 'top1_percent', 'top5_percent', 'seconds')}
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
    lines += combination_lines(root, baseline) + other_swin_lines(root)
    ranges = {mode: [r['top1_drop_pp'] for r in rows if r['mode'] == mode] for mode in MODES}
    lines += ['## 實驗設定與解讀', '',
              '- 評估程式固定 IMAGENET1K_V1 及官方 transforms，eval + inference_mode，未訓練 Swin，未啟用 autocast，TF32 關閉。',
              '- GELU 替換 12 個模組；LayerNorm 替換 29 個模組；softmax 透過 F.softmax 攔截，故 module_replacements=0 正常。',
              '- 各 LUT 的全資料輸入計數符合 Swin-T 架構：每張 GELU 5,720,064、exp 2,189,712、div 44,688、rsqrt 22,442 個值。',
              '- GELU 採 tail control：[-4,4] 內查 LUT，x<-4 輸出 0，x>4 輸出 x；`gelu_raw_tail_counts` 記錄原始輸入落在兩端的數量。',
              '- div / rsqrt 採 paper（GQA-LUT Table 2）固定 shift：div [0.5,4) 直接查，[4,32)/[32,256)/[256,2048) 右移 3/6/9；rsqrt [0.25,4) 直接查，[4,64)/[64,1024)/[1024,16384) 右移 4/8/12。',
              '- 小於 LUT 下限的輸入（LayerNorm 變異數常見）以最小的 2 的次方放大（rsqrt 為偶數次方），此為本實驗補充，paper 未規定。',
              '- 所有 LUT 的輸入都落在訓練區間內（outside=0，已逐一檢查）。',
              f'- LUT 輸入為 {input_bits}-bit 定點。GELU、EXP 用有號，DIV、RSQRT 用無號。輸入等於斷點時選左段，乘積右移後加截距，輸出在算子邊界依每段尺度轉為 FP32。bits 是 LUT 係數與斷點的位數。',
              '- softmax 的減最大值、加總、輸出乘法仍用 FP32；LayerNorm 的均值、變異數與 affine 仍用 FP32；shift 以 FP32 ldexp 模擬。',
              '- softmax 同時替換 exp 與 reciprocal，且 z < -8 的 tail 歸零、負 exp 近似值截為零；drop 包含這些處理，未分離 exp / div 貢獻。',
              '- 單獨替換的 drop 不能相加；組合結果需看組合實驗。50,000 張中 0.002 pp 等於淨 1 張。',
              '- 全 validation 適合 benchmark；用它挑設定後，同一分數屬開發結果。若要最終泛化結論，需額外保留資料。',
              '- seconds 含資料讀取及 PyTorch 整數模擬成本，不是硬體 latency，也無硬體面積量測。', '',
              '## 各單元 Top-1 drop 範圍（12 種設定）', '']
    lines += [f'- {mode}：{min(v):.3f} – {max(v):.3f} pp' for mode, v in ranges.items()]
    lines += ['', f"官方權重參考 Top-1 81.474%、Top-5 95.776%；本次 baseline 差異分別為 "
              f"{baseline['top1_percent'] - 81.474:+.3f} / {baseline['top5_percent'] - 95.776:+.3f} pp。",
              '來源：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.swin_t.html', '']
    (root / 'summary.md').write_text('\n'.join(lines))
    for path in Path(__file__).resolve().parent.glob('*.py'):
        manifest[str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (root / 'audit_manifest.json').write_text(json.dumps({'scope': 'current files; not historical execution provenance', 'files': manifest}, indent=2) + '\n')
    if args.audit_primitives:
        audit_primitives(root, input_bits)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for metric, label, filename in (('top1', 'Top-1', 'accuracy_drop.png'),
                                        ('top5', 'Top-5', 'accuracy_drop_top5.png')):
            fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
            for ax, mode in zip(axes, MODES):
                for bits in BITS:
                    selected = [r for r in rows if r['mode'] == mode and r['bits'] == bits]
                    ax.plot(ENTRIES, [r[f'{metric}_drop_pp'] for r in selected], marker='o', label=f'{bits} bits')
                ax.set(title=mode, xlabel='LUT entries', ylabel=f'{label} drop (percentage points)', xticks=ENTRIES)
                ax.axhline(0, color='gray', lw=.7)
                ax.grid(alpha=.25)
                ax.legend()
            fig.suptitle(f'Swin-T / ImageNet-1K validation (50,000 images): {label} drop; independent y scales')
            fig.savefig(root / filename, dpi=180)
            plt.close(fig)
    print(f'Validated {len(rows)} runs. Saved summary.csv, summary.md, audit_manifest.json'
          + (', accuracy_drop.png, accuracy_drop_top5.png' if args.plot else ''))


if __name__ == '__main__':
    main()
