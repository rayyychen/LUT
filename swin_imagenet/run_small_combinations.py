"""Evaluate two e10b8 combinations with GELU tail control and compare budgets."""
import argparse
import csv
import json
from pathlib import Path

from compare_predictions import compare, load_run
from ops import IntegerPWL
from run_tail_analysis import HERE, check_control, current_sources, ensure_control


def build_summary(baseline, baseline_rows, runs):
    comparisons = {name: compare(baseline, baseline_rows, result, rows)
                   for name, (result, rows) in runs.items()}
    increments = {}
    for name, before, after in (
            ('add_softmax_e10b8', 'gelu_e10b8', 'gelu_softmax_e10b8'),
            ('add_layernorm_e8b8', 'gelu_softmax_e10b8', 'all_e10b8'),
            ('reduce_shared_budget_e16b10_to_e10b8', 'all_e16b10', 'all_e10b8')):
        a, b = runs[before], runs[after]
        if name != 'reduce_shared_budget_e16b10_to_e10b8':
            for primitive, checksum in a[0]['lut_sha256'].items():
                if b[0]['lut_sha256'].get(primitive) != checksum:
                    raise ValueError(f'Existing LUT changed in incremental comparison: {primitive}')
        increments[name] = compare(a[0], a[1], b[0], b[1])
    return {'baseline_top1_percent': baseline['top1_percent'], 'baseline_top5_percent': baseline['top5_percent'],
            'comparisons': comparisons, 'incremental_comparisons': increments}


def plot_summary(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    names = list(summary['comparisons'])
    for ax, metric in zip(axes, ('top1', 'top5')):
        values = [summary['comparisons'][name][f'{metric}_drop_pp'] for name in names]
        ax.bar(names, values)
        ax.axhline(0, color='gray', lw=.7)
        ax.set(ylabel=f'{metric.upper()} drop (percentage points)')
        ax.tick_params(axis='x', labelrotation=20, labelsize=8)
    fig.suptitle('Swin-T: GELU tail control in every run; LayerNorm e8b8 when enabled')
    fig.savefig(output / 'combination_comparison.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=HERE / 'results')
    p.add_argument('--output-dir', type=Path, default=HERE / 'results' / 'small_combinations')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    if args.workers < 0 or (args.check_only and args.plot_only):
        p.error('workers must be nonnegative; choose at most one check/plot-only option')
    baseline, baseline_rows = load_run(args.results / 'followup' / 'baseline.json')
    if (baseline['mode'] != 'baseline' or baseline['image_count'] != 50000 or
            baseline['subset_first_n'] is not None or baseline['source_sha256'] != current_sources() or
            baseline['data'] != 'huggingface:ILSVRC/imagenet-1k:validation'):
        raise ValueError('Expected a compatible full-validation Hugging Face baseline')
    references = {'gelu_e10b8': (args.results / 'tail_control' / 'gelu_e10b8.json', 'gelu', 10, 8),
                  'all_e16b10': (args.results / 'tail_control' / 'all_asymptotic.json', 'all', 16, 10)}
    runs = {}
    for name, (path, mode, entries, bits) in references.items():
        result, rows = load_run(path)
        check_control(result, baseline, mode, entries, bits)
        compare(baseline, baseline_rows, result, rows)
        runs[name] = result, rows
    for primitive in ('gelu', 'exp', 'div'):
        IntegerPWL(primitive, 10, 8)
    IntegerPWL('rsqrt', 8, 8)
    if args.check_only:
        print('References and LUTs validated. Two planned full-validation runs:')
        print('  GELU + softmax e10b8; GELU asymptotic tails')
        print('  All operators: GELU + softmax e10b8, LayerNorm e8b8; GELU asymptotic tails')
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, mode in (('gelu_softmax_e10b8', 'gelu_softmax'), ('all_e10b8', 'all')):
        result, rows, _ = ensure_control(args.output_dir / f'{name}.json', baseline, baseline_rows,
                                         mode, 10, 8, args.workers, args.plot_only)
        runs[name] = result, rows
    summary = build_summary(baseline, baseline_rows, runs)
    summary['reference_files'] = {name: str(value[0]) for name, value in references.items()}
    (args.output_dir / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    records = []
    for name, values in summary['comparisons'].items():
        record = {'run': name, **{k: values[k] for k in ('top1_percent', 'top5_percent', 'top1_drop_pp', 'top5_drop_pp')}}
        records.append(record)
        print(f"{name}: top1={record['top1_percent']:.3f}%, drop={record['top1_drop_pp']:.3f} pp")
    with (args.output_dir / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    plot_summary(summary, args.output_dir)
    print(f'Saved predictions, logs, CSV, paired comparisons and PNG under {args.output_dir}')


if __name__ == '__main__':
    main()
