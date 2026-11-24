"""Evaluate GELU tail control and compare it with the extrapolating sweep."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from compare_predictions import compare, load_run
from ops import IntegerPWL


HERE = Path(__file__).resolve().parent
ENTRIES = (8, 10, 12, 16)
BITS = (8, 10, 12)


def current_sources():
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in ('evaluate.py', 'ops.py')}


def check_control(result, baseline, mode, entries, bits):
    if mode not in ('gelu', 'gelu_softmax', 'all'):
        raise ValueError(f'Unsupported tail-control mode: {mode}')
    expected = {'mode': mode, 'entries': entries, 'bits': bits, 'gelu_tail': 'asymptotic',
                'ln_entries': 8, 'ln_bits': 8, 'image_count': 50000, 'subset_first_n': None,
                'source_sha256': current_sources()}
    for key, value in expected.items():
        if key not in result or result[key] != value:
            raise ValueError(f'Controlled result has incorrect {key}: expected {value}')
    for key in ('model', 'weights_url', 'data', 'dataset_fingerprint', 'preprocessing',
                'torch', 'torchvision', 'device', 'batch_size', 'arithmetic'):
        if key not in result or result[key] != baseline[key]:
            raise ValueError(f'Controlled result differs from baseline: {key}')
    counts = {'gelu': 5720064}
    if mode in ('gelu_softmax', 'all'):
        counts.update(exp=2189712, div=44688)
    if mode == 'all':
        counts.update(rsqrt=22442)
    if set(result['lut_stats']) != set(counts):
        raise ValueError('Unexpected primitive set')
    for name, count in counts.items():
        e, b = (8, 8) if name == 'rsqrt' else (entries, bits)
        lut = IntegerPWL(name, e, b)
        checksum = hashlib.sha256(lut.path.read_bytes()).hexdigest()
        if result['lut_sha256'].get(name) != checksum:
            raise ValueError(f'Controlled result uses a different LUT: {name}')
        stats = result['lut_stats'][name]
        if stats['inputs'] != count * 50000 or stats['outside'] != 0:
            raise ValueError(f'Unexpected LUT count or range violation: {name}')
    expected_replacements = {'gelu': 12, 'layernorm': 29 if mode == 'all' else 0,
                             'softmax_function_override': mode in ('gelu_softmax', 'all')}
    if result['replacement_counts'] != expected_replacements:
        raise ValueError('Incomplete module replacement')


def sweep_path(root, mode, entries, bits):
    return root / f'{mode}.json' if (entries, bits) == (8, 8) else root / 'sweep' / f'{mode}_e{entries}b{bits}.json'


def check_sweep(result, baseline, mode, entries, bits):
    for key in ('model', 'weights_url', 'data', 'image_count', 'subset_first_n', 'batch_size', 'device', 'torch'):
        if result[key] != baseline[key]:
            raise ValueError(f'Sweep result differs from baseline: {key}')
    if (result['mode'], result['entries'], result['bits']) != (mode, entries, bits):
        raise ValueError('Sweep configuration mismatch')
    if mode == 'gelu':
        path = IntegerPWL('gelu', entries, bits).path
        if Path(result['lut_stats']['gelu']['path']).resolve() != path.resolve():
            raise ValueError('Sweep GELU LUT path differs from current lookup')


def execute(command, log_path):
    print('Running:', ' '.join(map(str, command)), flush=True)
    with log_path.open('w') as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
            if process.wait():
                raise RuntimeError(f'Evaluation failed; see {log_path}')


def ensure_control(path, baseline, baseline_rows, mode, entries, bits, workers, plot_only):
    if not path.exists():
        if plot_only:
            raise FileNotFoundError(f'Missing completed result: {path}; run without --plot-only first')
        command = [sys.executable, str(HERE / 'evaluate.py'), '--huggingface', '--device', baseline['device'],
                   '--mode', mode, '--entries', str(entries), '--bits', str(bits), '--gelu-tail', 'asymptotic',
                   '--ln-entries', '8', '--ln-bits', '8', '--batch-size', str(baseline['batch_size']),
                   '--workers', str(workers), '--save-predictions', '--output', str(path)]
        execute(command, path.with_suffix('.log'))
    else:
        print(f'Checking existing result: {path}', flush=True)
    result, rows = load_run(path)
    check_control(result, baseline, mode, entries, bits)
    comparison = compare(baseline, baseline_rows, result, rows)
    return result, rows, comparison


def plot_results(rows, sweep, baseline, combined_rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = dict(zip(BITS, ('tab:blue', 'tab:orange', 'tab:green')))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, metric in zip(axes, ('top1', 'top5')):
        for bits in BITS:
            selected = [r for r in rows if r['bits'] == bits]
            ax.plot(ENTRIES, [r[f'extrapolate_{metric}_drop_pp'] for r in selected], '--o',
                    color=colors[bits], label=f'{bits} bits: extrapolation')
            ax.plot(ENTRIES, [r[f'controlled_{metric}_drop_pp'] for r in selected], '-s',
                    color=colors[bits], label=f'{bits} bits: tail control')
        ax.set(xlabel='LUT entries', ylabel=f'{metric.upper()} drop (percentage points)', xticks=ENTRIES)
        ax.axhline(0, color='gray', lw=.7)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle('GELU: identical exported tables; extrapolation vs tail control')
    fig.savefig(output / 'gelu_tail_comparison.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, mode in zip(axes, ('gelu', 'softmax', 'layernorm')):
        for bits in BITS:
            values = ([r['controlled_top1_drop_pp'] for r in rows if r['bits'] == bits] if mode == 'gelu'
                      else [baseline['top1_percent'] - sweep[(mode, e, bits)]['top1_percent'] for e in ENTRIES])
            ax.plot(ENTRIES, values, '-o', color=colors[bits], label=f'{bits} bits')
        ax.set(title='GELU (tail control)' if mode == 'gelu' else mode,
               xlabel='LUT entries', ylabel='Top-1 drop (percentage points)', xticks=ENTRIES)
        ax.axhline(0, color='gray', lw=.7)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Swin-T / 50,000 validation images; independent y scales\nSoftmax and LayerNorm use single-operator sweep results')
    fig.savefig(output / 'accuracy_drop_tail_control.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.bar([r['run'] for r in combined_rows], [r['top1_drop_pp'] for r in combined_rows])
    ax.axhline(0, color='gray', lw=.7)
    ax.set(ylabel='Top-1 drop (percentage points)', title='GELU e16b10 / softmax e16b10 / LayerNorm e8b8')
    ax.tick_params(axis='x', labelsize=8)
    fig.savefig(output / 'combined_tail_comparison.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=HERE / 'results')
    p.add_argument('--reference-dir', type=Path, default=HERE / 'results' / 'followup')
    p.add_argument('--output-dir', type=Path, default=HERE / 'results' / 'tail_control')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--plot-only', action='store_true', help='Validate completed runs and regenerate figures; no inference')
    p.add_argument('--check-only', action='store_true', help='Validate references and list jobs; no inference or writes')
    args = p.parse_args()
    if args.workers < 0 or (args.plot_only and args.check_only):
        p.error('workers must be nonnegative; choose at most one of --plot-only / --check-only')
    baseline, baseline_rows = load_run(args.reference_dir / 'baseline.json')
    if baseline['mode'] != 'baseline' or baseline['image_count'] != 50000 or baseline['subset_first_n'] is not None:
        raise ValueError('Expected full-validation baseline')
    if baseline['source_sha256'] != current_sources():
        raise ValueError('evaluate.py/ops.py changed since baseline; create matching reference runs first')
    if baseline['data'] != 'huggingface:ILSVRC/imagenet-1k:validation':
        raise ValueError('This runner uses the Hugging Face validation source')
    sweep = {}
    for mode in ('gelu', 'softmax', 'layernorm'):
        for e in ENTRIES:
            for bits in BITS:
                result = json.loads(sweep_path(args.results, mode, e, bits).read_text())
                check_sweep(result, baseline, mode, e, bits)
                sweep[(mode, e, bits)] = result
    # Validate all tables before starting any long inference run.
    for e in ENTRIES:
        for bits in BITS:
            IntegerPWL('gelu', e, bits)
    for name in ('exp', 'div'):
        IntegerPWL(name, 16, 10)
    IntegerPWL('rsqrt', 8, 8)
    reference_all, reference_all_rows = load_run(args.reference_dir / 'all.json')
    reference_gelu, reference_gelu_rows = load_run(args.reference_dir / 'gelu.json')
    for result, predictions, mode in ((reference_all, reference_all_rows, 'all'),
                                      (reference_gelu, reference_gelu_rows, 'gelu')):
        if result['mode'] != mode or result['gelu_tail'] != 'extrapolate' or (result['entries'], result['bits']) != (16, 10):
            raise ValueError(f'Unexpected reference configuration: {mode}')
        if mode == 'all' and (result['ln_entries'], result['ln_bits']) != (8, 8):
            raise ValueError('Expected rsqrt e8b8 in all-operator reference')
        for name in result['lut_stats']:
            e, bits = (8, 8) if name == 'rsqrt' else (16, 10)
            lut = IntegerPWL(name, e, bits)
            if result['lut_sha256'].get(name) != hashlib.sha256(lut.path.read_bytes()).hexdigest():
                raise ValueError(f'Reference LUT changed: {mode}/{name}')
        compare(baseline, baseline_rows, result, predictions)
    reusable = args.reference_dir / 'gelu_asymptotic.json'
    if reusable.exists():
        r, predictions = load_run(reusable)
        check_control(r, baseline, 'gelu', 16, 10)
        compare(baseline, baseline_rows, r, predictions)
    if args.check_only:
        print('References and all LUTs validated. Planned GELU-only tail controls:')
        for e in ENTRIES:
            for bits in BITS:
                path = reusable if (e, bits) == (16, 10) and reusable.exists() else args.output_dir / f'gelu_e{e}b{bits}.json'
                print(f'  e{e}b{bits}: {path}' + (' (reuse after validation)' if path.exists() else ' (new run)'))
        print(f'All-operator tail control: {args.output_dir / "all_asymptotic.json"}')
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'all_asymptotic.json'
    all_result, all_rows, all_comparison = ensure_control(path, baseline, baseline_rows, 'all', 16, 10, args.workers, args.plot_only)
    rows, comparisons = [], {}
    selected_gelu = None
    for e in ENTRIES:
        for bits in BITS:
            path = reusable if (e, bits) == (16, 10) and reusable.exists() else args.output_dir / f'gelu_e{e}b{bits}.json'
            result, predictions, paired = ensure_control(path, baseline, baseline_rows, 'gelu', e, bits, args.workers, args.plot_only)
            extrapolated = sweep[('gelu', e, bits)]
            row = {'entries': e, 'bits': bits, 'extrapolate_result_file': str(sweep_path(args.results, 'gelu', e, bits)),
                   'controlled_result_file': str(path)}
            for metric in ('top1', 'top5'):
                row.update({f'extrapolate_{metric}_percent': extrapolated[f'{metric}_percent'],
                            f'controlled_{metric}_percent': result[f'{metric}_percent'],
                            f'extrapolate_{metric}_drop_pp': round(baseline[f'{metric}_percent'] - extrapolated[f'{metric}_percent'], 6),
                            f'controlled_{metric}_drop_pp': round(baseline[f'{metric}_percent'] - result[f'{metric}_percent'], 6),
                            f'{metric}_improvement_pp': round(result[f'{metric}_percent'] - extrapolated[f'{metric}_percent'], 6)})
            rows.append(row)
            comparisons[f'e{e}b{bits}'] = paired
            if (e, bits) == (16, 10):
                selected_gelu = result, predictions
    for extrapolated, controlled in ((reference_gelu, selected_gelu[0]), (reference_all, all_result)):
        if extrapolated['lut_sha256'] != controlled['lut_sha256']:
            raise ValueError('Tail comparison must use identical LUTs')
    combined = {'all_vs_baseline': all_comparison,
                'all_tail_vs_all_extrapolate': compare(reference_all, reference_all_rows, all_result, all_rows),
                'gelu_tail_vs_gelu_extrapolate': compare(reference_gelu, reference_gelu_rows, *selected_gelu),
                'all_tail_vs_gelu_tail': compare(*selected_gelu, all_result, all_rows)}
    combined_rows = []
    for name, result in (('Baseline', baseline), ('GELU extrapolate', reference_gelu), ('GELU tail', selected_gelu[0]),
                         ('All extrapolate', reference_all), ('All tail', all_result)):
        combined_rows.append({'run': name, 'top1_percent': result['top1_percent'], 'top5_percent': result['top5_percent'],
                              'top1_drop_pp': round(baseline['top1_percent'] - result['top1_percent'], 6)})
    with (args.output_dir / 'gelu_tail_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'baseline_file': str(args.reference_dir / 'baseline.json'), 'gelu_sweep': rows,
               'gelu_vs_baseline_paired': comparisons, 'combined': combined, 'combined_accuracy': combined_rows,
               'limitations': ['This compares tail policies on validation; it does not retrain wider-range LUTs.']}
    (args.output_dir / 'tail_comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    plot_results(rows, sweep, baseline, combined_rows, args.output_dir)
    print(f'Saved comparison tables, paired analysis, and three PNG figures under {args.output_dir}')


if __name__ == '__main__':
    main()
