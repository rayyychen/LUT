"""Compare ordered per-image predictions against a matching baseline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def load_run(path):
    path = Path(path)
    result = json.loads(path.read_text())
    prediction_path = path.parent / result['predictions_file']
    if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != result['predictions_sha256']:
        raise ValueError(f'Prediction checksum mismatch: {path}')
    with prediction_path.open(newline='') as f:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if len(rows) != result['image_count'] or any(r['index'] != i for i, r in enumerate(rows)):
        raise ValueError(f'Invalid prediction count/order: {path}')
    for row in rows:
        if any(not 0 <= row[k] < 1000 for k in ('label', 'top1', 'top2', 'top3', 'top4', 'top5')):
            raise ValueError(f'Invalid class index: {path}')
        if len({row[f'top{k}'] for k in range(1, 6)}) != 5:
            raise ValueError(f'Duplicate top-5 classes: {path}')
    for k in (1, 5):
        accuracy = 100 * sum(r['label'] in [r[f'top{i}'] for i in range(1, k + 1)] for r in rows) / len(rows)
        if abs(accuracy - result[f'top{k}_percent']) > 1e-8:
            raise ValueError(f'Prediction accuracy disagrees with JSON: {path}')
    return result, rows


def paired_counts(baseline, candidate, k=1):
    if len(baseline) != len(candidate) or any(a['index'] != b['index'] or a['label'] != b['label']
                                            for a, b in zip(baseline, candidate)):
        raise ValueError('Per-image indices/labels do not match')
    counts = {'both_correct': 0, 'correct_to_wrong': 0, 'wrong_to_correct': 0,
              'both_wrong': 0, 'top1_prediction_changed': 0}
    for a, b in zip(baseline, candidate):
        ca = a['label'] in [a[f'top{i}'] for i in range(1, k + 1)]
        cb = b['label'] in [b[f'top{i}'] for i in range(1, k + 1)]
        key = ('both_correct' if cb else 'correct_to_wrong') if ca else ('wrong_to_correct' if cb else 'both_wrong')
        counts[key] += 1
        counts['top1_prediction_changed'] += a['top1'] != b['top1']
    return counts


def compare(baseline_result, baseline_rows, result, rows):
    for key in ('model', 'weights_url', 'data', 'dataset_fingerprint', 'preprocessing',
                'image_count', 'subset_first_n', 'torch', 'torchvision', 'batch_size', 'device', 'source_sha256'):
        if baseline_result.get(key) is None or result.get(key) != baseline_result[key]:
            # A null subset means full validation, and is a valid match.
            if key == 'subset_first_n' and result.get(key) is None and baseline_result.get(key) is None:
                continue
            raise ValueError(f'Run metadata mismatch or missing field: {key}')
    return {'mode': result['mode'], 'entries': result['entries'], 'bits': result['bits'],
            'top1_percent': result['top1_percent'], 'top5_percent': result['top5_percent'],
            'top1_drop_pp': baseline_result['top1_percent'] - result['top1_percent'],
            'top5_drop_pp': baseline_result['top5_percent'] - result['top5_percent'],
            'top1_transitions': paired_counts(baseline_rows, rows),
            'top5_transitions': paired_counts(baseline_rows, rows, 5)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    baseline, baseline_rows = load_run(args.baseline)
    if baseline['mode'] != 'baseline':
        p.error('--baseline must contain a baseline run')
    comparisons = []
    runs = {}
    for path in args.runs:
        result, rows = load_run(path)
        fixed_operators = tuple(result.get('fixed_operators', []))
        runs[(result['mode'], result['entries'], result['bits'], fixed_operators)] = (result, rows)
        comparison = compare(baseline, baseline_rows, result, rows)
        if fixed_operators:
            comparison['fixed_operators'] = list(fixed_operators)
        comparison['result_file'] = str(path)
        comparisons.append(comparison)
        print(f"{path.stem}: top1={result['top1_percent']:.3f}% drop={comparison['top1_drop_pp']:.3f} pp; "
              f"correct->wrong={comparison['top1_transitions']['correct_to_wrong']}, "
              f"wrong->correct={comparison['top1_transitions']['wrong_to_correct']}")
    # Effect of adding LayerNorm on top of GELU+softmax with identical GELU/exp/div tables.
    increments = {}
    for (mode, entries, bits, fixed_operators), (before, before_rows) in sorted(runs.items()):
        after = runs.get(('all', entries, bits, fixed_operators))
        if mode != 'gelu_softmax' or after is None:
            continue
        for primitive, checksum in before['lut_sha256'].items():
            if after[0]['lut_sha256'].get(primitive) != checksum:
                raise ValueError(f'Incremental comparison changed an existing LUT: {primitive}')
        suffix = ''.join(f'_fixed_{name}' for name in fixed_operators)
        increments[f'add_layernorm_e{entries}b{bits}{suffix}'] = compare(before, before_rows, *after)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'baseline': str(args.baseline), 'image_count': baseline['image_count'],
                                      'comparisons': comparisons, 'incremental_comparisons': increments}, indent=2) + '\n')


if __name__ == '__main__':
    main()
