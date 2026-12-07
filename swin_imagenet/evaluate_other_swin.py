"""Run matching baseline / all-operator LUT evaluations for another pretrained Swin."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import models

from compare_predictions import compare, load_run
from evaluate import HuggingFaceImages, use_softmax
from ops import LUT_ARITHMETIC, LUT_INPUT_BITS, ApproxGELU, ApproxLayerNorm, IntegerPWL, replace_modules


HERE = Path(__file__).resolve().parent


def run_model(args, weights, dataset, fingerprint, mode, path):
    fixed_operators = args.fixed_operators if mode == 'all' else []
    sources = ('evaluate_other_swin.py', 'evaluate.py', 'ops.py', 'fixed_ops.py')
    metadata = {'model': f'torchvision {args.model} {weights.name}', 'weights_url': weights.url,
                'data': 'huggingface:ILSVRC/imagenet-1k:validation', 'dataset_fingerprint': fingerprint,
                'preprocessing': repr(weights.transforms()), 'image_count': len(dataset),
                'subset_first_n': args.max_images, 'device': args.device, 'batch_size': args.batch_size,
                'torch': torch.__version__, 'torchvision': torchvision.__version__,
                'entries': args.entries, 'bits': args.bits, 'ln_entries': 8, 'ln_bits': args.ln_bits,
                'input_bits': args.input_bits,
                'fixed_operators': fixed_operators,
                'mode': mode,
                'source_sha256': {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                                  for name in sources}}
    if path.exists():
        result, rows = load_run(path)
        if any(result.get(k) != v for k, v in metadata.items()):
            raise ValueError(f'Existing result metadata differs: {path}; use a separate output directory')
        for name, stats in result['lut_stats'].items():
            if result['lut_sha256'][name] != hashlib.sha256(Path(stats['path']).read_bytes()).hexdigest():
                raise ValueError(f'Existing LUT changed: {name}')
        print(f'Reusing validated {path}', flush=True)
        return result, rows
    model = models.get_model(args.model, weights=weights).to(args.device).eval()
    expected_modules = {'gelu': sum(isinstance(m, nn.GELU) for m in model.modules()),
                        'layernorm': sum(isinstance(m, nn.LayerNorm) for m in model.modules())}
    counts = {'gelu': 0, 'rsqrt': 0, 'exp': 0, 'div': 0}
    handles = []
    if mode == 'baseline':
        def gelu_hook(module, inputs):
            counts['gelu'] += inputs[0].numel()
        def norm_hook(module, inputs):
            counts['rsqrt'] += inputs[0].numel() // math.prod(module.normalized_shape)
        for module in model.modules():
            if isinstance(module, nn.GELU):
                handles.append(module.register_forward_pre_hook(gelu_hook))
            elif isinstance(module, nn.LayerNorm):
                handles.append(module.register_forward_pre_hook(norm_hook))
    luts, softmax, replacements = replace_modules(model, mode, args.entries, args.bits,
                                                 ln_entries=8, ln_bits=args.ln_bits, input_bits=args.input_bits,
                                                 fixed_operators=fixed_operators)
    if mode == 'baseline':
        native = torch.nn.functional.softmax
        def tracked(x, dim=None, **kwargs):
            if dim is None:
                raise RuntimeError('Expected explicit attention softmax dimension')
            counts['exp'] += x.numel()
            counts['div'] += x.numel() // x.shape[dim]
            return native(x, dim=dim, **kwargs)
        softmax = tracked
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=args.device.startswith('cuda'))
    correct1 = correct5 = total = 0
    rows = []
    start = time.perf_counter()
    try:
        with torch.inference_mode(), use_softmax(softmax):
            for images, labels in loader:
                output = model(images.to(args.device))
                if not torch.isfinite(output).all():
                    raise RuntimeError('Non-finite model output')
                top = output.topk(5, dim=1).indices.cpu().tolist()
                for i, (label, prediction) in enumerate(zip(labels.tolist(), top)):
                    rows.append(dict(zip(('index', 'label', 'top1', 'top2', 'top3', 'top4', 'top5'),
                                         (total + i, label, *prediction))))
                    correct1 += label == prediction[0]
                    correct5 += label in prediction
                total += len(labels)
                if total % (args.batch_size * 20) == 0 or total == len(dataset):
                    print(f'{args.model}/{mode}: {total}/{len(dataset)} top1={100*correct1/total:.3f}%', flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if mode == 'all':
        actual_modules = {'gelu': sum(isinstance(m, ApproxGELU) for m in model.modules()),
                          'layernorm': sum(isinstance(m, ApproxLayerNorm) for m in model.modules())}
        if actual_modules != expected_modules or softmax.total.item() == 0:
            raise RuntimeError('Incomplete replacements')
        counts = {name: lut.count.item() for name, lut in luts.items()}
    if total != len(dataset) or any(v == 0 for v in counts.values()):
        raise RuntimeError('Incomplete inference or missing primitive calls')
    stats = {name: lut.stats() for name, lut in luts.items()}
    if any(s['outside'] != 0 for s in stats.values()):
        raise RuntimeError('LUT range violation after scaling/clamping')
    prediction_path = path.with_suffix('.predictions.csv')
    with prediction_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(metadata, top1_percent=100*correct1/total, top5_percent=100*correct5/total,
                  seconds=time.perf_counter()-start, module_replacements=replacements,
                  expected_module_counts=expected_modules, primitive_input_counts=counts, lut_stats=stats,
                  arithmetic=LUT_ARITHMETIC,
                  lut_sha256={name: hashlib.sha256(lut.path.read_bytes()).hexdigest() for name, lut in luts.items()},
                  predictions_file=prediction_path.name,
                  predictions_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest())
    if mode == 'all':
        result['softmax_tail_count'] = softmax.tail.item()
        result['softmax_input_count'] = softmax.total.item()
        result['gelu_raw_tail_counts'] = {
            'negative': sum(m.negative_tail.item() for m in model.modules() if isinstance(m, ApproxGELU)),
            'positive': sum(m.positive_tail.item() for m in model.modules() if isinstance(m, ApproxGELU)),
            'inputs': counts['gelu']}
    path.write_text(json.dumps(result, indent=2) + '\n')
    return result, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['swin_s', 'swin_b', 'swin_v2_t', 'swin_v2_s', 'swin_v2_b'], required=True)
    p.add_argument('--entries', type=int, choices=[8, 10, 12, 16], default=10)
    p.add_argument('--bits', type=int, choices=[8, 10, 12], default=8)
    p.add_argument('--ln-bits', type=int, choices=[8, 10, 12], default=8)
    p.add_argument('--fixed-operators', nargs='+', choices=['softmax', 'layernorm'], default=[])
    p.add_argument('--input-bits', type=int, choices=LUT_INPUT_BITS, default=8)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-images', type=int, help='First-N smoke test only, stored separately')
    p.add_argument('--validation-arrow-dir', type=Path, help='Use local ImageNet validation Arrow shards')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if args.batch_size < 1 or args.workers < 0 or (args.max_images is not None and not 1 <= args.max_images <= 50000):
        p.error('Invalid batch size, worker count, or max-images')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = models.get_model_weights(args.model).IMAGENET1K_V1
    for name in ('gelu', 'exp', 'div'):
        IntegerPWL(name, args.entries, args.bits, input_bits=args.input_bits)
    IntegerPWL('rsqrt', 8, args.ln_bits, input_bits=args.input_bits)
    from datasets import Dataset, concatenate_datasets, load_dataset
    if args.validation_arrow_dir is None:
        ds = load_dataset('ILSVRC/imagenet-1k', data_files={'validation': 'data/validation-*.parquet'},
                          split='validation', verification_mode='no_checks')
    else:
        shards = sorted(args.validation_arrow_dir.glob('imagenet-1k-validation*.arrow'))
        if not shards:
            p.error('No ImageNet validation Arrow shards found')
        ds = concatenate_datasets([Dataset.from_file(str(shard)) for shard in shards])
    if len(ds) != 50000 or len(ds.features['label'].names) != 1000:
        raise ValueError('Expected full ImageNet validation dataset')
    dataset = HuggingFaceImages(ds, weights.transforms())
    if args.max_images is not None:
        dataset = Subset(dataset, range(args.max_images))
    configuration = f'e{args.entries}b{args.bits}'
    if args.ln_bits != 8 or args.fixed_operators:
        configuration += f'_rsqrt_e8b{args.ln_bits}' + ''.join(f'_fixed_{name}' for name in args.fixed_operators)
    output = (args.output_dir or HERE / 'results' / 'reproductions' / f'input{args.input_bits}' / 'other_swin' /
              args.model / configuration)
    if args.max_images is not None:
        output = output / f'smoke_{args.max_images}'
    output.mkdir(parents=True, exist_ok=True)
    baseline, baseline_rows = run_model(args, weights, dataset, ds._fingerprint, 'baseline', output / 'baseline.json')
    result, rows = run_model(args, weights, dataset, ds._fingerprint, 'all', output / 'all.json')
    if baseline['primitive_input_counts'] != result['primitive_input_counts']:
        raise RuntimeError('Primitive input counts differ from baseline routing')
    comparison = compare(baseline, baseline_rows, result, rows)
    (output / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    print(json.dumps(comparison, indent=2))
    print(f'Saved under {output}')


if __name__ == '__main__':
    main()
