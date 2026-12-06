"""Evaluate torchvision Swin-T with individual or combined integer LUT cores."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models
import torch.nn.functional as F

from fixed_ops import (FIXED_INTERMEDIATE_BITS, FIXED_OPERATOR_BITS, LAYERNORM_INPUT_FRACTION,
                       FixedGELU, FixedLayerNorm, FixedSoftmax)
from ops import (LUT_ARITHMETIC, LUT_INPUT_BITS, MODE_PRIMITIVES, ApproxGELU, ApproxLayerNorm,
                 IntegerPWL, lut_config, replace_modules)

HERE = Path(__file__).resolve().parent


def current_sources():
    names = ('evaluate.py', 'ops.py', 'fixed_ops.py')
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}


def expected_luts(args):
    hashes = {}
    for name in MODE_PRIMITIVES[args.mode]:
        entries, bits = lut_config(name, args.entries, args.bits, args.ln_entries, args.ln_bits)
        lut = IntegerPWL(name, entries, bits, input_bits=args.input_bits)
        hashes[name] = hashlib.sha256(lut.path.read_bytes()).hexdigest()
    return hashes


def check_existing(args):
    """Validate an existing output for reuse; refuse stale or mismatched results."""
    result = json.loads(args.output.read_text())
    expected = {'mode': args.mode, 'entries': args.entries, 'bits': args.bits,
                'input_bits': args.input_bits,
                'ln_entries': args.ln_entries if args.ln_entries is not None else args.entries,
                'ln_bits': args.ln_bits if args.ln_bits is not None else args.bits,
                'batch_size': args.batch_size, 'subset_first_n': args.max_images,
                'source_sha256': current_sources(), 'lut_sha256': expected_luts(args)}
    stale = [key for key, value in expected.items() if result.get(key) != value]
    if result.get('fixed_operators', []) != args.fixed_operators:
        stale.append('fixed_operators')
    if result.get('gelu_input_bits', FIXED_OPERATOR_BITS) != (args.gelu_input_bits or FIXED_OPERATOR_BITS):
        stale.append('gelu_input_bits')
    if result.get('softmax_precision', 'reference') != args.softmax_precision:
        stale.append('softmax_precision')
    if result.get('layernorm_input_bits', FIXED_OPERATOR_BITS) != (args.layernorm_input_bits or FIXED_OPERATOR_BITS):
        stale.append('layernorm_input_bits')
    if result.get('layernorm_input_fraction_bits', LAYERNORM_INPUT_FRACTION) != args.layernorm_input_fraction:
        stale.append('layernorm_input_fraction_bits')
    if args.save_predictions:
        if 'predictions_file' not in result:
            stale.append('predictions_file')
        else:
            from compare_predictions import load_run
            load_run(args.output)
    if stale:
        raise ValueError(f'Existing result does not match current code/settings ({", ".join(stale)}): '
                         f'{args.output}; delete it to rerun')


@contextmanager
def use_softmax(replacement):
    original = F.softmax
    if replacement is not None:
        F.softmax = replacement
    try:
        yield
    finally:
        F.softmax = original


class HuggingFaceImages(torch.utils.data.Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]
        return self.transform(row['image'].convert('RGB')), int(row['label'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data', type=Path, help='ImageNet val directory arranged as 1000 synset folders')
    source.add_argument('--huggingface', action='store_true', help='Load ILSVRC/imagenet-1k validation through datasets')
    parser.add_argument('--mode', choices=['baseline', 'gelu', 'softmax', 'layernorm', 'gelu_softmax', 'all'], required=True)
    parser.add_argument('--entries', type=int, choices=[8, 10, 12, 16], default=8)
    parser.add_argument('--bits', type=int, choices=[8, 10, 12], default=8)
    parser.add_argument('--input-bits', type=int, choices=LUT_INPUT_BITS, default=8,
                        help='LUT input width, independent of --bits')
    parser.add_argument('--fixed-operators', nargs='+', choices=['gelu', 'softmax', 'layernorm'], default=[],
                        help='Use integer intermediates for the named replacements')
    parser.add_argument('--gelu-input-bits', type=int, choices=[12, FIXED_OPERATOR_BITS],
                        help='Signed fixed GELU input width at F5 (default: 16)')
    parser.add_argument('--softmax-precision', choices=['reference', 'int32', 'f4'], default='reference',
                        help='Fixed Softmax path: 16-bit F7 with int64 or int32, or post-max 8-bit F4 with int32')
    parser.add_argument('--layernorm-input-bits', type=int, choices=[12, FIXED_OPERATOR_BITS],
                        help='Signed fixed LayerNorm input width (default: 16)')
    parser.add_argument('--layernorm-input-fraction', type=int, choices=[5, LAYERNORM_INPUT_FRACTION],
                        help='Fractional bits for fixed LayerNorm (default: 6)')
    parser.add_argument('--ln-entries', type=int, choices=[8, 10, 12, 16], help='Independent rsqrt entries; defaults to --entries')
    parser.add_argument('--ln-bits', type=int, choices=[8, 10, 12], help='Independent rsqrt bits; defaults to --bits')
    parser.add_argument('--save-predictions', action='store_true', help='Save ordered top-5 predictions beside output JSON')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-images', type=int, help='Smoke test only: first N validation images')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse', action='store_true', help='Skip inference if a validated matching output exists')
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or (args.max_images is not None and args.max_images < 1):
        parser.error('batch size and max images must be positive; workers must be nonnegative')
    args.fixed_operators = sorted(set(args.fixed_operators))
    fixed_primitives = {'gelu': 'gelu', 'softmax': 'exp', 'layernorm': 'rsqrt'}
    if any(fixed_primitives[name] not in MODE_PRIMITIVES[args.mode] for name in args.fixed_operators):
        parser.error('--fixed-operators must name replacements enabled by --mode')
    if 'gelu' in args.fixed_operators and args.input_bits != 8:
        parser.error('Fixed GELU requires 8-bit LUT input')
    if args.gelu_input_bits is not None and 'gelu' not in args.fixed_operators:
        parser.error('--gelu-input-bits requires fixed GELU')
    if (args.layernorm_input_bits is not None or args.layernorm_input_fraction is not None) and 'layernorm' not in args.fixed_operators:
        parser.error('LayerNorm input options require fixed LayerNorm')
    args.layernorm_input_fraction = args.layernorm_input_fraction or LAYERNORM_INPUT_FRACTION
    if args.layernorm_input_fraction == 5 and args.layernorm_input_bits != 12:
        parser.error('--layernorm-input-fraction 5 requires --layernorm-input-bits 12')
    if args.softmax_precision != 'reference' and (
        'softmax' not in args.fixed_operators or (args.entries, args.bits, args.input_bits) != (12, 10, 8)
    ):
        parser.error('--softmax-precision int32/f4 requires fixed Softmax with e12b10 tables and 8-bit LUT inputs')
    if args.reuse and args.output.exists():
        check_existing(args)
        print(f'Reusing validated {args.output}', flush=True)
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = models.Swin_T_Weights.IMAGENET1K_V1
    dataset_fingerprint = None
    if args.huggingface:
        from datasets import load_dataset
        hf_data = load_dataset(
            'ILSVRC/imagenet-1k',
            data_files={'validation': 'data/validation-*.parquet'},
            split='validation',
            verification_mode='no_checks',
        )
        if len(hf_data.features['label'].names) != 1000:
            raise ValueError('Expected 1000 ImageNet classes')
        if len(hf_data) != 50000:
            raise ValueError(f'Expected 50000 ImageNet validation images, got {len(hf_data)}')
        dataset = HuggingFaceImages(hf_data, weights.transforms())
        data_description = 'huggingface:ILSVRC/imagenet-1k:validation'
        dataset_fingerprint = hf_data._fingerprint
    else:
        dataset = datasets.ImageFolder(args.data, transform=weights.transforms())
        if len(dataset.classes) != 1000 or any(len(s) != 9 or not s.startswith('n') or not s[1:].isdigit() for s in dataset.classes):
            raise ValueError('Expected 1000 ImageNet synset directories under --data; arbitrary class subsets give incorrect labels')
        data_description = str(args.data.resolve())
        dataset_fingerprint = hashlib.sha256(json.dumps([
            (str(Path(p).relative_to(args.data)), label, Path(p).stat().st_size, Path(p).stat().st_mtime_ns)
            for p, label in dataset.samples
        ]).encode()).hexdigest()
    if args.max_images:
        dataset = torch.utils.data.Subset(dataset, range(min(args.max_images, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=args.device.startswith('cuda'))
    model = models.swin_t(weights=weights).to(args.device).eval()
    luts, softmax, replacements = replace_modules(
        model, args.mode, args.entries, args.bits, ln_entries=args.ln_entries,
        ln_bits=args.ln_bits, input_bits=args.input_bits, fixed_operators=args.fixed_operators,
        softmax_precision=args.softmax_precision, layernorm_input_bits=args.layernorm_input_bits,
        layernorm_input_fraction=args.layernorm_input_fraction if 'layernorm' in args.fixed_operators else None,
        gelu_input_bits=args.gelu_input_bits)
    correct1 = correct5 = total = 0
    prediction_rows = []
    start = time.perf_counter()
    with torch.inference_mode(), use_softmax(softmax):
        for images, labels in loader:
            images, labels = images.to(args.device), labels.to(args.device)
            output = model(images)
            if not torch.isfinite(output).all():
                raise RuntimeError('Non-finite model output')
            top = output.topk(5, dim=1).indices
            if args.save_predictions:
                prediction_rows.extend((total + i, label, *pred) for i, (label, pred) in
                                       enumerate(zip(labels.cpu().tolist(), top.cpu().tolist())))
            correct1 += (top[:, 0] == labels).sum().item()
            correct5 += (top == labels[:, None]).any(dim=1).sum().item()
            total += labels.numel()
            if total % (args.batch_size * 20) == 0 or total == len(dataset):
                print(f'{args.mode}: {total}/{len(dataset)} top1={100*correct1/total:.3f}%', flush=True)
    if softmax is not None and softmax.total.item() == 0:
        raise RuntimeError('Softmax replacement was not called')
    stats = {name: lut.stats() for name, lut in luts.items()}
    result = {'mode': args.mode, 'model': 'torchvision swin_t IMAGENET1K_V1', 'weights_url': weights.url,
              'data': data_description, 'image_count': total, 'subset_first_n': args.max_images,
              'top1_percent': 100*correct1/total, 'top5_percent': 100*correct5/total,
              'seconds': time.perf_counter()-start, 'batch_size': args.batch_size, 'device': str(args.device),
              'torch': torch.__version__, 'entries': args.entries, 'bits': args.bits,
              'module_replacements': replacements, 'lut_stats': stats}
    result.update(dataset_fingerprint=dataset_fingerprint, preprocessing=repr(weights.transforms()),
                  ln_entries=args.ln_entries if args.ln_entries is not None else args.entries,
                  ln_bits=args.ln_bits if args.ln_bits is not None else args.bits,
                  gelu_policy='LUT on [-4,4]; 0 below, identity above', arithmetic=LUT_ARITHMETIC,
                  input_bits=args.input_bits,
                  lut_sha256={name: hashlib.sha256(lut.path.read_bytes()).hexdigest() for name, lut in luts.items()})
    import torchvision
    result['torchvision'] = torchvision.__version__
    result['source_sha256'] = current_sources()
    result['replacement_counts'] = {
        'gelu': sum(isinstance(m, ApproxGELU) for m in model.modules()),
        'layernorm': sum(isinstance(m, ApproxLayerNorm) for m in model.modules()),
        'softmax_function_override': softmax is not None}
    if 'gelu' in luts and 'gelu' not in args.fixed_operators:
        result['gelu_raw_tail_counts'] = {
            'negative': sum(m.negative_tail.item() for m in model.modules() if isinstance(m, ApproxGELU)),
            'positive': sum(m.positive_tail.item() for m in model.modules() if isinstance(m, ApproxGELU)),
            'inputs': luts['gelu'].count.item()}
    if softmax is not None:
        result['softmax_tail_count'] = softmax.tail.item()
        result['softmax_input_count'] = softmax.total.item()
    if args.fixed_operators:
        result['fixed_operators'] = args.fixed_operators
        if (args.softmax_precision == 'reference'
                and args.layernorm_input_bits in (None, FIXED_OPERATOR_BITS)
                and args.gelu_input_bits in (None, FIXED_OPERATOR_BITS)):
            result['fixed_operator_input_bits'] = FIXED_OPERATOR_BITS
            result['fixed_intermediate_bits'] = FIXED_INTERMEDIATE_BITS
        result['fixed_operator_stats'] = {}
        if 'gelu' in args.fixed_operators:
            result['gelu_input_bits'] = args.gelu_input_bits or FIXED_OPERATOR_BITS
            result['fixed_operator_stats']['gelu'] = {
                name: module.fixed_stats() for name, module in model.named_modules()
                if isinstance(module, FixedGELU)}
        if isinstance(softmax, FixedSoftmax):
            result['softmax_precision'] = args.softmax_precision
            result['fixed_operator_stats']['softmax'] = softmax.fixed_stats()
        if 'layernorm' in args.fixed_operators:
            result['layernorm_input_bits'] = args.layernorm_input_bits or FIXED_OPERATOR_BITS
            result['layernorm_input_fraction_bits'] = args.layernorm_input_fraction
            result['fixed_operator_stats']['layernorm'] = {
                name: module.fixed_stats() for name, module in model.named_modules()
                if isinstance(module, FixedLayerNorm)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.save_predictions:
        prediction_path = args.output.with_suffix('.predictions.csv')
        with prediction_path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'label', 'top1', 'top2', 'top3', 'top4', 'top5'])
            writer.writerows(prediction_rows)
        result['predictions_file'] = prediction_path.name
        result['predictions_sha256'] = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
