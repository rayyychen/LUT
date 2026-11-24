"""Count every baseline GELU input on a fixed random ImageNet image subset."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import models

from evaluate import HuggingFaceImages


class RangeStats:
    """Exact strict tail counts, bounded temporary memory, no channel subsampling."""
    def __init__(self, device):
        self.thresholds = torch.tensor([4., 5., 6.], device=device)
        self.negative = torch.zeros(3, dtype=torch.int64, device=device)
        self.positive = torch.zeros_like(self.negative)
        self.finite = torch.zeros((), dtype=torch.int64, device=device)
        self.nonfinite = torch.zeros_like(self.finite)
        self.low = torch.tensor(float('inf'), device=device)
        self.high = torch.tensor(float('-inf'), device=device)

    def add(self, x):
        for chunk in x.detach().reshape(-1).split(262144):
            valid = torch.isfinite(chunk)
            self.finite += valid.sum()
            self.nonfinite += (~valid).sum()
            self.negative += ((chunk[:, None] < -self.thresholds) & valid[:, None]).sum(0)
            self.positive += ((chunk[:, None] > self.thresholds) & valid[:, None]).sum(0)
            self.low = torch.minimum(self.low, torch.where(valid, chunk, float('inf')).min())
            self.high = torch.maximum(self.high, torch.where(valid, chunk, float('-inf')).max())

    def result(self):
        n = self.finite.item()
        negative, positive = self.negative.tolist(), self.positive.tolist()
        return {'finite_count': n, 'nonfinite_count': self.nonfinite.item(),
                'min': self.low.item() if n else None, 'max': self.high.item() if n else None,
                'ranges': {str(t): {'negative_count': lo, 'positive_count': hi, 'outside_count': lo + hi,
                                   'negative_percent': 100 * lo / n if n else None,
                                   'positive_percent': 100 * hi / n if n else None,
                                   'outside_percent': 100 * (lo + hi) / n if n else None}
                           for t, lo, hi in zip((4, 5, 6), negative, positive)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=int, default=2048)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.images <= 50000 or args.batch_size < 1 or args.workers < 0:
        p.error('images must be 1..50000; batch size positive; workers nonnegative')
    from datasets import load_dataset
    ds = load_dataset('ILSVRC/imagenet-1k', data_files={'validation': 'data/validation-*.parquet'},
                      split='validation', verification_mode='no_checks')
    if len(ds) != 50000 or len(ds.features['label'].names) != 1000:
        raise ValueError('Unexpected ImageNet validation dataset')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = models.Swin_T_Weights.IMAGENET1K_V1
    model = models.swin_t(weights=weights).to(args.device).eval()
    dataset = HuggingFaceImages(ds, weights.transforms())
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed))[:args.images].tolist()
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=args.workers)
    stats, handles = {}, []
    overall = RangeStats(args.device)
    for name, module in model.named_modules():
        if isinstance(module, nn.GELU):
            stats[name] = RangeStats(args.device)
            def hook(mod, inputs, name=name):
                stats[name].add(inputs[0])
            handles.append(module.register_forward_pre_hook(hook))
    if len(stats) != 12:
        raise RuntimeError(f'Expected 12 GELU modules, found {len(stats)}')
    processed = 0
    try:
        with torch.inference_mode():
            for x, _ in loader:
                output = model(x.to(args.device))
                if not torch.isfinite(output).all():
                    raise RuntimeError('Non-finite model output')
                processed += x.size(0)
                if processed % (args.batch_size * 20) == 0 or processed == len(indices):
                    print(f'GELU ranges: {processed}/{len(indices)}', flush=True)
    finally:
        for handle in handles:
            handle.remove()
    for value in stats.values():
        overall.negative += value.negative
        overall.positive += value.positive
        overall.finite += value.finite
        overall.nonfinite += value.nonfinite
        overall.low = torch.minimum(overall.low, value.low)
        overall.high = torch.maximum(overall.high, value.high)
    if (overall.finite + overall.nonfinite).item() != processed * 5720064:
        raise RuntimeError('Incomplete GELU input counts')
    result = {'model': 'torchvision swin_t IMAGENET1K_V1', 'weights_url': weights.url,
              'dataset': 'ILSVRC/imagenet-1k validation', 'dataset_fingerprint': ds._fingerprint,
              'images': processed, 'seed': args.seed, 'image_indices': indices,
              'sampling': 'random image subset without replacement; every GELU input value across all channels',
              'boundary': 'strict x < -threshold or x > threshold; percentages divide by finite_count',
              'overall': overall.result(), 'layers': {name: value.result() for name, value in stats.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for threshold, values in result['overall']['ranges'].items():
        print(f"Outside +/-{threshold}: {values['outside_percent']:.6f}% "
              f"(negative {values['negative_percent']:.6f}%, positive {values['positive_percent']:.6f}%)")
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
