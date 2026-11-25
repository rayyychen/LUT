"""Integer QPWL primitives and FP32 operator wrappers for Swin evaluation."""
import json
from pathlib import Path

import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parent.parent / 'NQA-LUT'


class IntegerPWL(nn.Module):
    """Q16 input, integer comparisons and affine arithmetic; FP32 output boundary."""
    def __init__(self, name, entries=8, bits=8):
        super().__init__()
        # The norm_benchmark config's output_dir is the single source of each LUT export.
        config = ROOT / 'experiments' / 'norm_benchmark' / 'configs' / name / f'e{entries}b{bits}.yaml'
        output_dir = yaml.safe_load(config.read_text())['output_dir']
        path = ROOT / output_dir / f'qpwl_e{entries}b{bits}.json'
        p = json.loads(path.read_text())
        if p['func_name'] != name or p['bits'] != bits or p['num_entries'] != entries:
            raise ValueError(f'Unexpected LUT identity: {path}')
        self.name, self.path = name, path
        self.lo, self.hi = p['x_range']
        self.input_shift = 16
        ps = p['point']['shift']
        if not 0 <= ps <= self.input_shift or any(not 0 <= v['shift'] <= 30 for v in p['piece']):
            raise ValueError(f'Unsupported shift in {path}')
        pts = torch.tensor(p['point']['int_vals'], dtype=torch.int64) * (1 << (self.input_shift - ps))
        if len(p['piece']) != pts.numel() + 1 or not torch.all(pts[1:] > pts[:-1]):
            raise ValueError(f'Invalid breakpoints in {path}')
        self.register_buffer('points', pts)
        self.register_buffer('k', torch.tensor([v['k'] for v in p['piece']], dtype=torch.int64))
        self.register_buffer('b', torch.tensor([v['b'] for v in p['piece']], dtype=torch.int64))
        self.register_buffer('shifts', torch.tensor([v['shift'] for v in p['piece']], dtype=torch.int64))
        self.register_buffer('count', torch.zeros((), dtype=torch.int64))
        self.register_buffer('outside', torch.zeros((), dtype=torch.int64))

    def forward(self, x):
        self.count.add_(x.numel())
        self.outside.add_(((x < self.lo) | (x > self.hi)).sum())
        # Bound integer conversion so extrapolation cannot overflow int64.
        q = torch.round(x.clamp(-32768, 32768) * (1 << self.input_shift)).to(torch.int64)
        idx = torch.searchsorted(self.points, q.contiguous(), right=False)
        numerator = self.k[idx] * q + self.b[idx] * (1 << self.input_shift)
        return torch.ldexp(numerator.to(torch.float32), -(self.shifts[idx] + self.input_shift).to(torch.int32))


# Paper (GQA-LUT Table 2) fixed-shift range reduction, matching
# NQA-LUT/experiments/norm_benchmark/benchmark.py::scaled_lookup.
SHIFT_RANGES = {
    # kind: (LUT lower bound, down-shift thresholds, shift per stage)
    # div:   [0.5,4) direct; [4,32) >>3; [32,256) >>6; [256,2048) >>9 (third stage 9: Table 2 typo assumption)
    'div': (0.5, (4, 32, 256), 3),
    # rsqrt: [0.25,4) direct; [4,64) >>4; [64,1024) >>8; [1024,16384) >>12
    'rsqrt': (0.25, (4, 64, 1024), 4),
}


def scaled_positive(lut, x, kind):
    """Shift positive x into the LUT range with power-of-two shifts, look up, restore.

    Large inputs use the paper's fixed down-shift stages. Inputs below the LUT
    lower bound are shifted up by the smallest (even for rsqrt) power of two,
    as in norm_benchmark. Inputs beyond the last stage are not clamped; they
    extrapolate the outer segment and are counted by the LUT's outside counter.
    """
    lo, thresholds, step = SHIFT_RANGES[kind]
    up_step = 2 if kind == 'rsqrt' else 1
    down = sum((x >= t).to(torch.int32) for t in thresholds) * step
    up = torch.ceil(torch.log2(lo / x)).clamp_min(0).to(torch.int32)
    up = (up + up_step - 1) // up_step * up_step
    s = down - up
    u = torch.ldexp(x, -s)
    # Guard against log2 rounding leaving a value just below the lower bound.
    s = torch.where(u < lo, s - up_step, s)
    u = torch.ldexp(x, -s)
    y = lut(u)
    return torch.ldexp(y, -(s // 2) if kind == 'rsqrt' else -s)


class ApproxGELU(nn.Module):
    """GELU LUT inside its trained range; 0 below it and identity above it (tail control)."""
    def __init__(self, lut):
        super().__init__()
        self.lut = lut
        self.register_buffer('negative_tail', torch.zeros((), dtype=torch.int64, device=lut.points.device))
        self.register_buffer('positive_tail', torch.zeros((), dtype=torch.int64, device=lut.points.device))

    def forward(self, x):
        self.negative_tail.add_((x < self.lut.lo).sum())
        self.positive_tail.add_((x > self.lut.hi).sum())
        y = self.lut(x.clamp(self.lut.lo, self.lut.hi))
        return torch.where(x < self.lut.lo, 0., torch.where(x > self.lut.hi, x, y))


class ApproxLayerNorm(nn.Module):
    def __init__(self, original, lut):
        super().__init__()
        self.original, self.lut = original, lut

    def forward(self, x):
        n = len(self.original.normalized_shape)
        dims = tuple(range(-n, 0))
        centered = x - x.mean(dims, keepdim=True)
        var = centered.square().mean(dims, keepdim=True) + self.original.eps
        result = centered * scaled_positive(self.lut, var, 'rsqrt')
        if self.original.weight is not None:
            result = result * self.original.weight
        if self.original.bias is not None:
            result = result + self.original.bias
        return result


class ApproxSoftmax(nn.Module):
    def __init__(self, exp, div):
        super().__init__()
        self.exp, self.div = exp, div
        self.register_buffer('tail', torch.zeros((), dtype=torch.int64))
        self.register_buffer('total', torch.zeros((), dtype=torch.int64))

    def forward(self, x, dim=-1, **kwargs):
        z = x - x.amax(dim=dim, keepdim=True)
        tail = z < self.exp.lo
        self.tail.add_(tail.sum())
        self.total.add_(z.numel())
        # Never pass masked/tail inputs to integer conversion.
        e = self.exp(z.clamp(self.exp.lo, 0)).clamp_min(0)
        e = torch.where(tail, 0., e)
        return e * scaled_positive(self.div, e.sum(dim, keepdim=True), 'div')


MODE_PRIMITIVES = {'baseline': (), 'gelu': ('gelu',), 'softmax': ('exp', 'div'), 'layernorm': ('rsqrt',),
                   'gelu_softmax': ('gelu', 'exp', 'div'), 'all': ('gelu', 'exp', 'div', 'rsqrt')}


def lut_config(name, entries, bits, ln_entries=None, ln_bits=None):
    """(entries, bits) used for one primitive; rsqrt may use an independent table size."""
    if name == 'rsqrt':
        return (ln_entries if ln_entries is not None else entries, ln_bits if ln_bits is not None else bits)
    return entries, bits


def replace_modules(model, mode, entries, bits, *, ln_entries=None, ln_bits=None):
    luts = {}
    device = next(model.parameters()).device
    for name in MODE_PRIMITIVES[mode]:
        luts[name] = IntegerPWL(name, *lut_config(name, entries, bits, ln_entries, ln_bits)).to(device)
    count = 0
    def walk(module):
        nonlocal count
        for name, child in list(module.named_children()):
            if 'gelu' in luts and isinstance(child, nn.GELU):
                setattr(module, name, ApproxGELU(luts['gelu']))
                count += 1
            elif 'rsqrt' in luts and isinstance(child, nn.LayerNorm):
                setattr(module, name, ApproxLayerNorm(child, luts['rsqrt']))
                count += 1
            else:
                walk(child)
    walk(model)
    if 'gelu' in luts and not any(isinstance(m, ApproxGELU) for m in model.modules()):
        raise RuntimeError('No GELU modules replaced')
    if 'rsqrt' in luts and not any(isinstance(m, ApproxLayerNorm) for m in model.modules()):
        raise RuntimeError('No LayerNorm modules replaced')
    if mode in ('gelu', 'layernorm') and not count:
        raise RuntimeError(f'No {mode} modules replaced')
    softmax = ApproxSoftmax(luts['exp'], luts['div']).to(device) if 'exp' in luts else None
    return luts, softmax, count
