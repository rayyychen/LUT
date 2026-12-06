"""Integer QPWL primitives and FP32 operator wrappers for Swin evaluation."""
import json
import math
from functools import partial
from pathlib import Path

import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parent.parent / 'NQA-LUT'
LUT_INPUT_BITS = (8, 10)
LUT_ARITHMETIC = 'Fixed-point LUT input, left-segment ties and truncated product; FP32 operator boundary'


def rounded_right_shift(value, shift):
    """Round integer division by a power of two to nearest, ties to even."""
    lower = value >> shift
    remainder = value - (lower << shift)
    half = 1 << (shift - 1)
    return lower + ((remainder > half) | ((remainder == half) & ((lower & 1) != 0)))


def rescale(value, shift):
    """Multiply integer codes by 2**shift, rounding only when shrinking."""
    if isinstance(shift, int):
        return value << shift if shift >= 0 else rounded_right_shift(value, -shift)
    shrunk = rounded_right_shift(value, (-shift).clamp_min(1))
    return torch.where(shift < 0, shrunk, value << shift.clamp_min(0))


class IntegerPWL(nn.Module):
    """Fixed-point input and NQA-LUT multiply-shift-add with a scaled integer result."""
    def __init__(self, name, entries=8, bits=8, *, input_bits=8, arithmetic_dtype=torch.int64):
        super().__init__()
        if input_bits not in LUT_INPUT_BITS:
            raise ValueError(f'Unsupported LUT input width: {input_bits}')
        # The norm_benchmark config's output_dir is the single source of each LUT export.
        config = ROOT / 'experiments' / 'norm_benchmark' / 'configs' / name / f'e{entries}b{bits}.yaml'
        output_dir = yaml.safe_load(config.read_text())['output_dir']
        path = ROOT / output_dir / f'qpwl_e{entries}b{bits}.json'
        p = json.loads(path.read_text())
        if p['func_name'] != name or p['bits'] != bits or p['num_entries'] != entries:
            raise ValueError(f'Unexpected LUT identity: {path}')
        self.name, self.path = name, path
        self.lo, self.hi = p['x_range']
        self.input_bits = input_bits
        self.input_signed = self.lo < 0
        magnitude = 1 << (input_bits - int(self.input_signed))
        self.input_min = -magnitude if self.input_signed else 0
        self.input_max = magnitude - 1
        # Treat the positive endpoint as the end of the bin range and saturate to its last code.
        step = max(abs(self.lo), abs(self.hi)) / magnitude
        self.input_shift = -math.ceil(math.log2(step))
        point_shift = p['point']['shift']
        if not 0 <= point_shift <= 30 or any(not 0 <= v['shift'] <= 30 for v in p['piece']):
            raise ValueError(f'Unsupported shift in {path}')
        pts = torch.tensor(p['point']['int_vals'], dtype=arithmetic_dtype)
        if len(p['piece']) != pts.numel() + 1 or not torch.all(pts[1:] > pts[:-1]):
            raise ValueError(f'Invalid breakpoints in {path}')
        comparison_shift = max(self.input_shift, point_shift)
        self.input_alignment = comparison_shift - self.input_shift
        self.register_buffer('points', pts << (comparison_shift - point_shift))
        self.register_buffer('k', torch.tensor([v['k'] for v in p['piece']], dtype=arithmetic_dtype))
        self.register_buffer('b', torch.tensor([v['b'] for v in p['piece']], dtype=arithmetic_dtype))
        self.register_buffer('shifts', torch.tensor([v['shift'] for v in p['piece']], dtype=arithmetic_dtype))
        self.register_buffer('count', torch.zeros((), dtype=torch.int64))
        self.register_buffer('outside', torch.zeros((), dtype=torch.int64))
        self.register_buffer('input_saturated', torch.zeros((), dtype=torch.int64))

    def stats(self):
        return {'path': str(self.path), 'inputs': self.count.item(), 'outside': self.outside.item(),
                'input_bits': self.input_bits, 'input_shift': self.input_shift,
                'input_signed': self.input_signed,
                'input_saturated': self.input_saturated.item()}

    def forward(self, x):
        self.outside.add_(((x < self.lo) | (x > self.hi)).sum())
        rounded = torch.round(x * 2.0 ** self.input_shift)
        output, shift = self._evaluate_codes(rounded)
        return torch.ldexp(output.to(torch.float32), -shift.to(torch.int32))

    def forward_fixed(self, x, fraction_bits, range_shift=0):
        scale = 1 << fraction_bits
        lo, hi = round(self.lo * scale), round(self.hi * scale)
        if isinstance(range_shift, torch.Tensor):
            lo = rescale(x.new_tensor(lo), range_shift)
            hi = rescale(x.new_tensor(hi), range_shift)
        self.outside.add_(((x < lo) | (x > hi)).sum())
        return self._evaluate_codes(rescale(x, self.input_shift - fraction_bits - range_shift))

    def _evaluate_codes(self, rounded):
        self.count.add_(rounded.numel())
        self.input_saturated.add_(((rounded < self.input_min) | (rounded > self.input_max)).sum())
        q = rounded.clamp(self.input_min, self.input_max).to(self.points.dtype)
        # Compare at the finer scale so just-above-breakpoint inputs do not become ties.
        aligned = q << self.input_alignment if self.input_alignment else q
        idx = torch.searchsorted(self.points, aligned.contiguous(), right=False)
        product = self.k[idx] * q
        scaled_product = product >> self.input_shift if self.input_shift >= 0 else product << -self.input_shift
        # The integer output inherits the selected segment's scale, including fractional results.
        return scaled_product + self.b[idx], self.shifts[idx]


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


def replace_modules(model, mode, entries, bits, *, ln_entries=None, ln_bits=None, input_bits=8,
                    fixed_operators=(), softmax_precision='reference', layernorm_input_bits=None,
                    layernorm_input_fraction=None, gelu_input_bits=None):
    gelu_type = ApproxGELU
    layernorm_type = ApproxLayerNorm
    fixed_softmax = 'softmax' in fixed_operators
    narrow_softmax = softmax_precision != 'reference'
    if narrow_softmax and (not fixed_softmax or (entries, bits, input_bits) != (12, 10, 8)):
        raise ValueError('Narrow Softmax requires fixed Softmax with e12b10 tables and 8-bit LUT inputs')
    if (layernorm_input_bits is not None or layernorm_input_fraction is not None) and 'layernorm' not in fixed_operators:
        raise ValueError('LayerNorm input format requires fixed LayerNorm')
    if gelu_input_bits is not None and 'gelu' not in fixed_operators:
        raise ValueError('GELU input width requires fixed GELU')
    if fixed_operators:
        from fixed_ops import FixedGELU, FixedLayerNorm, FixedSoftmax
        if 'gelu' in fixed_operators:
            gelu_type = FixedGELU
            if gelu_input_bits is not None:
                gelu_type = partial(FixedGELU, input_bits=gelu_input_bits)
        if 'layernorm' in fixed_operators:
            layernorm_type = FixedLayerNorm
            if layernorm_input_bits is not None:
                layernorm_type = partial(layernorm_type, input_bits=layernorm_input_bits)
            if layernorm_input_fraction is not None:
                layernorm_type = partial(layernorm_type, input_fraction=layernorm_input_fraction)
    luts = {}
    device = next(model.parameters()).device
    for name in MODE_PRIMITIVES[mode]:
        dtype = torch.int32 if narrow_softmax and name in ('exp', 'div') else torch.int64
        luts[name] = IntegerPWL(name, *lut_config(name, entries, bits, ln_entries, ln_bits),
                                input_bits=input_bits, arithmetic_dtype=dtype).to(device)
    count = 0
    def walk(module):
        nonlocal count
        for name, child in list(module.named_children()):
            if 'gelu' in luts and isinstance(child, nn.GELU):
                setattr(module, name, gelu_type(luts['gelu']))
                count += 1
            elif 'rsqrt' in luts and isinstance(child, nn.LayerNorm):
                setattr(module, name, layernorm_type(child, luts['rsqrt']))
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
    softmax = None
    if 'exp' in luts:
        softmax = (FixedSoftmax(luts['exp'], luts['div'], precision=softmax_precision)
                   if fixed_softmax else ApproxSoftmax(luts['exp'], luts['div'])).to(device)
    return luts, softmax, count
