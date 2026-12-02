"""Integer interiors for Swin Softmax and LayerNorm, with FP32 at their boundaries."""
import math

import torch

from ops import ApproxLayerNorm, ApproxSoftmax, SHIFT_RANGES, rescale


FIXED_OPERATOR_BITS = 16
FIXED_INTERMEDIATE_BITS = 64
SOFTMAX_INPUT_FRACTION = 7
EXP_FRACTION = 15
PROBABILITY_FRACTION = 24
LAYERNORM_INPUT_FRACTION = 6
CENTERED_FRACTION = LAYERNORM_INPUT_FRACTION + 8
VARIANCE_FRACTION = 24
RSQRT_FRACTION = 20
LAYERNORM_OUTPUT_FRACTION = 16
INPUT_MIN = -(1 << (FIXED_OPERATOR_BITS - 1))
INPUT_MAX = (1 << (FIXED_OPERATOR_BITS - 1)) - 1


def quantize_input(x, fraction_bits):
    rounded = torch.round(x * 2.0 ** fraction_bits)
    saturated = (rounded < INPUT_MIN) | (rounded > INPUT_MAX)
    return rounded.clamp(INPUT_MIN, INPUT_MAX).to(torch.int64), saturated


def scaled_positive_fixed(lut, x, fraction_bits, kind):
    """Range-reduce positive integer codes, keeping the lookup input shift exact."""
    lo, thresholds, step = SHIFT_RANGES[kind]
    scale = 1 << fraction_bits
    shift = torch.zeros_like(x)
    for threshold in thresholds:
        shift.add_((x >= threshold * scale).to(torch.int64) * step)
    up_step = 2 if kind == 'rsqrt' else 1
    threshold = round(lo * scale)
    while threshold > 1:
        shift.sub_((x < threshold).to(torch.int64) * up_step)
        threshold >>= up_step
    value, output_shift = lut.forward_fixed(x, fraction_bits, shift)
    return value, output_shift + (shift // 2 if kind == 'rsqrt' else shift)


class FixedSoftmax(ApproxSoftmax):
    def __init__(self, exp, div):
        super().__init__(exp, div)
        for name in ('input_saturated', 'row_count', 'row_error_sum', 'row_error_max'):
            self.register_buffer(name, torch.zeros((), dtype=torch.int64))

    def forward(self, x, dim=-1, **kwargs):
        blocked = torch.isneginf(x)
        codes, saturated = quantize_input(x, SOFTMAX_INPUT_FRACTION)
        self.input_saturated.add_((saturated & ~blocked).sum())
        z = codes - codes.amax(dim=dim, keepdim=True)
        lo = round(self.exp.lo * (1 << SOFTMAX_INPUT_FRACTION))
        tail = (z < lo) | blocked
        self.tail.add_(tail.sum())
        self.total.add_(codes.numel())
        exp, exp_shift = self.exp.forward_fixed(z.clamp_min(lo), SOFTMAX_INPUT_FRACTION)
        exp = rescale(exp, EXP_FRACTION - exp_shift).clamp(0, (1 << 16) - 1)
        exp = exp.masked_fill(tail, 0)
        total = exp.sum(dim, keepdim=True)
        # All-masked rows stay at zero. Use a positive dummy denominator for their LUT call.
        recip, recip_shift = scaled_positive_fixed(
            self.div, total.masked_fill(total == 0, 1 << EXP_FRACTION), EXP_FRACTION, 'div')
        probabilities = rescale(exp * recip, PROBABILITY_FRACTION - EXP_FRACTION - recip_shift)
        error = (probabilities.sum(dim) - (1 << PROBABILITY_FRACTION)).abs()
        self.row_count.add_(error.numel())
        self.row_error_sum.add_(error.sum())
        self.row_error_max.copy_(torch.maximum(self.row_error_max, error.max()))
        return probabilities.to(torch.float32) * 2.0 ** -PROBABILITY_FRACTION

    def fixed_stats(self):
        return {
            'input_fraction_bits': SOFTMAX_INPUT_FRACTION,
            'inputs': self.total.item(),
            'input_saturated': self.input_saturated.item(),
            'exp_fraction_bits': EXP_FRACTION,
            'rows': self.row_count.item(),
            'mean_row_sum_abs_error': self.row_error_sum.item() / self.row_count.item() * 2.0 ** -PROBABILITY_FRACTION,
            'max_row_sum_abs_error': self.row_error_max.item() * 2.0 ** -PROBABILITY_FRACTION,
        }


def quantize_parameter(parameter):
    if parameter is None:
        return None, 0
    parameter = parameter.detach()
    peak = parameter.abs().max().item()
    fraction_bits = min(20, math.floor(math.log2(INPUT_MAX / peak))) if peak else 20
    return quantize_input(parameter, fraction_bits)[0], fraction_bits


def layernorm_variance(codes, code_sum, mean, dims, elements):
    """Return the original rounded F24 variance using an F6 square sum."""
    extra_fraction = CENTERED_FRACTION - LAYERNORM_INPUT_FRACTION
    anchor = (mean + (1 << (extra_fraction - 1))) >> extra_fraction
    remainder = mean - (anchor << extra_fraction)
    residual = codes - anchor
    sum_residual = code_sum - elements * anchor
    sum_squares = residual.square().sum(dims, keepdim=True)
    quotient = sum_squares // elements
    leftover = sum_squares - quotient * elements

    # Expand (residual * 2**extra_fraction - remainder)**2. Divide the
    # square sum by the element count before restoring its fractional bits.
    divisor = elements << (2 * CENTERED_FRACTION - VARIANCE_FRACTION)
    correction = ((leftover << (2 * extra_fraction))
                  - ((remainder * sum_residual) << (extra_fraction + 1))
                  + elements * remainder.square())
    return ((quotient << (VARIANCE_FRACTION - 2 * LAYERNORM_INPUT_FRACTION))
            + (correction + divisor // 2) // divisor)


class FixedLayerNorm(ApproxLayerNorm):
    def __init__(self, original, lut):
        super().__init__(original, lut)
        self.dims = tuple(range(-len(original.normalized_shape), 0))
        self.elements = math.prod(original.normalized_shape)
        # Variance is at most range**2 / 4. The integer anchor differs from
        # the exact mean by less than one input code, adding less than 1 per element.
        square_sum_bound = self.elements * (((INPUT_MAX - INPUT_MIN) ** 2 + 3) // 4 + 1)
        self.square_accumulator_unsigned_bits = square_sum_bound.bit_length()
        self.epsilon = round(original.eps * (1 << VARIANCE_FRACTION))
        if self.epsilon < 1:
            raise ValueError('LayerNorm epsilon is too small for the fixed-point variance scale')
        weight, self.weight_fraction = quantize_parameter(original.weight)
        bias, bias_fraction = quantize_parameter(original.bias)
        self.register_buffer('weight_codes', weight)
        self.register_buffer('bias_codes', None if bias is None else rescale(bias, LAYERNORM_OUTPUT_FRACTION - bias_fraction))
        self.register_buffer('input_saturated', lut.count.new_zeros(()))
        self.register_buffer('inputs', lut.count.new_zeros(()))

    def forward(self, x):
        codes, saturated = quantize_input(x, LAYERNORM_INPUT_FRACTION)
        self.input_saturated.add_(saturated.sum())
        self.inputs.add_(codes.numel())
        extra_fraction = CENTERED_FRACTION - LAYERNORM_INPUT_FRACTION
        code_sum = codes.sum(self.dims, keepdim=True)
        total = code_sum << extra_fraction
        mean = total.sign() * ((total.abs() + self.elements // 2) // self.elements)
        centered = (codes << extra_fraction) - mean
        variance = layernorm_variance(codes, code_sum, mean, self.dims, self.elements) + self.epsilon
        rsqrt, shift = scaled_positive_fixed(self.lut, variance, VARIANCE_FRACTION, 'rsqrt')
        rsqrt = rescale(rsqrt, RSQRT_FRACTION - shift)
        normalized = rescale(centered * rsqrt, LAYERNORM_OUTPUT_FRACTION - CENTERED_FRACTION - RSQRT_FRACTION)
        if self.weight_codes is not None:
            normalized = rescale(normalized * self.weight_codes, -self.weight_fraction)
        if self.bias_codes is not None:
            normalized = normalized + self.bias_codes
        return normalized.to(torch.float32) * 2.0 ** -LAYERNORM_OUTPUT_FRACTION

    def fixed_stats(self):
        return {'input_fraction_bits': LAYERNORM_INPUT_FRACTION, 'variance_fraction_bits': VARIANCE_FRACTION,
                'square_accumulator_unsigned_bits': self.square_accumulator_unsigned_bits,
                'epsilon_code': self.epsilon, 'inputs': self.inputs.item(),
                'input_saturated': self.input_saturated.item()}
