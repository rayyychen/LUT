"""Integer interiors for Swin Softmax and LayerNorm, with FP32 at their boundaries."""
import math

import torch

from ops import ApproxGELU, ApproxLayerNorm, ApproxSoftmax, SHIFT_RANGES, rescale


FIXED_OPERATOR_BITS = 16
FIXED_INTERMEDIATE_BITS = 64
GELU_INPUT_FRACTION = 5
SOFTMAX_INPUT_FRACTION = 7
SOFTMAX_F4_INPUT_FRACTION = 4
EXP_FRACTION = 15
PROBABILITY_FRACTION = 24
LAYERNORM_INPUT_FRACTION = 6
CENTERED_FRACTION = 14
VARIANCE_FRACTION = 24
RSQRT_FRACTION = 20
LAYERNORM_OUTPUT_FRACTION = 16
INPUT_MIN = -(1 << (FIXED_OPERATOR_BITS - 1))
INPUT_MAX = (1 << (FIXED_OPERATOR_BITS - 1)) - 1


def quantize_input(x, fraction_bits, dtype=torch.int64, *, minimum=INPUT_MIN, maximum=INPUT_MAX):
    rounded = torch.round(x * 2.0 ** fraction_bits)
    saturated = (rounded < minimum) | (rounded > maximum)
    return rounded.clamp(minimum, maximum).to(dtype), saturated


def scaled_positive_fixed(lut, x, fraction_bits, kind):
    """Range-reduce positive integer codes, keeping the lookup input shift exact."""
    lo, thresholds, step = SHIFT_RANGES[kind]
    scale = 1 << fraction_bits
    shift = torch.zeros_like(x)
    for threshold in thresholds:
        shift.add_((x >= threshold * scale).to(shift.dtype) * step)
    up_step = 2 if kind == 'rsqrt' else 1
    threshold = round(lo * scale)
    while threshold > 1:
        shift.sub_((x < threshold).to(shift.dtype) * up_step)
        threshold >>= up_step
    value, output_shift = lut.forward_fixed(x, fraction_bits, shift)
    return value, output_shift + (shift // 2 if kind == 'rsqrt' else shift)


class FixedGELU(ApproxGELU):
    def __init__(self, lut, *, input_bits=FIXED_OPERATOR_BITS):
        super().__init__(lut)
        if (lut.input_bits, lut.input_shift, lut.lo, lut.hi) != (8, GELU_INPUT_FRACTION, -4, 4):
            raise ValueError('Fixed GELU requires an 8-bit F5 LUT on [-4, 4]')
        if input_bits not in (12, FIXED_OPERATOR_BITS):
            raise ValueError('Fixed GELU requires a 12-bit or 16-bit input')
        self.input_bits = input_bits
        self.input_min = -(1 << (input_bits - 1))
        self.input_max = (1 << (input_bits - 1)) - 1
        self.lo_code = round(lut.lo * (1 << GELU_INPUT_FRACTION))
        self.hi_code = round(lut.hi * (1 << GELU_INPUT_FRACTION))
        for name in ('inputs', 'input_saturated', 'positive_input_saturated'):
            self.register_buffer(name, self.positive_tail.new_zeros(()))
        self.register_buffer('max_input', self.positive_tail.new_full((), -torch.inf, dtype=torch.float32))

    def output_codes(self, x):
        codes, saturated = quantize_input(
            x, GELU_INPUT_FRACTION, torch.int16, minimum=self.input_min, maximum=self.input_max)
        negative = codes < self.lo_code
        positive = codes > self.hi_code
        self.inputs.add_(codes.numel())
        self.input_saturated.add_(saturated.sum())
        self.positive_input_saturated.add_((saturated & positive).sum())
        if x.numel():
            self.max_input.copy_(torch.maximum(self.max_input, x.amax()))
        self.negative_tail.add_(negative.sum())
        self.positive_tail.add_(positive.sum())
        values, shifts = self.lut.forward_fixed(codes.clamp(self.lo_code, self.hi_code), GELU_INPUT_FRACTION)
        values = torch.where(positive, codes, values.masked_fill(negative, 0))
        shifts = shifts.masked_fill(negative | positive, GELU_INPUT_FRACTION)
        return values, shifts

    def forward(self, x):
        values, shifts = self.output_codes(x)
        return torch.ldexp(values.to(torch.float32), -shifts.to(torch.int32))

    def fixed_stats(self):
        return {'input_bits': self.input_bits, 'input_fraction_bits': GELU_INPUT_FRACTION,
                'inputs': self.inputs.item(), 'input_saturated': self.input_saturated.item(),
                'positive_input_saturated': self.positive_input_saturated.item(),
                'max_input': self.max_input.item(),
                'negative_tail': self.negative_tail.item(), 'positive_tail': self.positive_tail.item()}


class FixedSoftmax(ApproxSoftmax):
    def __init__(self, exp, div, *, precision='reference'):
        super().__init__(exp, div)
        self.precision = precision
        self.arithmetic_dtype = torch.int64 if precision == 'reference' else torch.int32
        self.input_fraction = SOFTMAX_F4_INPUT_FRACTION if precision == 'f4' else SOFTMAX_INPUT_FRACTION
        for name in ('input_saturated', 'row_count', 'row_error_sum', 'row_error_max'):
            self.register_buffer(name, torch.zeros((), dtype=torch.int64))

    def probability_codes(self, x, dim=-1):
        if self.arithmetic_dtype == torch.int32 and x.size(dim) > 49:
            raise ValueError('The 32-bit Softmax is validated for at most 49 elements per row')
        blocked = torch.isneginf(x)
        scale = 1 << self.input_fraction
        lo = round(self.exp.lo * scale)
        if self.precision == 'f4':
            peak = x.amax(dim=dim, keepdim=True)
            peak = peak.masked_fill(torch.isneginf(peak), 0)
            centered = x - peak
            tail = (centered < self.exp.lo) | blocked
            # Mask and cut the tail before rounding so values just below -8 stay zero.
            z = centered.masked_fill(tail, self.exp.lo).mul(scale).round().to(torch.int8)
        else:
            codes, saturated = quantize_input(x, self.input_fraction, self.arithmetic_dtype)
            self.input_saturated.add_((saturated & ~blocked).sum())
            z = codes - codes.amax(dim=dim, keepdim=True)
            tail = (z < lo) | blocked
            z = z.clamp_min(lo)
        self.tail.add_(tail.sum())
        self.total.add_(z.numel())
        exp, exp_shift = self.exp.forward_fixed(z.to(self.arithmetic_dtype), self.input_fraction)
        exp = rescale(exp, EXP_FRACTION - exp_shift).clamp(0, (1 << 16) - 1)
        exp = exp.masked_fill(tail, 0)
        total = exp.sum(dim, keepdim=True, dtype=self.arithmetic_dtype)
        # All-masked rows stay at zero. Use a positive dummy denominator for their LUT call.
        recip, recip_shift = scaled_positive_fixed(
            self.div, total.masked_fill(total == 0, 1 << EXP_FRACTION), EXP_FRACTION, 'div')
        probabilities = rescale(exp * recip, PROBABILITY_FRACTION - EXP_FRACTION - recip_shift)
        error = (probabilities.sum(dim, dtype=self.arithmetic_dtype) - (1 << PROBABILITY_FRACTION)).abs()
        self.row_count.add_(error.numel())
        self.row_error_sum.add_(error.sum(dtype=torch.int64))
        self.row_error_max.copy_(torch.maximum(self.row_error_max, error.max()))
        return probabilities

    def forward(self, x, dim=-1, **kwargs):
        probabilities = self.probability_codes(x, dim)
        return probabilities.to(torch.float32) * 2.0 ** -PROBABILITY_FRACTION

    def fixed_stats(self):
        return {
            'input_fraction_bits': self.input_fraction,
            'input_bits': 8 if self.precision == 'f4' else FIXED_OPERATOR_BITS,
            'input_quantization': 'after_row_max' if self.precision == 'f4' else 'before_row_max',
            'intermediate_bits': torch.iinfo(self.arithmetic_dtype).bits,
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


def layernorm_variance(codes, code_sum, mean, dims, elements, input_fraction=LAYERNORM_INPUT_FRACTION):
    """Return the rounded F24 variance using a square sum at the input scale."""
    extra_fraction = CENTERED_FRACTION - input_fraction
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
    return ((quotient << (VARIANCE_FRACTION - 2 * input_fraction))
            + (correction + divisor // 2) // divisor)


class FixedLayerNorm(ApproxLayerNorm):
    def __init__(self, original, lut, *, input_bits=FIXED_OPERATOR_BITS, input_fraction=LAYERNORM_INPUT_FRACTION):
        super().__init__(original, lut)
        if input_bits not in (12, FIXED_OPERATOR_BITS):
            raise ValueError('Fixed LayerNorm requires a 12-bit or 16-bit input')
        if input_fraction != LAYERNORM_INPUT_FRACTION and (input_bits, input_fraction) != (12, 5):
            raise ValueError('Fixed LayerNorm supports F6 or 12-bit F5')
        self.input_bits = input_bits
        self.input_fraction = input_fraction
        self.input_min = -(1 << (input_bits - 1))
        self.input_max = (1 << (input_bits - 1)) - 1
        self.dims = tuple(range(-len(original.normalized_shape), 0))
        self.elements = math.prod(original.normalized_shape)
        # Variance is at most range**2 / 4. The integer anchor differs from
        # the exact mean by less than one input code, adding less than 1 per element.
        input_range = self.input_max - self.input_min
        square_sum_bound = self.elements * ((input_range ** 2 + 3) // 4 + 1)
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

    def output_codes(self, x):
        codes, saturated = quantize_input(
            x, self.input_fraction, minimum=self.input_min, maximum=self.input_max)
        self.input_saturated.add_(saturated.sum())
        self.inputs.add_(codes.numel())
        extra_fraction = CENTERED_FRACTION - self.input_fraction
        code_sum = codes.sum(self.dims, keepdim=True)
        total = code_sum << extra_fraction
        mean = total.sign() * ((total.abs() + self.elements // 2) // self.elements)
        centered = (codes << extra_fraction) - mean
        variance = layernorm_variance(codes, code_sum, mean, self.dims, self.elements, self.input_fraction) + self.epsilon
        rsqrt, shift = scaled_positive_fixed(self.lut, variance, VARIANCE_FRACTION, 'rsqrt')
        rsqrt = rescale(rsqrt, RSQRT_FRACTION - shift)
        normalized = rescale(centered * rsqrt, LAYERNORM_OUTPUT_FRACTION - CENTERED_FRACTION - RSQRT_FRACTION)
        if self.weight_codes is not None:
            normalized = rescale(normalized * self.weight_codes, -self.weight_fraction)
        if self.bias_codes is not None:
            normalized = normalized + self.bias_codes
        return normalized

    def forward(self, x):
        return self.output_codes(x).to(torch.float32) * 2.0 ** -LAYERNORM_OUTPUT_FRACTION

    def fixed_stats(self):
        return {'input_bits': self.input_bits, 'input_fraction_bits': self.input_fraction,
                'variance_fraction_bits': VARIANCE_FRACTION,
                'square_accumulator_unsigned_bits': self.square_accumulator_unsigned_bits,
                'epsilon_code': self.epsilon, 'inputs': self.inputs.item(),
                'input_saturated': self.input_saturated.item()}
