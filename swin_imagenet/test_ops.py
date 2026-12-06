import unittest
import torch
from torch import nn
from ops import IntegerPWL, ApproxGELU, ApproxSoftmax, ApproxLayerNorm, scaled_positive, replace_modules
from evaluate import HuggingFaceImages
from fixed_ops import FixedGELU, FixedLayerNorm, FixedSoftmax, layernorm_variance, scaled_positive_fixed
from PIL import Image


class TestOps(unittest.TestCase):
    def test_huggingface_images_converts_rgb_and_preserves_label(self):
        rows = [{'image': Image.new('L', (4, 4)), 'label': 42}]
        images = HuggingFaceImages(rows, lambda image: image.mode)
        self.assertEqual(images[0], ('RGB', 42))

    def test_integer_affine(self):
        lut = IntegerPWL('gelu', input_bits=10)
        self.assertEqual(lut.input_shift, 7)
        # The 89/32 breakpoint selects the left piece. One input code above zero
        # selects the right piece, where 94/64 truncates to 1 before adding -3.
        torch.testing.assert_close(lut(torch.tensor([89 / 32, 1 / 64, 100.])),
                                   torch.tensor([178 / 64, -2 / 128, 254 / 64]), rtol=0, atol=0)
        self.assertEqual(lut.stats()['input_saturated'], 1)

    def test_fixed_gelu_uses_rounded_f5_codes_for_tails(self):
        fixed = FixedGELU(IntegerPWL('gelu', 12, 10))
        reference = ApproxGELU(IntegerPWL('gelu', 12, 10))
        x = torch.tensor([-1200., -4.02, -4.01, -4., 0., 3.99, 4., 4.01, 4.02, 1200.])
        rounded = (x * 32).round().clamp(-32768, 32767) / 32
        torch.testing.assert_close(fixed(x), reference(rounded), rtol=0, atol=0)
        stats = fixed.fixed_stats()
        self.assertEqual(stats['input_saturated'], 2)
        self.assertEqual(stats['positive_input_saturated'], 1)
        self.assertEqual(stats['negative_tail'], 2)
        self.assertEqual(stats['positive_tail'], 2)

        codes = torch.arange(-32768, 32768, dtype=torch.float32) / 32
        torch.testing.assert_close(fixed(codes), reference(codes), rtol=0, atol=0)

    def test_fixed_gelu_12bit_only_clips_the_positive_output_tail(self):
        reference = FixedGELU(IntegerPWL('gelu', 12, 10))
        narrow = FixedGELU(IntegerPWL('gelu', 12, 10), input_bits=12)
        inputs = torch.arange(-32768, 32768, dtype=torch.float32) / 32
        torch.testing.assert_close(narrow(inputs), reference(inputs).clamp_max(2047 / 32), rtol=0, atol=0)
        self.assertEqual(narrow.fixed_stats()['input_saturated'], 61440)
        self.assertEqual(narrow.fixed_stats()['positive_input_saturated'], 30720)
        self.assertEqual(narrow.fixed_stats()['max_input'], inputs[-1].item())

    def test_scaled_primitives(self):
        x = torch.tensor([1e-5, .1, 1., 10., 1000.])
        torch.testing.assert_close(scaled_positive(IntegerPWL('div'), x, 'div'), x.reciprocal(), rtol=.04, atol=1e-5)
        torch.testing.assert_close(scaled_positive(IntegerPWL('rsqrt'), x, 'rsqrt'), x.rsqrt(), rtol=.04, atol=1e-5)

    def test_composed_operators(self):
        torch.manual_seed(12)
        x = torch.randn(3, 49) * 3
        x[0, 0] = -100
        softmax = ApproxSoftmax(IntegerPWL('exp'), IntegerPWL('div'))
        torch.testing.assert_close(softmax(x), x.softmax(-1), rtol=.12, atol=.003)
        norm = nn.LayerNorm(49)
        torch.testing.assert_close(ApproxLayerNorm(norm, IntegerPWL('rsqrt'))(x), norm(x), rtol=.04, atol=.005)

    def test_fixed_range_reduction_matches_lut_across_shift_boundaries(self):
        for kind in ('div', 'rsqrt'):
            lut = IntegerPWL(kind)
            codes = torch.tensor([168, 1 << 22, 1 << 23, (4 << 24) - 4, 4 << 24, 32 << 24, 64 << 24])
            values, shifts = scaled_positive_fixed(lut, codes, 24, kind)
            actual = torch.ldexp(values.to(torch.float32), -shifts.to(torch.int32))
            expected = scaled_positive(lut, codes.to(torch.float32) * 2.0 ** -24, kind)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            # One 24-bit fractional step below 4 is below the boundary, even
            # though converting that input to FP32 would round it up to 4.
            below, below_shift = scaled_positive_fixed(lut, codes[4:5] - 1, 24, kind)
            self.assertEqual((below.item(), below_shift.item()), (values[3].item(), shifts[3].item()))

    def test_fixed_softmax_preserves_mask_and_row_sum(self):
        x = torch.tensor([[0., -1., -2., -100.], [3., 1., -7., -torch.inf],
                          [-torch.inf, -torch.inf, -torch.inf, -torch.inf]])
        exp, div = IntegerPWL('exp', 16, 10), IntegerPWL('div', 16, 10)
        result = FixedSoftmax(exp, div)(x)
        expected = ApproxSoftmax(exp, div)(x[:2])
        torch.testing.assert_close(result[:2], expected, rtol=0, atol=1e-6)
        torch.testing.assert_close(result[:2].sum(-1), torch.ones(2), rtol=.03, atol=0)
        self.assertEqual(result[:, -1].tolist(), [0., 0., 0.])
        self.assertEqual(result[2].tolist(), [0., 0., 0., 0.])

    def test_narrow_softmax_matches_reference_codes_at_boundaries(self):
        model = nn.Linear(1, 1)
        _, reference, _ = replace_modules(model, 'softmax', 12, 10, fixed_operators=('softmax',))
        _, narrow, _ = replace_modules(model, 'softmax', 12, 10, fixed_operators=('softmax',),
                                       softmax_precision='int32')
        # Cover all in-range F7 differences, rounding ties, tails and extreme logits.
        x = torch.zeros(1027, 49)
        x[:-2, 1:45] = (torch.arange(-1025, 0)[:, None] / 128)
        x[::2, 45:48] = torch.tensor([-8.001, -.03125, -.09375])
        x[:, -1] = -torch.inf
        x[-2, ::2] = 300
        x[-2, 1::2] = -300
        x[-1] = -torch.inf
        actual = narrow.probability_codes(x)
        self.assertEqual(actual.dtype, torch.int32)
        self.assertTrue(torch.equal(actual, reference.probability_codes(x)))
        self.assertEqual(narrow.row_error_sum.item(), reference.row_error_sum.item())

    def test_post_max_f4_softmax_handles_shifted_logits_and_mask(self):
        model = nn.Linear(1, 1)
        _, candidate, _ = replace_modules(model, 'softmax', 12, 10, fixed_operators=('softmax',),
                                          softmax_precision='f4')
        x = torch.tensor([[0., -1., -7.9, -8.001, -torch.inf], [-torch.inf] * 5])
        actual = candidate.probability_codes(x)
        self.assertTrue(torch.equal(actual, candidate.probability_codes(x + 512)))
        self.assertEqual(actual[0, 3:].tolist(), [0, 0])
        self.assertEqual(actual[1].tolist(), [0] * 5)
        self.assertEqual(candidate.fixed_stats()['input_bits'], 8)

    def test_fixed_layernorm_preserves_epsilon_and_handles_wide_accumulation(self):
        norm = nn.LayerNorm(1536)
        with torch.no_grad():
            norm.weight.fill_(1.25)
            norm.bias.fill_(-.5)
        rsqrt = IntegerPWL('rsqrt')
        fixed = FixedLayerNorm(norm, rsqrt)
        x = torch.zeros(2, 1536)
        x[1, ::2] = -.03125
        x[1, 1::2] = .03125
        self.assertEqual(fixed.epsilon, 168)
        torch.testing.assert_close(fixed(x), ApproxLayerNorm(norm, rsqrt)(x), rtol=0, atol=2e-4)
        extreme = torch.full((1, 1536), -511.)
        extreme[:, ::2] = 511.
        # This exceeds the existing rsqrt table's range-reduction envelope. Its integer
        # accumulator still computes the variance without wrapping to a negative value.
        self.assertTrue(torch.isfinite(fixed(extreme)).all())
        self.assertEqual(rsqrt.stats()['outside'], 1)
        self.assertEqual(fixed.fixed_stats()['square_accumulator_unsigned_bits'], 41)

    def test_layernorm_variance_matches_direct_f14_square_sum(self):
        random = torch.Generator().manual_seed(30)
        for elements in (1, 3, 96, 192, 384, 768, 1536):
            codes = torch.randint(-32768, 32768, (32, elements), generator=random)
            codes[0, ::2] = -32768
            codes[0, 1::2] = 32767
            codes[1, ::2] = 0
            codes[1, 1::2] = -1
            codes[2, ::2] = 1
            codes[2, 1::2] = 0
            code_sum = codes.sum(-1, keepdim=True)
            total = code_sum << 8
            mean = total.sign() * ((total.abs() + elements // 2) // elements)
            centered = (codes << 8) - mean
            expected = (centered.square().sum(-1, keepdim=True) + elements * 8) // (elements * 16)
            actual = layernorm_variance(codes, code_sum, mean, (-1,), elements)
            self.assertTrue(torch.equal(actual, expected), f'{elements} input elements')

    def test_fixed_layernorm_12bit_changes_only_saturated_inputs(self):
        original = nn.LayerNorm(1536)
        reference = FixedLayerNorm(original, IntegerPWL('rsqrt', 8, 10))
        narrow = FixedLayerNorm(original, IntegerPWL('rsqrt', 8, 10), input_bits=12)
        x = torch.linspace(-32, 2047 / 64, 1536).repeat(2, 1)
        x[1, :2] = torch.tensor([-40., 40.])
        expected = reference.output_codes(x.clamp(-32, 2047 / 64))
        torch.testing.assert_close(narrow.output_codes(x), expected, rtol=0, atol=0)
        stats = narrow.fixed_stats()
        self.assertEqual(stats['input_saturated'], 2)
        self.assertEqual(stats['input_fraction_bits'], 6)
        self.assertEqual(stats['square_accumulator_unsigned_bits'], 33)

    def test_fixed_layernorm_f5_preserves_scale_and_extends_range(self):
        elements = 1536
        original = nn.LayerNorm(elements)
        reference = FixedLayerNorm(original, IntegerPWL('rsqrt', 8, 10))
        narrow = FixedLayerNorm(original, IntegerPWL('rsqrt', 8, 10), input_bits=12, input_fraction=5)
        codes = torch.randint(-2048, 2048, (32, elements), generator=torch.Generator().manual_seed(5))
        codes[0, ::2] = -2048
        codes[0, 1::2] = 2047
        code_sum = codes.sum(-1, keepdim=True)
        total = code_sum << 9
        mean = total.sign() * ((total.abs() + elements // 2) // elements)
        centered = (codes << 9) - mean
        expected = (centered.square().sum(-1, keepdim=True) + elements * 8) // (elements * 16)
        actual = layernorm_variance(codes, code_sum, mean, (-1,), elements, input_fraction=5)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        x = codes.to(torch.float32) / 32
        x[1, :2] = torch.tensor([-70., 70.])
        expected_output = reference.output_codes(x.clamp(-64, 2047 / 32))
        torch.testing.assert_close(narrow.output_codes(x), expected_output, rtol=0, atol=0)
        stats = narrow.fixed_stats()
        self.assertEqual(stats['input_saturated'], 2)
        self.assertEqual(stats['input_fraction_bits'], 5)
        self.assertEqual(stats['square_accumulator_unsigned_bits'], 33)

    def test_replace(self):
        m = nn.Sequential(nn.Linear(4, 4), nn.GELU(), nn.LayerNorm(4))
        _, _, count = replace_modules(m, 'gelu', 8, 8)
        self.assertEqual(count, 1)
        _, _, count = replace_modules(m, 'layernorm', 8, 8)
        self.assertEqual(count, 1)
        self.assertTrue(torch.isfinite(m(torch.randn(2, 4))).all())


if __name__ == '__main__':
    unittest.main()
