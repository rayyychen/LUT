"""Audit all exported configurations and their integration into torchvision Swin."""
import copy
import json
import math
import unittest

import torch
from torch import nn
from torchvision import models

from evaluate import use_softmax
from ops import ApproxLayerNorm, ApproxSoftmax, IntegerPWL, replace_modules, scaled_positive


class ExactPrimitive(nn.Module):
    def __init__(self, name, lo=0):
        super().__init__()
        self.name, self.lo = name, lo

    def forward(self, x):
        return {'exp': torch.exp, 'div': torch.reciprocal, 'rsqrt': torch.rsqrt}[self.name](x)


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_all_exports_match_independent_fixed_point_reference(self):
        for name in ('gelu', 'exp', 'div', 'rsqrt'):
            for entries in (8, 10, 12, 16):
                for bits in (8, 10, 12):
                    for input_bits in (8, 10):
                        with self.subTest(name=name, entries=entries, bits=bits, input_bits=input_bits):
                            lut = IntegerPWL(name, entries, bits, input_bits=input_bits)
                            p = json.loads(lut.path.read_text())
                            points = [v * 2.0 ** -p['point']['shift'] for v in p['point']['int_vals']]
                            signed = name in ('gelu', 'exp')
                            expected_shift = input_bits - (4 if name == 'exp' else 3 if signed else 2)
                            self.assertEqual(lut.input_shift, expected_shift)
                            self.assertEqual(lut.stats()['input_signed'], signed)
                            step = 2.0 ** -expected_shift
                            magnitude = 2 ** (input_bits - int(signed))
                            lower = -magnitude if signed else 0
                            upper = magnitude - 1
                            probes = [(lower - 2) * step, lut.lo, 0., lut.hi, (upper + 2) * step]
                            probes += [v + delta * step for v in points for delta in (-1, 0, 1)]
                            expected = []
                            for x in probes:
                                qx = min(upper, max(lower, round(x / step))) * step
                                piece = p['piece'][sum(qx > point for point in points)]
                                expected.append((math.floor(piece['k'] * qx) + piece['b']) *
                                                2.0 ** -piece['shift'])
                            torch.testing.assert_close(lut(torch.tensor(probes)), torch.tensor(expected),
                                                       rtol=0, atol=0)
                            self.assertEqual(lut.stats()['input_saturated'], 2 if name == 'exp' else 3)

    def test_all_scaled_exports_across_paper_shift_range(self):
        # Paper fixed shifts cover div up to 2048 and rsqrt up to 16384; small inputs are shifted up.
        for name, upper, reference in (('div', 2048, torch.reciprocal), ('rsqrt', 16384, torch.rsqrt)):
            x = torch.cat([torch.logspace(-30, math.log10(upper) - 1e-4, 401),
                           torch.tensor([0.25, 0.5, 4., 32., 64., 256., 1024.])])
            for entries in (8, 10, 12, 16):
                for bits in (8, 10, 12):
                    with self.subTest(name=name, entries=entries, bits=bits):
                        lut = IntegerPWL(name, entries, bits)
                        actual = scaled_positive(lut, x, name)
                        self.assertTrue(torch.isfinite(actual).all())
                        self.assertTrue((actual > 0).all())
                        self.assertEqual(lut.outside.item(), 0)
                        self.assertLess(((actual / reference(x)) - 1).abs().max().item(), .05)

    def test_paper_shift_stages_map_into_lut_range(self):
        for name, lo, hi, stages in (('div', .5, 4., (4, 32, 256)), ('rsqrt', .25, 4., (4, 64, 1024))):
            seen = []
            x = torch.tensor([lo, 3.999, *stages, *(t * 0.999 for t in stages), 1e-3, 1e-20])
            scaled_positive(lambda u: seen.append(u) or u, x, name)
            self.assertTrue(((seen[0] >= lo) & (seen[0] < hi)).all(), name)
            # Values at a stage boundary land exactly on the LUT lower bound.
            self.assertTrue(torch.all(seen[0][2:2 + len(stages)] == lo), name)

    def test_exact_primitives_preserve_wrapper_semantics(self):
        torch.manual_seed(21)
        x = torch.randn(2, 7, 96) * 3 + 2
        original = nn.LayerNorm(96)
        with torch.no_grad():
            original.weight.copy_(torch.randn(96))
            original.bias.copy_(torch.randn(96))
        wrapper = ApproxLayerNorm(original, ExactPrimitive('rsqrt'))
        torch.testing.assert_close(wrapper(x), original(x), rtol=2e-5, atol=3e-6)
        # Without tail removal, exact exp/reciprocal must recover native softmax.
        wrapper = ApproxSoftmax(ExactPrimitive('exp', float('-inf')), ExactPrimitive('div'))
        torch.testing.assert_close(wrapper(x), x.softmax(-1), rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(wrapper(torch.zeros(2, 49)), torch.full((2, 49), 1 / 49))

    def test_all_softmax_exports_handle_equal_and_masked_logits(self):
        x = torch.stack([torch.zeros(49), -torch.arange(49).float(), torch.full((49,), -100.)])
        x[2, 0] = 0
        for entries in (8, 10, 12, 16):
            for bits in (8, 10, 12):
                with self.subTest(entries=entries, bits=bits):
                    wrapper = ApproxSoftmax(IntegerPWL('exp', entries, bits), IntegerPWL('div', entries, bits))
                    result = wrapper(x)
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertTrue((result >= 0).all())
                    self.assertTrue((result[2, 1:] == 0).all())
                    torch.testing.assert_close(result.sum(-1), torch.ones(3), rtol=.03, atol=0)

    def test_full_swin_replacements_and_exact_per_image_counts(self):
        # No pretrained downloads or ImageNet needed: verify actual torchvision routing.
        torch.manual_seed(7)
        baseline = models.swin_t(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        counts = {'gelu': 0, 'rsqrt': 0, 'exp': 0, 'div': 0}
        handles = []

        def gelu_hook(module, inputs):
            counts['gelu'] += inputs[0].numel()

        def norm_hook(module, inputs):
            counts['rsqrt'] += inputs[0].numel() // torch.tensor(module.normalized_shape).prod().item()

        for module in baseline.modules():
            if isinstance(module, nn.GELU):
                handles.append(module.register_forward_pre_hook(gelu_hook))
            elif isinstance(module, nn.LayerNorm):
                handles.append(module.register_forward_pre_hook(norm_hook))
        native_softmax = torch.nn.functional.softmax

        def tracked(x, dim=None, **kwargs):
            counts['exp'] += x.numel()
            counts['div'] += x.numel() // x.shape[dim]
            return native_softmax(x, dim=dim, **kwargs)

        with torch.inference_mode(), use_softmax(tracked):
            baseline(x)
        for handle in handles:
            handle.remove()
        self.assertEqual(counts, {'gelu': 5720064, 'rsqrt': 22442, 'exp': 2189712, 'div': 44688})
        for mode, expected in (('gelu', 12), ('softmax', 0), ('layernorm', 29)):
            with self.subTest(mode=mode):
                model = copy.deepcopy(baseline)
                luts, softmax, replacements = replace_modules(model, mode, 8, 8)
                self.assertEqual(replacements, expected)
                with torch.inference_mode(), use_softmax(softmax):
                    output = model(x)
                self.assertEqual(output.shape, (1, 1000))
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
                for name, lut in luts.items():
                    self.assertEqual(lut.count.item(), counts[name])


if __name__ == '__main__':
    unittest.main()
