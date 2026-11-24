import unittest
import torch
from torch import nn
from ops import IntegerPWL, ApproxSoftmax, ApproxLayerNorm, scaled_positive, replace_modules
from evaluate import HuggingFaceImages
from PIL import Image


class TestOps(unittest.TestCase):
    def test_huggingface_images_converts_rgb_and_preserves_label(self):
        rows = [{'image': Image.new('L', (4, 4)), 'label': 42}]
        images = HuggingFaceImages(rows, lambda image: image.mode)
        self.assertEqual(images[0], ('RGB', 42))

    def test_integer_affine(self):
        lut = IntegerPWL('gelu')
        x = torch.tensor([-3.0, -0.25, 0., 0.5, 3.0])
        q = torch.round(x * 65536).long()
        idx = torch.searchsorted(lut.points, q, right=False)
        expected = (lut.k[idx].float() * (q.float() / 65536) + lut.b[idx].float()) * torch.pow(2., -lut.shifts[idx].float())
        torch.testing.assert_close(lut(x), expected)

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

    def test_replace(self):
        m = nn.Sequential(nn.Linear(4, 4), nn.GELU(), nn.LayerNorm(4))
        _, _, count = replace_modules(m, 'gelu', 8, 8)
        self.assertEqual(count, 1)
        _, _, count = replace_modules(m, 'layernorm', 8, 8)
        self.assertEqual(count, 1)
        self.assertTrue(torch.isfinite(m(torch.randn(2, 4))).all())


if __name__ == '__main__':
    unittest.main()
