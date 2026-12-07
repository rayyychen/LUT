"""Exercise cross-model evaluation without downloads."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torchvision import models

from compare_predictions import compare, load_run
from evaluate_other_swin import run_model


class TestOtherSwin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_swin_s_and_v2_t_baseline_and_all_routing_and_reuse(self):
        for name in ('swin_s', 'swin_v2_t'):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as directory:
                weights = models.get_model_weights(name).IMAGENET1K_V1
                template = getattr(models, name)(weights=None).eval()
                size = weights.transforms().crop_size[0]
                dataset = torch.utils.data.TensorDataset(torch.randn(1, 3, size, size), torch.tensor([2]))
                args = SimpleNamespace(model=name, device='cpu', batch_size=1, workers=0,
                                       entries=10, bits=8, ln_bits=8, input_bits=10,
                                       fixed_operators=[], max_images=1)
                with patch('evaluate_other_swin.models.get_model', side_effect=lambda *a, **kw: copy.deepcopy(template)):
                    baseline, baseline_rows = run_model(args, weights, dataset, 'fixture', 'baseline', Path(directory) / 'baseline.json')
                    result, rows = run_model(args, weights, dataset, 'fixture', 'all', Path(directory) / 'all.json')
                self.assertEqual(baseline['primitive_input_counts'], result['primitive_input_counts'])
                self.assertEqual(result['module_replacements'], sum(result['expected_module_counts'].values()))
                self.assertTrue(all(s['outside'] == 0 for s in result['lut_stats'].values()))
                self.assertTrue(all(s['input_bits'] == 10 for s in result['lut_stats'].values()))
                compare(baseline, baseline_rows, result, rows)
                self.assertEqual(load_run(Path(directory) / 'all.json')[0], result)
                with patch('evaluate_other_swin.models.get_model') as builder:
                    reused, _ = run_model(args, weights, dataset, 'fixture', 'all', Path(directory) / 'all.json')
                    builder.assert_not_called()
                self.assertEqual(reused['model'], f'torchvision {name} IMAGENET1K_V1')


if __name__ == '__main__':
    unittest.main()
