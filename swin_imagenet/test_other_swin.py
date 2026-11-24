"""Exercise cross-model evaluation and compact combinations without downloads."""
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
from run_small_combinations import build_summary, plot_summary
from run_tail_analysis import HERE, check_control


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
                                       entries=10, bits=8, max_images=1)
                with patch('evaluate_other_swin.models.get_model', side_effect=lambda *a, **kw: copy.deepcopy(template)):
                    baseline, baseline_rows = run_model(args, weights, dataset, 'fixture', 'baseline', Path(directory) / 'baseline.json')
                    result, rows = run_model(args, weights, dataset, 'fixture', 'all', Path(directory) / 'all.json')
                self.assertEqual(baseline['primitive_input_counts'], result['primitive_input_counts'])
                self.assertEqual(result['module_replacements'], sum(result['expected_module_counts'].values()))
                self.assertTrue(all(s['outside'] == 0 for s in result['lut_stats'].values()))
                compare(baseline, baseline_rows, result, rows)
                self.assertEqual(load_run(Path(directory) / 'all.json')[0], result)
                with patch('evaluate_other_swin.models.get_model') as builder:
                    reused, _ = run_model(args, weights, dataset, 'fixture', 'all', Path(directory) / 'all.json')
                    builder.assert_not_called()
                self.assertEqual(reused['model'], f'torchvision {name} IMAGENET1K_V1')

    def test_compact_combination_modes_and_incremental_summary(self):
        root = HERE / 'results'
        baseline, baseline_rows = load_run(root / 'followup/baseline.json')
        all_result, all_rows = load_run(root / 'tail_control/all_asymptotic.json')
        # Derive a metadata fixture from a real controlled run to check the joint-mode contract.
        joint = copy.deepcopy(all_result)
        joint['mode'] = 'gelu_softmax'
        joint['lut_stats'].pop('rsqrt')
        joint['lut_sha256'].pop('rsqrt')
        joint['replacement_counts']['layernorm'] = 0
        check_control(joint, baseline, 'gelu_softmax', 16, 10)
        gelu, gelu_rows = load_run(root / 'followup/gelu_asymptotic.json')
        runs = {'gelu_e10b8': (gelu, gelu_rows), 'gelu_softmax_e10b8': (joint, all_rows),
                'all_e10b8': (all_result, all_rows), 'all_e16b10': (all_result, all_rows)}
        result = build_summary(baseline, baseline_rows, runs)
        self.assertEqual(len(result['comparisons']), 4)
        self.assertEqual(len(result['incremental_comparisons']), 3)
        self.assertEqual(result['incremental_comparisons']['add_layernorm_e8b8']['top1_drop_pp'], 0)
        with tempfile.TemporaryDirectory() as directory:
            plot_summary(result, Path(directory))
            self.assertGreater((Path(directory) / 'combination_comparison.png').stat().st_size, 10000)
        runs['all_e10b8'] = (copy.deepcopy(all_result), all_rows)
        runs['all_e10b8'][0]['lut_sha256']['exp'] = 'changed'
        with self.assertRaises(ValueError):
            build_summary(baseline, baseline_rows, runs)


if __name__ == '__main__':
    unittest.main()
