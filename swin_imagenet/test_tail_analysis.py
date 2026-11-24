"""Validate tail-sweep reuse and comparison plots without GPU inference."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from compare_predictions import load_run
from run_tail_analysis import BITS, ENTRIES, HERE, check_control, ensure_control, sweep_path, plot_results


class TestTailAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = HERE / 'results' / 'followup'
        cls.baseline, cls.baseline_rows = load_run(root / 'baseline.json')
        cls.result, cls.rows = load_run(root / 'gelu_asymptotic.json')

    def test_existing_tail_reference_is_compatible(self):
        check_control(self.result, self.baseline, 'gelu', 16, 10)

    def test_reject_changed_lut_source_policy_or_incomplete_result(self):
        changes = ({'gelu_tail': 'extrapolate'}, {'entries': 8}, {'image_count': 32},
                   {'source_sha256': {}}, {'lut_sha256': {'gelu': 'changed'}},
                   {'dataset_fingerprint': 'other-dataset'},
                   {'replacement_counts': {'gelu': 0, 'layernorm': 0, 'softmax_function_override': False}})
        for change in changes:
            with self.subTest(change=change):
                result = copy.deepcopy(self.result)
                result.update(change)
                with self.assertRaises(ValueError):
                    check_control(result, self.baseline, 'gelu', 16, 10)

    def test_reuse_validated_result_without_starting_inference(self):
        path = HERE / 'results' / 'followup' / 'gelu_asymptotic.json'
        with patch('run_tail_analysis.execute') as execute:
            result, rows, comparison = ensure_control(path, self.baseline, self.baseline_rows,
                                                      'gelu', 16, 10, 4, False)
            execute.assert_not_called()
        self.assertEqual(len(rows), 50000)
        self.assertAlmostEqual(comparison['top1_drop_pp'], .032)
        self.assertEqual(result['gelu_tail'], 'asymptotic')

    def test_plot_only_missing_file_never_starts_inference(self):
        with tempfile.TemporaryDirectory() as directory, patch('run_tail_analysis.execute') as execute:
            with self.assertRaises(FileNotFoundError):
                ensure_control(Path(directory) / 'missing.json', self.baseline, self.baseline_rows,
                               'gelu', 8, 10, 4, True)
            execute.assert_not_called()

    def test_three_figures_render_from_comparison_data(self):
        # Use real sweep results and a flat controlled curve solely to verify rendering.
        sweep, rows = {}, []
        for e in ENTRIES:
            for bits in BITS:
                for mode in ('gelu', 'softmax', 'layernorm'):
                    sweep[(mode, e, bits)] = json.loads(sweep_path(HERE / 'results', mode, e, bits).read_text())
                d = sweep[('gelu', e, bits)]
                rows.append({'entries': e, 'bits': bits,
                             'extrapolate_top1_drop_pp': self.baseline['top1_percent'] - d['top1_percent'],
                             'extrapolate_top5_drop_pp': self.baseline['top5_percent'] - d['top5_percent'],
                             'controlled_top1_drop_pp': .032, 'controlled_top5_drop_pp': -.012})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plot_results(rows, sweep, self.baseline,
                         [{'run': 'Baseline', 'top1_drop_pp': 0}, {'run': 'Test fixture', 'top1_drop_pp': .032}], output)
            for name in ('gelu_tail_comparison.png', 'accuracy_drop_tail_control.png', 'combined_tail_comparison.png'):
                self.assertGreater((output / name).stat().st_size, 10000)


if __name__ == '__main__':
    unittest.main()
