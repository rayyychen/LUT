"""Regression tests for GELU tail control, combination runs, reuse checks and paired analysis."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torchvision import models

from analyze_gelu_inputs import RangeStats, main as analyze_main
from compare_predictions import compare, load_run, paired_counts, main as compare_main
from evaluate import main as evaluate_main, use_softmax
from ops import ApproxGELU, IntegerPWL, replace_modules


class FakeHF:
    features = {'label': SimpleNamespace(names=list(range(1000)))}
    _fingerprint = 'synthetic-test-dataset'

    def __len__(self):
        return 50000

    def __getitem__(self, index):
        return {'image': Image.new('RGB', (240, 240), (index % 256, 30, 50)), 'label': index % 1000}


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_tail_policy_keeps_boundaries_and_changes_only_strict_tails(self):
        lut = IntegerPWL('gelu', 16, 10)
        wrapper = ApproxGELU(lut)
        x = torch.tensor([-32., -5., -4., -1., 0., 1., 4., 5., 32.])
        actual = wrapper(x)
        inside = (x >= -4) & (x <= 4)
        torch.testing.assert_close(actual[inside], IntegerPWL('gelu', 16, 10)(x[inside]), rtol=0, atol=0)
        self.assertEqual(actual[:2].tolist(), [0., 0.])
        torch.testing.assert_close(actual[-2:], x[-2:], rtol=0, atol=0)
        self.assertEqual(wrapper.negative_tail.item(), 2)
        self.assertEqual(wrapper.positive_tail.item(), 2)

    def test_range_counts_all_channels_and_strict_boundaries(self):
        stats = RangeStats('cpu')
        x = torch.zeros(2, 64)
        x[0, 1:8] = torch.tensor([-7., -6., -5., -4., 4., 5., 6.])
        x[1, 3:6] = torch.tensor([7., float('nan'), float('inf')])
        stats.add(x)
        r = stats.result()
        self.assertEqual(r['finite_count'], 126)
        self.assertEqual(r['nonfinite_count'], 2)
        for threshold, expected in ((4, 6), (5, 4), (6, 2)):
            self.assertEqual(r['ranges'][str(threshold)]['outside_count'], expected)
            self.assertAlmostEqual(r['ranges'][str(threshold)]['outside_percent'], 100 * expected / 126)
        self.assertEqual((r['min'], r['max']), (-7., 7.))

    def test_softmax_override_restored_on_failure(self):
        original = torch.nn.functional.softmax
        with self.assertRaises(RuntimeError):
            with use_softmax(lambda x: x):
                raise RuntimeError('test')
        self.assertIs(torch.nn.functional.softmax, original)

    def test_combined_model_calls_all_selected_luts(self):
        torch.manual_seed(2)
        for mode, expected in (('gelu_softmax', 12), ('all', 41)):
            with self.subTest(mode=mode):
                model = models.swin_t(weights=None).eval()
                luts, softmax, count = replace_modules(model, mode, 16, 10, ln_entries=8, ln_bits=8)
                self.assertEqual(count, expected)
                self.assertEqual(luts['gelu'].k.numel(), 16)
                self.assertEqual(luts['exp'].k.numel(), 16)
                if mode == 'all':
                    self.assertEqual(luts['rsqrt'].k.numel(), 8)
                    self.assertIn('e8b8', str(luts['rsqrt'].path))
                with torch.inference_mode(), use_softmax(softmax):
                    output = model(torch.randn(1, 3, 224, 224))
                self.assertTrue(torch.isfinite(output).all())
                expected_counts = {'gelu': 5720064, 'exp': 2189712, 'div': 44688, 'rsqrt': 22442}
                for name, lut in luts.items():
                    self.assertEqual(lut.count.item(), expected_counts[name])

    def test_prediction_transitions_and_mismatched_order(self):
        def row(index, label, prediction):
            return {'index': index, 'label': label, 'top1': prediction}
        a = [row(0, 1, 1), row(1, 2, 0), row(2, 3, 3), row(3, 4, 0)]
        b = [row(0, 1, 0), row(1, 2, 2), row(2, 3, 3), row(3, 4, 5)]
        self.assertEqual(paired_counts(a, b), {'both_correct': 1, 'correct_to_wrong': 1,
                         'wrong_to_correct': 1, 'both_wrong': 1, 'top1_prediction_changed': 3})
        with self.assertRaises(ValueError):
            paired_counts(a, list(reversed(b)))

    def run_evaluate(self, template, path, mode, *extra):
        argv = ['evaluate.py', '--huggingface', '--device', 'cpu', '--workers', '0',
                '--batch-size', '2', '--max-images', '2', '--mode', mode, '--entries', '16',
                '--bits', '10', '--ln-entries', '8', '--ln-bits', '8', '--save-predictions',
                '--output', str(path), *extra]
        out = io.StringIO()
        with patch.object(sys, 'argv', argv), patch('datasets.load_dataset', return_value=FakeHF()), \
             patch('evaluate.models.swin_t', side_effect=lambda **kw: copy.deepcopy(template)) as builder, \
             contextlib.redirect_stdout(out):
            evaluate_main()
        return builder, out.getvalue()

    def test_evaluation_and_prediction_artifacts_end_to_end(self):
        torch.manual_seed(3)
        template = models.swin_t(weights=None).eval()
        with tempfile.TemporaryDirectory() as directory:
            runs = {}
            paths = []
            for mode in ('baseline', 'gelu', 'gelu_softmax', 'all'):
                path = Path(directory) / f'{mode}.json'
                self.run_evaluate(template, path, mode)
                runs[mode] = load_run(path)
                paths.append(path)
            baseline, baseline_rows = runs['baseline']
            for result, rows in runs.values():
                summary = compare(baseline, baseline_rows, result, rows)
                transitions = summary['top1_transitions']
                self.assertEqual(sum(transitions[k] for k in ('both_correct', 'both_wrong', 'correct_to_wrong', 'wrong_to_correct')), 2)
            result, rows = runs['all']
            self.assertEqual(result['replacement_counts'], {'gelu': 12, 'layernorm': 29, 'softmax_function_override': True})
            self.assertEqual(result['lut_stats']['gelu']['outside'], 0)
            report = Path(directory) / 'comparison.json'
            argv = ['compare_predictions.py', '--baseline', str(paths[0]),
                    '--runs', *map(str, paths[1:]), '--output', str(report)]
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                compare_main()
            comparison = json.loads(report.read_text())
            self.assertEqual(len(comparison['comparisons']), 3)
            self.assertEqual(set(comparison['incremental_comparisons']), {'add_layernorm_e16b10'})
            changed = dict(result, dataset_fingerprint='different')
            with self.assertRaises(ValueError):
                compare(baseline, baseline_rows, changed, rows)
            prediction_path = Path(directory) / result['predictions_file']
            prediction_path.write_text('corrupt')
            with self.assertRaises(ValueError):
                load_run(Path(directory) / 'all.json')

    def test_reuse_skips_matching_output_and_rejects_stale_output(self):
        torch.manual_seed(4)
        template = models.swin_t(weights=None).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gelu.json'
            self.run_evaluate(template, path, 'gelu', '--reuse')
            first = path.read_text()
            builder, output = self.run_evaluate(template, path, 'gelu', '--reuse')
            builder.assert_not_called()
            self.assertIn('Reusing validated', output)
            self.assertEqual(path.read_text(), first)
            # Different settings or a stale source hash must not be silently reused.
            with self.assertRaisesRegex(ValueError, 'bits'):
                self.run_evaluate(template, path, 'gelu', '--reuse', '--bits', '8')
            with self.assertRaisesRegex(ValueError, 'input_bits'):
                self.run_evaluate(template, path, 'gelu', '--reuse', '--input-bits', '10')
            stale = json.loads(first)
            stale['source_sha256']['ops.py'] = 'old'
            path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, 'source_sha256'):
                self.run_evaluate(template, path, 'gelu', '--reuse')

    def test_fixed_operator_selection_and_paired_evaluation(self):
        torch.manual_seed(6)
        template = models.swin_t(weights=None).eval()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_evaluate(template, root / 'control.json', 'all')
            control, control_rows = load_run(root / 'control.json')
            for operators in (('softmax',), ('layernorm',), ('softmax', 'layernorm')):
                with self.subTest(operators=operators):
                    path = root / ('-'.join(operators) + '.json')
                    self.run_evaluate(template, path, 'all', '--fixed-operators', *operators)
                    result, rows = load_run(path)
                    self.assertEqual(result['fixed_operators'], sorted(operators))
                    self.assertEqual(result['replacement_counts'], control['replacement_counts'])
                    self.assertEqual(result['fixed_operator_input_bits'], 16)
                    self.assertEqual(result['fixed_intermediate_bits'], 64)
                    self.assertEqual(result['lut_sha256'], control['lut_sha256'])
                    self.assertEqual(set(result['fixed_operator_stats']), set(operators))
                    self.assertEqual(compare(control, control_rows, result, rows)['top1_percent'], result['top1_percent'])
                    with self.assertRaisesRegex(ValueError, 'fixed_operators'):
                        self.run_evaluate(template, path, 'all', '--reuse')

    def test_distribution_command_counts_complete_random_image_subset(self):
        torch.manual_seed(5)
        template = models.swin_t(weights=None).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ranges.json'
            argv = ['analyze_gelu_inputs.py', '--images', '2', '--batch-size', '2', '--workers', '0',
                    '--device', 'cpu', '--output', str(path)]
            with patch.object(sys, 'argv', argv), patch('datasets.load_dataset', return_value=FakeHF()), \
                 patch('analyze_gelu_inputs.models.swin_t', return_value=template), \
                 contextlib.redirect_stdout(io.StringIO()):
                analyze_main()
            result = json.loads(path.read_text())
            self.assertEqual(len(result['layers']), 12)
            self.assertEqual(result['overall']['finite_count'], 2 * 5720064)
            self.assertEqual(len(set(result['image_indices'])), 2)
            for threshold in ('4', '5', '6'):
                self.assertEqual(result['overall']['ranges'][threshold]['outside_count'],
                                 sum(v['ranges'][threshold]['outside_count'] for v in result['layers'].values()))


if __name__ == '__main__':
    unittest.main()
