import json
import unittest

import torch

from experiments.norm_benchmark.benchmark import ROOT, ExportedPWL, evaluate, scaled_lookup


class ExactFunction:
    def __init__(self, name):
        self.name = name

    def pwl_forward(self, x):
        if self.name == "exp":
            return torch.exp(x)
        return x.reciprocal() if self.name == "div" else torch.rsqrt(x)


class BenchmarkTests(unittest.TestCase):
    def test_scaling_restores_both_functions_at_boundaries(self):
        x = torch.tensor([1e-5, 0.0625, 0.125, 0.25, 0.5, 3.999, 4.,
                          31.999, 32., 63.999, 64., 255.999, 256.,
                          1023.999, 1024., 2048.])
        for name in ("div", "rsqrt"):
            for dynamic in (False, True):
                with self.subTest(name=name, dynamic=dynamic):
                    y, stats = scaled_lookup(ExactFunction(name), x, name, dynamic)
                    torch.testing.assert_close(y, ExactFunction(name).pwl_forward(x))
                    self.assertEqual(stats["outside_fraction"], 0)

    def test_corrected_div_shift9_and_out_of_range_rejection(self):
        model = ExportedPWL(ROOT / "table2" / "log_e8" / "div" / "qpwl_e8b8.json")
        x = torch.tensor([256., 512., 2048.])
        y, stats = scaled_lookup(model, x, "div")
        torch.testing.assert_close(y, model.pwl_forward(x / 512) / 512)
        self.assertTrue(torch.all(y > 0))
        self.assertEqual(stats["outside_fraction"], 0)
        for name, value in (("div", 2049.), ("rsqrt", 16385.)):
            with self.assertRaises(ValueError):
                scaled_lookup(ExactFunction(name), torch.tensor([value]), name)

    def test_invalid_scaling_inputs_rejected(self):
        for value in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                scaled_lookup(ExactFunction("div"), torch.tensor([value]), "div")

    def test_original_export_reproduces_logged_error(self):
        for name in ("exp", "div", "rsqrt"):
            path = ROOT / "table2" / "log_e8" / name / "qpwl_e8b8.json"
            saved = json.loads(path.read_text())
            model = ExportedPWL(path)
            x = torch.linspace(*saved["x_range"], 1000)
            delta = model.pwl_forward(x) - ExactFunction(name).pwl_forward(x)
            self.assertAlmostEqual(delta.abs().mean().item(), saved["mae"], delta=2e-7)
            self.assertAlmostEqual(delta.square().mean().item(), saved["mse"], delta=2e-7)

    def test_mask_constant_and_tail_cases(self):
        models = {name: ExactFunction(name) for name in ("exp", "div", "rsqrt")}
        sm = [("masked", torch.tensor([[0., 0., -torch.inf]])),
              ("tail", torch.tensor([[0., -9., -20.]]))]
        ln = [("constant", torch.ones(2, 4))]
        with torch.no_grad():
            records = evaluate(models, sm, ln, 1e-5)
        for row in records:
            self.assertEqual(row["nonfinite_row_fraction"], 0)
            if row["operator"] == "layernorm":
                self.assertEqual(row["max_abs"], 0)
            if row["case"] == "masked":
                self.assertLess(row["max_abs"], 1e-7)
        tail = [r for r in records if r["case"] == "tail" and r["variant"] == "tail_only"][0]
        self.assertGreater(tail["max_abs"], 0)


if __name__ == "__main__":
    unittest.main()
