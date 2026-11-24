import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn

from experiments.norm_benchmark.benchmark import ExportedPWL
from qpwl import QPWL
from relunn import ReluNN


class IncreasingLoss(nn.Module):
    """Force the first evaluated state to be best, then continue updating it."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, pred, target):
        self.calls += 1
        return pred.square().mean() * 0 + self.calls


class TrainingFixTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.checkpoint = self.directory / "pretrain.pt"
        torch.save(ReluNN(3, (0.5, 4.0), "div", "mse").state_dict(), self.checkpoint)

    def make_qat(self, bits=8):
        return QPWL(3, (0.5, 4.0), "div", "mse", self.checkpoint, bits)

    def train_fixture(self, bits=8):
        model = self.make_qat(bits)
        with torch.no_grad():
            # One quantization can round 1.0001 to 1.0; requantization clips it.
            model.parm_k[0].fill_(-0.25)
            model.parm_b[0].fill_(1.0001)
        with patch("qpwl.setup_logging", return_value=Mock()), patch.object(model, "visual"):
            model.qat(total_epochs=1, lr=0, output_dir=self.directory)
        return model, self.directory / f"qpwl_e3b{bits}.json"

    def test_export_preserves_selected_quantization_and_metrics(self):
        for bits in (8, 10, 12):
            with self.subTest(bits=bits):
                model, path = self.train_fixture(bits)
                saved = json.loads(path.read_text())
                exported = ExportedPWL(path)
                self.assertEqual(model.parm_b[0].item(), 1.0)
                self.assertEqual(exported.intercepts[0].item(), 1.0)
                x = torch.linspace(0.5, 4.0, 1000)
                torch.testing.assert_close(exported.pwl_forward(x), model.pwl_forward(x), rtol=0, atol=0)
                delta = exported.pwl_forward(x) - 1 / x
                self.assertEqual(saved["mse"], delta.square().mean().item())
                self.assertEqual(saved["mae"], delta.abs().mean().item())

    def test_reloaded_checkpoint_preserves_points_coefficients_and_scales(self):
        model, path = self.train_fixture()
        restored = self.make_qat()
        restored.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
        restored.get_qpwl_params()
        saved = json.loads(path.read_text())
        self.assertEqual(restored.points, saved["point"])
        self.assertEqual(restored.piece, saved["piece"])
        x = torch.linspace(0.5, 4.0, 1000)
        torch.testing.assert_close(restored.pwl_forward(x), model.pwl_forward(x), rtol=0, atol=0)

    def test_export_preserves_breakpoint_scale_at_power_of_two_boundary(self):
        pretrain = ReluNN(3, (0.5, 4.0), "div", "mse")
        with torch.no_grad():
            pretrain.layer[0].weight.fill_(1)
            pretrain.layer[0].bias.copy_(torch.tensor([-0.7501, -1.0001]))
        torch.save(pretrain.state_dict(), self.checkpoint)
        model, path = self.train_fixture()
        exported = ExportedPWL(path)
        self.assertEqual(model.pwl_p[-1].item(), 1.0)
        torch.testing.assert_close(exported.points, model.pwl_p, rtol=0, atol=0)

    def test_best_checkpoint_is_independent_and_matches_measured_loss(self):
        model = ReluNN(3, (0.5, 4.0), "div", "mse")
        initial = {key: value.clone() for key, value in model.state_dict().items()}
        model.criterion = IncreasingLoss()
        with patch("relunn.setup_logging", return_value=Mock()), patch.object(model, "visual"):
            best_loss = model.train_model(total_epochs=3, warmup_epochs=1, base_lr=0.1,
                                          weight_decay=0.1, range_weight=0, prox_weight=0,
                                          output_dir=self.directory)
        self.assertEqual(best_loss, 1)
        metadata = json.loads((self.directory / "3entry.json").read_text())
        self.assertEqual(metadata["best_epoch"], 0)
        self.assertEqual(metadata["best_total_loss"], 1)
        saved = torch.load(self.directory / "3entry.pt", weights_only=True)
        for key, value in initial.items():
            torch.testing.assert_close(saved[key], value, rtol=0, atol=0)
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
