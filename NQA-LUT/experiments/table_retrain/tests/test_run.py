import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run  # noqa: E402
from qpwl import QPWL  # noqa: E402  (run.py puts the repo root on sys.path)


def write_export(directory, config, *, version=True, best_epoch=True):
    directory.mkdir(parents=True, exist_ok=True)
    entries, bits = config["num_entries"], config["bits"]
    qat = dict(func_name=config["func_name"], num_entries=entries, x_range=config["x_range"], bits=bits,
               mae=0.0, mse=0.0, point={"int_vals": list(range(entries - 1)), "shift": 0},
               piece=[{"k": 1, "b": 0, "shift": 0}] * entries)
    if version:
        qat = {"quantization_version": 2, **qat}
    pretrain = {"config": {}, "mae": 0.0, "mse": 0.0}
    if best_epoch:
        pretrain.update(best_epoch=1, best_total_loss=0.0)
    name = f"qpwl_e{entries}b{bits}"
    (directory / f"{name}.json").write_text(json.dumps(qat))
    (directory / f"{name}.pt").write_bytes(b"")
    (directory / f"{entries}entry.json").write_text(json.dumps(pretrain))
    (directory / f"{entries}entry.pt").write_bytes(b"")


class TestPrepare(unittest.TestCase):
    def test_all_fifteen_original_settings_are_preserved_and_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = run.prepare(tuple(run.GROUPS), experiment=root / "exp", root=root)
            self.assertEqual(len(jobs), 15)
            for group, name, path, config in jobs:
                original = yaml.safe_load((run.GROUPS[group][0] / f"{name}.yaml").read_text())
                self.assertEqual({k: v for k, v in config.items() if k != "output_dir"}, original)
                self.assertEqual(yaml.safe_load(path.read_text()), config)
                self.assertEqual(config["output_dir"], f"exp/training/{group}/{name}")

    def test_prepare_rejects_changes_to_original_training_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.prepare(("table1",), experiment=root / "exp", root=root)
            path = root / "exp" / "configs" / "table1" / "gelu.yaml"
            config = yaml.safe_load(path.read_text())
            config["bits"] += 1
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, "differs from original"):
                run.prepare(("table1",), experiment=root / "exp", root=root)

    def test_existing_configs_match_prepare(self):
        # The committed configs are exactly what prepare() would write (no ValueError, same content).
        for group, name, path, config in run.prepare(tuple(run.GROUPS)):
            self.assertEqual(yaml.safe_load(path.read_text()), config)


class TestCompletion(unittest.TestCase):
    config = {"func_name": "gelu", "num_entries": 8, "bits": 8, "x_range": [-4.0, 4.0], "output_dir": "out"}

    def test_complete_export_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_export(Path(tmp) / "out", self.config)
            self.assertTrue(run.completed(self.config, root=Path(tmp)))

    def test_missing_files_mean_not_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(run.completed(self.config, root=Path(tmp)))

    def test_old_exporter_or_pretrain_is_rejected(self):
        for kwargs in ({"version": False}, {"best_epoch": False}):
            with self.subTest(**kwargs), tempfile.TemporaryDirectory() as tmp:
                write_export(Path(tmp) / "out", self.config, **kwargs)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    run.completed(self.config, root=Path(tmp))

    def test_export_for_other_settings_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_export(Path(tmp) / "out", {**self.config, "x_range": [-2.0, 2.0]})
            with self.assertRaisesRegex(ValueError, "does not match"):
                run.completed(self.config, root=Path(tmp))

    def test_train_runs_only_incomplete_jobs(self):
        jobs = [("table1", "a", Path("a.yaml"), {"output_dir": "a"}), ("table1", "b", Path("b.yaml"), {"output_dir": "b"})]
        state = {"a": True, "b": False}

        def fake_completed(config):
            return state[config["output_dir"]]

        def fake_run(cmd, cwd, check):
            state["b"] = True
        with mock.patch.object(run, "completed", side_effect=fake_completed), \
                mock.patch.object(run.subprocess, "run", side_effect=fake_run) as called:
            run.train(jobs)
        self.assertEqual(called.call_count, 1)
        self.assertEqual(called.call_args.args[0][1:], ["train.py", "--config", "b.yaml"])


class TestEvaluation(unittest.TestCase):
    def test_quantize_matches_qpwl(self):
        values = torch.tensor([-3.7, -0.4, 0.0, 0.9, 1.75])
        for bits in (8, 10, 12):
            fake = QPWL.shift_scaling_quantize(mock.Mock(bit_max=2.0 ** (bits - 1)), values, False)
            ints, shift = run.quantize(values, bits)
            self.assertEqual(ints, fake[0].to(torch.int64).tolist())
            self.assertEqual(shift, int(fake[1]))

    def test_export_errors_match_retrained_records(self):
        for group in run.GROUPS:
            for path in sorted((run.EXPERIMENT / "configs" / group).glob("*.yaml")):
                config = yaml.safe_load(path.read_text())
                export = run.ROOT / config["output_dir"] / f"{run.qat_name(config)}.json"
                saved = json.loads(export.read_text())
                errors = run.export_errors(export, config["func_name"], config["x_range"])
                for metric in ("mae", "mse"):
                    with self.subTest(group=group, function=path.stem, metric=metric):
                        self.assertAlmostEqual(errors[metric] / saved[metric], 1.0, delta=1e-3)

    def test_audit_detects_changed_coefficients(self):
        config = {"num_entries": 3, "bits": 8, "func_name": "gelu"}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "gelu"
            directory.mkdir()
            state = {"layer.0.weight": torch.ones(2, 1), "layer.0.bias": torch.tensor([0.4, -0.4]),
                     "parm_k.0": torch.tensor(0.5), "parm_k.1": torch.tensor(1.0), "parm_k.2": torch.tensor(0.25),
                     "parm_b.0": torch.tensor(0.0), "parm_b.1": torch.tensor(0.0), "parm_b.2": torch.tensor(0.0)}
            torch.save(state, directory / "qpwl_e3b8.pt")
            export = {"point": {"int_vals": [-102, 102], "shift": 8},  # breakpoints ±0.4 at 8 bits
                      "piece": [{"k": 1, "b": 0, "shift": 1}, {"k": 1, "b": 0, "shift": 0}, {"k": 1, "b": 0, "shift": 1}]}
            (directory / "qpwl_e3b8.json").write_text(json.dumps(export))
            with mock.patch.object(run, "ROOT", Path(tmp)):
                result = run.audit_original("g", "gelu", config, Path(tmp))
            self.assertTrue(result["points_match"])
            self.assertEqual(result["changed_pieces"], 1)  # last piece: export 0.5 vs model 0.25
            self.assertAlmostEqual(result["max_abs_slope_change"], 0.25)

    def test_results_cover_all_groups_and_feed_primitive_plot(self):
        results = run.EXPERIMENT / "results"
        with (results / "comparison.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({(r["group"], r["function"]) for r in rows}, set(run.PAPER))
        # norm_benchmark/plot_primitives.py reads these columns for its GELU fallback.
        self.assertTrue({"function", "group", "bits", "entries", "new_export_mse", "new_export_mae"} <= rows[0].keys())
        for name in ("report.md", "original_export_audit.csv", "nqa_lut_paper_comparison.md"):
            self.assertTrue((results / name).stat().st_size > 0, name)


if __name__ == "__main__":
    unittest.main()
