"""Train through train.py/YAML, then benchmark FP32 Softmax and LayerNorm."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

RANGES = {"gelu": (-4.0, 4.0), "exp": (-8.0, 0.0), "div": (0.5, 4.0), "rsqrt": (0.25, 4.0)}
TARGETS = {"gelu": torch.nn.functional.gelu, "exp": torch.exp,
           "div": lambda x: 1 / x, "rsqrt": lambda x: x ** -0.5}


def scaled_lookup(model, x, name, dynamic=False):
    """GQA ranges with DIV third shift corrected to 9; small-input amplification.

    No input clamping: the outer PWL segments extrapolate outside IR.
    Input scaling and output restoration are FP32, not integer shift emulation.
    """
    if not torch.all(torch.isfinite(x) & (x > 0)):
        raise ValueError(f"{name} requires finite positive inputs")
    lo, hi = RANGES[name]
    scale = torch.ones_like(x)
    if name == "div":
        scale = torch.where(x >= 4, 1 / 8, scale)
        scale = torch.where(x >= 32, 1 / 64, scale)
        # Treat Table 2's repeated shift 6 as a typo, per experiment setup.
        scale = torch.where(x >= 256, 1 / 512, scale)
    else:
        scale = torch.where(x >= 4, 1 / 16, scale)
        scale = torch.where(x >= 64, 1 / 256, scale)
        scale = torch.where(x >= 1024, 1 / 4096, scale)
    small = x < lo
    exponent = torch.ceil(torch.log2(lo / x).clamp_min(0))
    if name == "rsqrt":
        exponent = 2 * torch.ceil(exponent / 2)
    scale = torch.where(small, torch.pow(2.0, exponent), scale)
    if dynamic:
        exponent = torch.ceil(torch.log2(lo / x))
        if name == "rsqrt":
            exponent = 2 * torch.ceil(exponent / 2)
        scale = torch.pow(2.0, exponent)
    u = x * scale
    if not torch.all(torch.isfinite(u) & (u >= lo) & (u <= hi)):
        raise ValueError(f"{name}: scaled input outside [{lo}, {hi}]; extend the shift ranges")
    restoration = scale if name == "div" else torch.sqrt(scale)
    y = model.pwl_forward(u) * restoration
    thresholds = [4, 32, 256] if name == "div" else [4, 64, 1024]
    stats = {"input_min": x.min().item(), "input_max": x.max().item(),
             "scaled_min": u.min().item(), "scaled_max": u.max().item(),
             "small_fraction": small.float().mean().item(),
             "outside_fraction": ((u < lo) | (u > hi)).float().mean().item()}
    stats["ir_fraction"] = ((x >= lo) & (x < 4)).float().mean().item()
    for i, lower in enumerate(thresholds):
        mask = x >= lower
        if i < 2:
            mask &= x < thresholds[i + 1]
        stats[f"sr{i}_fraction"] = mask.float().mean().item()
    return y, stats


def errors(pred, reference):
    delta = pred.double() - reference
    finite_rows = torch.isfinite(pred).all(-1)
    relative = delta.norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-12)
    return {"mae": delta.abs().mean().item(), "mse": delta.square().mean().item(),
            "rmse": delta.square().mean().sqrt().item(),
            "max_abs": delta.abs().max().item(),
            "row_relative_l2_mean": relative.mean().item(),
            "nonfinite_row_fraction": (~finite_rows).float().mean().item()}


def softmax_cases(rows, generator):
    for n in (128, 512, 2048):
        base = torch.randn(rows, n, generator=generator)
        for spread in (0.0, 1.0, 4.0):
            yield f"n{n}_spread{spread:g}", base * spread
        masked = base.clone()
        masked[:, n // 2:] = -torch.inf
        yield f"n{n}_half_masked", masked


def layernorm_cases(rows, generator):
    for d in (128, 768):
        base = torch.randn(rows, d, generator=generator)
        for mean in (0.0, 16.0):
            for std in (0.0, 0.001, 0.1, 1.0, 8.0, 64.0):
                yield f"d{d}_mean{mean:g}_std{std:g}", base * std + mean


def evaluate(models, sm_cases, ln_cases, epsilon):
    result = []
    for case, x in sm_cases:
        reference = torch.softmax(x.double(), dim=-1)
        z = x - x.max(dim=-1, keepdim=True).values
        exact_e = torch.exp(z)
        raw_e = models["exp"].pwl_forward(z)
        tail = z < -8
        approx_e = torch.where(tail, 0.0, raw_e.clamp_min(0))
        clipped_e = torch.where(tail, 0.0, exact_e)
        for variant in ("fp32", "tail_only", "exp_only", "div_only", "both",
                        "div_dynamic", "both_dynamic"):
            e = approx_e if variant in ("exp_only", "both", "both_dynamic") else exact_e
            if variant == "tail_only":
                e = clipped_e
            denominator = e.sum(-1, keepdim=True)
            inverse, stats = scaled_lookup(models["div"], denominator, "div", "dynamic" in variant)
            pred = e * inverse if variant in ("div_only", "both", "div_dynamic", "both_dynamic") else e / denominator
            result.append({"operator": "softmax", "case": case, "variant": variant,
                           **errors(pred, reference), **stats,
                           "row_l1_mean": (pred.double() - reference).abs().sum(-1).mean().item(),
                           "sum_error_mean": (pred.double().sum(-1) - 1).abs().mean().item(),
                           "negative_fraction": (pred < 0).float().mean().item(),
                           "exp_tail_fraction": tail.float().mean().item(),
                           "raw_exp_negative_in_range_fraction": ((raw_e < 0) & ~tail).float().mean().item()})
    for case, x in ln_cases:
        centered64 = x.double() - x.double().mean(-1, keepdim=True)
        reference = centered64 * torch.rsqrt(centered64.square().mean(-1, keepdim=True) + epsilon)
        centered = x - x.mean(-1, keepdim=True)
        variance_eps = centered.square().mean(-1, keepdim=True) + epsilon
        inverse, stats = scaled_lookup(models["rsqrt"], variance_eps, "rsqrt")
        for variant in ("fp32", "rsqrt_only", "rsqrt_dynamic"):
            if variant == "rsqrt_dynamic":
                gain, variant_stats = scaled_lookup(models["rsqrt"], variance_eps, "rsqrt", True)
            else:
                gain = inverse if variant == "rsqrt_only" else torch.rsqrt(variance_eps)
                variant_stats = stats
            pred = centered * gain
            result.append({"operator": "layernorm", "case": case, "variant": variant,
                           **errors(pred, reference), **variant_stats,
                           "negative_gain_fraction": (gain < 0).float().mean().item(),
                           "output_mean_abs": pred.mean(-1).abs().mean().item()})
    return result


class ExportedPWL:
    """Decode the original train.py deployable JSON without further training."""

    def __init__(self, path):
        params = json.loads(Path(path).read_text())
        self.points = torch.tensor(params["point"]["int_vals"], dtype=torch.float32)
        self.points *= 2.0 ** -params["point"]["shift"]
        self.slopes = torch.tensor([p["k"] * 2.0 ** -p["shift"] for p in params["piece"]])
        self.intercepts = torch.tensor([p["b"] * 2.0 ** -p["shift"] for p in params["piece"]])
        if not torch.all(self.points[1:] > self.points[:-1]):
            raise ValueError(f"Collapsed/unsorted breakpoints in {path}")
        if len(self.slopes) != len(self.points) + 1:
            raise ValueError(f"Invalid segment count in {path}")

    def pwl_forward(self, x):
        indices = torch.searchsorted(self.points, x.contiguous(), right=False)
        return self.slopes[indices] * x + self.intercepts[indices]


def config_path(name, entries, bits, config_dir=None):
    return (config_dir if config_dir is not None else EXPERIMENT / "configs") / name / f"e{entries}b{bits}.yaml"


def prepare_configs(args):
    for name in RANGES:
        for entries in args.entries:
            for bits in args.bits:
                path = config_path(name, entries, bits, args.config_dir)
                if path.exists():
                    config = yaml.safe_load(path.read_text())
                    if (config["func_name"], config["num_entries"], config["bits"], tuple(config["x_range"])) != (
                            name, entries, bits, RANGES[name]):
                        raise ValueError(f"Config identity/range does not match benchmark: {path}")
                    continue  # Preserve user-edited training hyperparameters.
                if args.config_dir != EXPERIMENT / "configs":
                    raise FileNotFoundError(f"Missing custom training config: {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                config = {"func_name": name, "criterion_name": "mse", "num_entries": entries,
                          "x_range": list(RANGES[name]), "train": True, "train_epochs": 40000,
                          "train_lr": 1e-3, "weight_decay": 1e-4, "range_weight": 0.1,
                          "prox_weight": 0.1, "qat": True, "bits": bits,
                          "qat_epochs": 5000, "qat_lr": 1e-3,
                          "output_dir": str((EXPERIMENT / "training" / name / f"e{entries}b{bits}").relative_to(ROOT))}
                path.write_text(yaml.safe_dump(config, sort_keys=False))


def load_or_train(name, entries, bits, args):
    cfg_path = config_path(name, entries, bits, args.config_dir)
    config = yaml.safe_load(cfg_path.read_text())
    directory = ROOT / config["output_dir"]
    path = directory / f"qpwl_e{entries}b{bits}.json"
    if not path.exists():
        if args.eval_only:
            raise FileNotFoundError(f"Train first: python train.py --config {cfg_path.relative_to(ROOT)}")
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        subprocess.run([sys.executable, str(ROOT / "train.py"), "--config", str(cfg_path)],
                       cwd=ROOT, env=env, check=True)
    saved = json.loads(path.read_text())
    pretrain = json.loads((directory / f"{entries}entry.json").read_text())["config"]
    checks = {"total_epochs": "train_epochs", "base_lr": "train_lr",
              "weight_decay": "weight_decay", "range_weight": "range_weight", "prox_weight": "prox_weight"}
    if (any(pretrain[key] != config[value] for key, value in checks.items())
            or saved["total_epochs"] != config["qat_epochs"] or saved["lr"] != config["qat_lr"]
            or saved["bits"] != bits or saved["num_entries"] != entries
            or saved["func_name"] != name or tuple(saved["x_range"]) != RANGES[name]):
        raise ValueError(f"Training output differs from YAML; rerun train.py for {cfg_path.relative_to(ROOT)}")
    return ExportedPWL(path)


def save_results(records, args):
    fields = list(dict.fromkeys(key for row in records for key in row))
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(records)
    (args.output / "settings.json").write_text(json.dumps({
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "torch_version": torch.__version__, "input_dtype": "float32", "reference_dtype": "float64",
        "scaling": "GQA ranges with DIV third shift corrected to 9; dynamic amplification below IR",
        "out_of_range": "reject input outside IR after scaling; no extrapolation",
        "exp_policy": "below -8 -> zero; in-range negative approximation -> zero",
        "layernorm_affine": "gamma=1, beta=0", "dataset": "synthetic",
        "training_configs": {str(config_path(n, e, b, args.config_dir).relative_to(ROOT)):
                             yaml.safe_load(config_path(n, e, b, args.config_dir).read_text())
                             for n in RANGES for e in args.entries for b in args.bits},
    }, indent=2) + "\n")
    # Use the same exported LUT measurements for primitive plots and operators.
    with (args.output / "lut_errors.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["function", "bits", "entries", "mae", "mse", "pretrain_mse"])
        writer.writeheader()
        for name in RANGES:
            for entries in args.entries:
                for bits in args.bits:
                    config = yaml.safe_load(config_path(name, entries, bits, args.config_dir).read_text())
                    directory = ROOT / config["output_dir"]
                    model = ExportedPWL(directory / f"qpwl_e{entries}b{bits}.json")
                    x = torch.linspace(*RANGES[name], 1000)
                    target = TARGETS[name](x)
                    delta = model.pwl_forward(x) - target
                    pretrain = json.loads((directory / f"{entries}entry.json").read_text())
                    writer.writerow(dict(function=name, bits=bits, entries=entries,
                                         mae=delta.abs().mean().item(), mse=delta.square().mean().item(),
                                         pretrain_mse=pretrain["mse"]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    report = ["# Softmax / LayerNorm benchmark", "",
              "FP32 inputs and surrounding arithmetic; FP64 reference on the same inputs.",
              "Synthetic data, one training seed (train.py: 42); not a model accuracy result.",
              "Training uses the original train.py and YAML hyperparameters (see settings.json).",
              "DIV third-range shift is corrected from 6 to 9 (input/output scaled by 1/512).",
              "Small inputs are amplified dynamically. Scaled inputs outside IR are rejected.",
              "Additional dynamic variants map all positive inputs into IR using power-of-two scaling.",
              "Exp below -8 is zeroed; negative in-range exp approximations are zeroed.",
              "LayerNorm uses centered variance, epsilon=" + str(args.epsilon) + ", gamma=1, beta=0.", "",
              "| Operator / variant | Bits | Entries | Mean case RMSE | Max abs error | Outside IR |",
              "|---|---:|---:|---:|---:|---:|"]
    panels = (("softmax", "both"), ("softmax", "both_dynamic"),
              ("layernorm", "rsqrt_only"), ("layernorm", "rsqrt_dynamic"))
    for ax, (operator, variant) in zip(axes.flat, panels):
        matrix = torch.empty(len(args.bits), len(args.entries))
        for i, bits in enumerate(args.bits):
            for j, entries in enumerate(args.entries):
                group = [r for r in records if r["operator"] == operator and r["variant"] == variant
                         and r["bits"] == bits and r["entries"] == entries]
                avg = sum(r["rmse"] for r in group) / len(group)
                matrix[i, j] = avg
                report.append(f"| {operator} / {variant} | {bits} | {entries} | {avg:.6g} | "
                              f"{max(r['max_abs'] for r in group):.6g} | "
                              f"{sum(r['outside_fraction'] for r in group) / len(group):.2%} |")
        plot = ax.imshow(matrix.clamp_min(1e-30).log10().numpy(), aspect="auto")
        ax.set_xticks(range(len(args.entries)), args.entries)
        ax.set_yticks(range(len(args.bits)), args.bits)
        ax.set_xlabel("Entries")
        ax.set_ylabel("Bits")
        ax.set_title(operator + " / " + variant + ": log10(RMSE)")
        for i in range(len(args.bits)):
            for j in range(len(args.entries)):
                ax.text(j, i, f"{matrix[i,j]:.2e}", ha="center", va="center", fontsize=8, color="white")
        fig.colorbar(plot, ax=ax)
    fig.savefig(args.output / "error_heatmaps.png", dpi=160)
    plt.close(fig)
    report += ["", "Case means weight every synthetic case equally, including stress cases.",
               "These synthetic inputs are exploratory and do not represent model activation distributions.",
               "Primitive LUT errors: [MSE](primitive_mse.png) | [MAE](primitive_mae.png).",
               "The supplementary [error heatmaps](error_heatmaps.png) summarize these synthetic cases.",
               "See metrics.csv for per-case ablations, FP32 baseline, tail-only error, input ranges,",
               "shift-region fractions and invalid-output diagnostics."]
    (args.output / "report.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", nargs="+", type=int, default=[8, 10, 12])
    parser.add_argument("--entries", nargs="+", type=int, default=[8, 10, 12, 16])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Create YAMLs without training")
    mode.add_argument("--eval-only", action="store_true", help="Require existing training outputs")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--data-seed", type=int, default=43)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "results")
    parser.add_argument("--config-dir", type=Path, default=EXPERIMENT / "configs",
                        help="Directory containing existing per-function training YAMLs")
    args = parser.parse_args()
    args.config_dir = args.config_dir.resolve()
    if args.rows < 1 or args.epsilon <= 0 or any(b < 2 for b in args.bits) or any(e < 3 for e in args.entries):
        parser.error("rows and epsilon must be positive, bits >=2, entries >=3")
    prepare_configs(args)
    if args.prepare_only:
        print(f"YAML configs ready: {args.config_dir}")
        return
    if args.eval_only:
        for name in RANGES:
            for entries in args.entries:
                for bits in args.bits:
                    load_or_train(name, entries, bits, args)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    generator = torch.Generator().manual_seed(args.data_seed)
    sm_cases = list(softmax_cases(args.rows, generator))
    ln_cases = list(layernorm_cases(args.rows, generator))
    records = []
    for entries in args.entries:
        for bits in args.bits:
            print(f"Fitting/evaluating entries={entries}, bits={bits}", flush=True)
            models = {name: load_or_train(name, entries, bits, args) for name in RANGES}
            with torch.no_grad():
                rows = evaluate(models, sm_cases, ln_cases, args.epsilon)
            records.extend({"bits": bits, "entries": entries, **row} for row in rows)
    save_results(records, args)
    if set(args.bits) == {8, 10, 12} and set(args.entries) == {8, 10, 12, 16}:
        subprocess.run([sys.executable, str(EXPERIMENT / "plot_primitives.py"),
                        "--input", str(args.output / "lut_errors.csv"), "--output", str(args.output)],
                       cwd=ROOT, check=True)
    print(f"Saved {len(records)} metric rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
