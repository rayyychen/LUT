"""Retrain the repo's original Table 1 / Table 2 settings and compare with the original exports.

Run from anywhere inside the existing Conda environment:

    python experiments/table_retrain/run.py                  # prepare, train missing, evaluate
    python experiments/table_retrain/run.py --table table2   # one table only
    python experiments/table_retrain/run.py --prepare-only   # write configs only
    python experiments/table_retrain/run.py --eval-only      # rebuild results from existing outputs

Original configs and exports (table1/, table2/) are read only and never overwritten.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from experiments.norm_benchmark.benchmark import ExportedPWL
from utils import get_target_function

GROUPS = {
    "table1": (ROOT / "table1/config", ROOT / "table1/log"),
    "table2_e8": (ROOT / "table2/config_e8", ROOT / "table2/log_e8"),
    "table2_e16": (ROOT / "table2/config_e16", ROOT / "table2/log_e16"),
}
TABLES = {"table1": ("table1",), "table2": ("table2_e8", "table2_e16"), "all": tuple(GROUPS)}
# Values reported in the repo README (paper Table 1 MAE, Table 2 INT8 MSE).
PAPER = {
    ("table1", "sigmoid"): 1.63e-3, ("table1", "gelu"): 2.71e-3, ("table1", "elu"): 1.59e-3,
    ("table1", "silu"): 3.41e-3, ("table1", "tanh"): 3.23e-3,
    ("table2_e8", "gelu"): 7.0e-5, ("table2_e8", "hswish"): 1.2e-4, ("table2_e8", "exp"): 6.5e-6,
    ("table2_e8", "div"): 2.5e-5, ("table2_e8", "rsqrt"): 2.8e-5,
    ("table2_e16", "gelu"): 7.7e-6, ("table2_e16", "hswish"): 1.4e-5, ("table2_e16", "exp"): 3.1e-6,
    ("table2_e16", "div"): 1.2e-5, ("table2_e16", "rsqrt"): 6.3e-6,
}
NUM_POINTS = 1000


def qat_name(config):
    return f"qpwl_e{config['num_entries']}b{config['bits']}"


def prepare(groups, experiment=EXPERIMENT, root=ROOT, sources=None):
    """Write each original YAML with only output_dir added; refuse silent setting changes."""
    sources = sources or {group: GROUPS[group][0] for group in groups}
    jobs = []
    for group in groups:
        for source in sorted(Path(sources[group]).glob("*.yaml")):
            config = yaml.safe_load(source.read_text())
            config["output_dir"] = str((experiment / "training" / group / source.stem).relative_to(root))
            path = experiment / "configs" / group / source.name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if yaml.safe_load(path.read_text()) != config:
                    raise ValueError(f"Config differs from original settings: {path}")
            else:
                path.write_text(yaml.safe_dump(config, sort_keys=False))
            jobs.append((group, source.stem, path, config))
    return jobs


def completed(config, root=ROOT):
    """True only for a finished run from the current train.py (integer export + best-epoch pretrain)."""
    output = root / config["output_dir"]
    qat_json = output / f"{qat_name(config)}.json"
    pretrain_json = output / f"{config['num_entries']}entry.json"
    required = [qat_json, qat_json.with_suffix(".pt"), pretrain_json, pretrain_json.with_suffix(".pt")]
    if not all(path.exists() for path in required):
        return False
    saved = json.loads(qat_json.read_text())
    pretrain = json.loads(pretrain_json.read_text())
    if (saved.get("quantization_version") != 2 or not {"best_epoch", "best_total_loss"} <= pretrain.keys()
            or (saved["func_name"], saved["num_entries"], saved["bits"], list(saved["x_range"]))
            != (config["func_name"], config["num_entries"], config["bits"], list(config["x_range"]))):
        raise ValueError(f"Existing output does not match its config or the current exporter: {output}")
    return True


def train(jobs):
    for group, name, path, config in jobs:
        if completed(config):
            print(f"Reusing {group}/{name}", flush=True)
            continue
        print(f"Training {group}/{name}", flush=True)
        subprocess.run([sys.executable, "train.py", "--config", str(path)], cwd=ROOT, check=True)
        if not completed(config):
            raise RuntimeError(f"Training did not produce a complete export: {group}/{name}")


def export_errors(path, func_name, x_range):
    x = torch.linspace(*x_range, NUM_POINTS)
    delta = ExportedPWL(path).pwl_forward(x) - get_target_function(func_name)(x)
    return {"mae": delta.abs().mean().item(), "mse": delta.square().mean().item()}


def quantize(values, bits):
    """Same shift scaling as QPWL.shift_scaling_quantize: returns integers and right shift."""
    bit_max = 2.0 ** (bits - 1)
    shift = torch.ceil(torch.log2(values.abs().max().clamp(min=0.0625) / bit_max))
    ints = torch.clamp(torch.round(values / 2.0 ** shift), -bit_max, bit_max - 1)
    return ints.to(torch.int64).tolist(), int(-shift)


def audit_original(group, name, config, log_dir):
    """Check whether an original export reproduces the QAT model saved beside it."""
    qat_json = log_dir / name / f"{qat_name(config)}.json"
    saved = json.loads(qat_json.read_text())
    state = torch.load(qat_json.with_suffix(".pt"), map_location="cpu")
    weights, biases = state["layer.0.weight"].squeeze(1), state["layer.0.bias"]
    point_ints, point_shift = quantize(torch.sort(-biases / weights).values, config["bits"])
    entries = config["num_entries"]
    qat_k = torch.stack([state[f"parm_k.{i}"] for i in range(entries)]).float()
    qat_b = torch.stack([state[f"parm_b.{i}"] for i in range(entries)]).float()
    export_k = torch.tensor([p["k"] * 2.0 ** -p["shift"] for p in saved["piece"]])
    export_b = torch.tensor([p["b"] * 2.0 ** -p["shift"] for p in saved["piece"]])
    changed = (export_k != qat_k) | (export_b != qat_b)
    return {"group": group, "function": name, "entries": entries, "bits": config["bits"],
            "points_match": point_ints == saved["point"]["int_vals"] and point_shift == saved["point"]["shift"],
            "changed_pieces": int(changed.sum()),
            "coefficients_changed": bool(changed.any()),
            "max_abs_slope_change": (export_k - qat_k).abs().max().item(),
            "max_abs_intercept_change": (export_b - qat_b).abs().max().item(),
            "original_export": str(qat_json.relative_to(ROOT))}


def evaluate(groups, experiment=EXPERIMENT):
    rows, audit = [], []
    for group in groups:
        source_dir, log_dir = GROUPS[group]
        for source in sorted(source_dir.glob("*.yaml")):
            config = yaml.safe_load(source.read_text())
            name = source.stem
            new_config = yaml.safe_load((experiment / "configs" / group / source.name).read_text())
            if not completed(new_config):
                raise FileNotFoundError(f"Missing retrained output for {group}/{name}; run without --eval-only")
            old_json = log_dir / name / f"{qat_name(config)}.json"
            new_json = ROOT / new_config["output_dir"] / f"{qat_name(config)}.json"
            old_saved = json.loads(old_json.read_text())
            new_saved = json.loads(new_json.read_text())
            pretrain = json.loads((new_json.parent / f"{config['num_entries']}entry.json").read_text())
            old = export_errors(old_json, config["func_name"], config["x_range"])
            new = export_errors(new_json, config["func_name"], config["x_range"])
            metric = config["criterion_name"]
            rows.append({"group": group, "function": name, "entries": config["num_entries"],
                         "bits": config["bits"], "x_range": config["x_range"], "metric": metric,
                         "paper": PAPER.get((group, name)),
                         "old_recorded_mae": old_saved["mae"], "old_recorded_mse": old_saved["mse"],
                         "old_export_mae": old["mae"], "old_export_mse": old["mse"],
                         "new_recorded_mae": new_saved["mae"], "new_recorded_mse": new_saved["mse"],
                         "new_export_mae": new["mae"], "new_export_mse": new["mse"],
                         "new_pretrain_mae": pretrain["mae"], "new_pretrain_mse": pretrain["mse"],
                         "change_vs_old_export_pct": 100 * (new[metric] / old[metric] - 1),
                         "old_export": str(old_json.relative_to(ROOT)),
                         "new_export": str(new_json.relative_to(ROOT))})
            audit.append(audit_original(group, name, config, log_dir))
    write_results(rows, audit, experiment / "results")
    return rows, audit


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows, audit, output):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "comparison.csv", rows)
    write_csv(output / "original_export_audit.csv", audit)
    changed = [a for a in audit if a["coefficients_changed"]]
    lines = ["# Original tables rerun with training/export fixes", "",
             "Original YAML settings and seed 42; only output directories differ.",
             f"FP32 inputs, target functions and PWL arithmetic; {NUM_POINTS:,} uniform evaluation points.",
             "Table 1 reports MAE; Table 2 reports MSE. Lower is better.",
             "Old recorded metrics may precede export; exported metrics are recomputed from actual JSON parameters.",
             "New exported LUTs retain the integer values and shifts selected during QAT.", "",
             "| Group | Function | Entries | Bits | Metric | Old recorded | Old export | New export | Change vs old export |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in rows:
        m = r["metric"]
        lines.append(f"| {r['group']} | {r['function']} | {r['entries']} | {r['bits']} | {m.upper()} | "
                     f"{r[f'old_recorded_{m}']:.6e} | {r[f'old_export_{m}']:.6e} | {r[f'new_export_{m}']:.6e} | "
                     f"{r['change_vs_old_export_pct']:+.1f}% |")
    changed_names = ", ".join("{}/{}".format(a["group"], a["function"]) for a in changed) or "none"
    lines += ["", "## Original export audit", "",
              f"Original exports whose coefficients differ from the QAT model saved beside them: "
              f"{len(changed)} of {len(audit)} ({changed_names}).",
              "Breakpoints reproduce the saved model in every original export: "
              + ("yes." if all(a["points_match"] for a in audit) else "no; see original_export_audit.csv."), ""]
    (output / "report.md").write_text("\n".join(lines))

    paper_lines = ["# NQA-LUT paper values vs exported LUTs", "",
                   "Paper values are the repo README tables (Table 1 MAE, Table 2 INT8 MSE).", "",
                   "| Group | Function | Metric | Paper | Original export | Retrained export | Retrained / paper |",
                   "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        m = r["metric"]
        paper_lines.append(f"| {r['group']} | {r['function']} | {m.upper()} | {r['paper']:.2e} | "
                           f"{r[f'old_export_{m}']:.3e} | {r[f'new_export_{m}']:.3e} | "
                           f"{r[f'new_export_{m}'] / r['paper']:.2f}x |")
    (output / "nqa_lut_paper_comparison.md").write_text("\n".join(paper_lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", choices=tuple(TABLES), default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Write configs only")
    mode.add_argument("--eval-only", action="store_true", help="Require existing outputs; rebuild results")
    args = parser.parse_args()
    groups = TABLES[args.table]
    jobs = prepare(groups)
    print(f"Prepared {len(jobs)} original-table configs in {EXPERIMENT / 'configs'}", flush=True)
    if args.prepare_only:
        return
    if not args.eval_only:
        train(jobs)
    # Results always cover every group that has finished outputs, so the report stays complete.
    evaluate(tuple(g for g in GROUPS if all(completed(j[3]) for j in prepare((g,)))))
    print(f"Saved results to {EXPERIMENT / 'results'}", flush=True)


if __name__ == "__main__":
    main()
