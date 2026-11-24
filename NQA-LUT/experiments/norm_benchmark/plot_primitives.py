"""Plot primitive LUT errors from the existing benchmark CSV (no training)."""

import argparse
import csv
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXPERIMENT / "results/lut_errors.csv")
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "results")
    parser.add_argument("--gelu-input", type=Path,
                        default=EXPERIMENT.parent / "table_retrain/results/comparison.csv",
                        help="Use corrected Table 2 GELU results if absent from the primitive CSV")
    args = parser.parse_args()
    with args.input.open(newline="") as source:
        rows = list(csv.DictReader(source))
    values = {}
    for row in rows:
        key = (row["function"], int(row["bits"]), int(row["entries"]))
        if key in values:
            raise ValueError(f"Duplicate result: {key}")
        values[key] = {metric: float(row[metric]) for metric in ("mse", "mae")}

    if not any(name == "gelu" for name, _, _ in values):
        with args.gelu_input.open(newline="") as source:
            for row in csv.DictReader(source):
                if row["function"] == "gelu" and row["group"] in ("table2_e8", "table2_e16"):
                    key = ("gelu", int(row["bits"]), int(row["entries"]))
                    values[key] = {metric: float(row[f"new_export_{metric}"]) for metric in ("mse", "mae")}

    bits = (8, 10, 12)
    entries = (8, 10, 12, 16)
    functions = (
        ("gelu", "GELU", "[-4, 4]"),
        ("exp", "EXP: exp(x)", "[-8, 0]"),
        ("div", "DIV: 1/x", "[0.5, 4]"),
        ("rsqrt", "RSQRT: 1/sqrt(x)", "[0.25, 4]"),
    )
    expected = {(name, bit, entry) for name, _, _ in functions if name != "gelu"
                for bit in bits for entry in entries}
    actual = {key for key in values if key[0] != "gelu"}
    if actual != expected:
        raise ValueError(f"Unexpected result grid; missing={expected - actual}, extra={actual - expected}")
    gelu_keys = {key for key in values if key[0] == "gelu"}
    if not gelu_keys or any(bit not in bits or entry not in entries for _, bit, entry in gelu_keys):
        raise ValueError("GELU results must use bits 8/10/12 and entries 8/10/12/16")
    if any(not 0 < value < float("inf") for result in values.values() for value in result.values()):
        raise ValueError("Log-scale plots require finite, positive errors")

    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        for metric in ("mse", "mae"):
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            for ax, (name, title, input_range) in zip(axes.flat, functions):
                for bit, marker in zip(bits, ("o", "s", "^")):
                    available = [entry for entry in entries if (name, bit, entry) in values]
                    if not available:
                        continue
                    errors = [values[name, bit, entry][metric] for entry in available]
                    ax.plot(available, errors, marker=marker, linewidth=1.8,
                            markersize=5, label=f"{bit}-bit")
                ax.set_title(f"{title}\nInput range: {input_range}", fontsize=11)
                ax.set_xlabel("Number of entries")
                ax.set_ylabel(f"{metric.upper()} (log scale)")
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5, 7), numticks=14))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1e}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.tick_params(axis="both", labelsize=9)
                ax.set_xticks(entries)
                ax.grid(True, which="both", alpha=0.16)
                ax.legend(frameon=False, fontsize=9)
                if name == "gelu" and len(gelu_keys) < len(bits) * len(entries):
                    coverage = "; ".join(f"{bit}-bit: entries " + ", ".join(
                        str(entry) for entry in entries if (name, bit, entry) in values)
                        for bit in bits if any((name, bit, entry) in values for entry in entries))
                    ax.text(0.02, 0.03, "Available GELU data: " + coverage,
                            transform=ax.transAxes, fontsize=9,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
            fig.tight_layout()
            path = args.output / f"primitive_{metric}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(path)
            plt.close(fig)


if __name__ == "__main__":
    main()
