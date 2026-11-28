"""Replot the paper's four figures from frozen summaries and analytic parameters."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/archive"
BUDGETS = (16, 32, 64, 128)
METHODS = {
    "REF_ERM": "Reference ERM", "TASK_GROUP_FIXED": "GroupDRO",
    "TASK_GROUP_L2_FIXED": "GroupDRO + L2", "MECH_ENV": "Mechanism envelope",
    "ISO_KTRACE_ENV": "Isotropic envelope", "REFERENCE_LIMIT": "Reference-only limit",
}


def rows(filename):
    with (ARCHIVE / filename).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def index(filename, *fields):
    return {tuple(row[field] for field in fields): row for row in rows(filename)}


def band(axis, budgets, records, fields, *, label, marker="o"):
    mean, low, high = ([float(record[field]) for record in records] for field in fields)
    line, = axis.plot(budgets, mean, marker=marker, label=label)
    axis.fill_between(budgets, low, high, color=line.get_color(), alpha=.13)


def save(fig, output, stem):
    for extension in ("pdf", "svg"):
        fig.savefig(output / f"{stem}.{extension}", bbox_inches="tight")
    plt.close(fig)


def real(output):
    data = index("paper_real_statistics.csv", "dataset", "fold", "nd", "method")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    for col, (dataset, title, unit) in enumerate(
            (("mpi3d", "MPI3D-real", "MSE"), ("smallnorb", "SmallNORB", "MSE (degrees²)"))):
        upper, lower = axes[:, col]
        for method in ("TASK_GROUP_L2_FIXED", "REFERENCE_LIMIT", "MECH_ENV"):
            records = [data[dataset, "0", str(n), method] for n in BUDGETS]
            upper.plot(BUDGETS, [float(r["risk"]) for r in records], marker="o", label=METHODS[method])
        for fold in range(3):
            records = [data[dataset, str(fold), str(n), "MECH_ENV"] for n in BUDGETS]
            band(lower, BUDGETS, records, ("difference_vs_limit", "difference_ci_low",
                 "difference_ci_high"), label=f"Split {fold}")
        lower.axhline(0, color=".45", linewidth=.8, linestyle="--")
        upper.set(title=title, ylabel=f"Worst-environment {unit}", xticks=BUDGETS)
        lower.set(ylabel=f"Finite minus limit ({unit})", xlabel="Task blocks", xticks=BUDGETS)
        upper.legend(fontsize=8)
        lower.legend(fontsize=8)
    save(fig, output, "real_learning_and_attribution")


def gaussian(output):
    data = index("gaussian_summary_40seeds.csv", "spectrum", "nd", "method")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for axis, (name, title) in zip(axes, (("rank2", "Rank-two"), ("fast", "Fast decay"))):
        for method in ("MECH_ENV", "TASK_GROUP_L2_FIXED", "ISO_KTRACE_ENV", "REF_ERM"):
            records = [data[name, str(n), method] for n in BUDGETS]
            axis.plot(BUDGETS, [float(r["mean"]) for r in records], marker="o", label=METHODS[method])
        axis.set(title=title, xlabel="Task blocks", xticks=BUDGETS, yscale="log")
    axes[0].set_ylabel("Population worst-environment MSE")
    axes[1].legend(fontsize=8)
    save(fig, output, "gaussian_population")


def moments(output):
    data = index("gaussian_moment_rate_summary.csv", "axis", "budget", "metric")
    budgets = (32, 64, 128, 256)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for axis, name in zip(axes, ("prediction", "mechanism")):
        for key, label in (("excess_risk", "Decision excess risk"),
                           ("gradient_norm2", "Empirical gradient second moment"),
                           ("theoretical_second_moment", "Exact gradient second moment")):
            band(axis, budgets, [data[name, str(n), key] for n in budgets],
                 ("mean", "ci_low", "ci_high"), label=label)
        axis.set(xscale="log", yscale="log", xticks=budgets, xticklabels=budgets,
                 xlabel=f"{name.title()} observations")
        axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("Risk or second moment")
    axes[1].legend(fontsize=8)
    save(fig, output, "gaussian_moments")


def geometry(output):
    reference = np.ones(2)
    finite_end = np.linalg.solve(np.eye(2) + np.diag([2., 1.]), reference)
    oracle = np.array([.5, 1.])
    residual = reference - finite_end
    angle = np.linspace(0, 2 * np.pi, 400)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    center = (reference + finite_end) / 2
    contour = center[:, None] + np.sqrt(residual.sum() * residual)[:, None] * circle / 2
    limit = reference[:, None] / 2 + np.linalg.norm(reference) * circle / 2
    fig, axis = plt.subplots(figsize=(5.2, 4.7), layout="constrained")
    grid = np.linspace(-.25, 1.3, 180)
    x, y = np.meshgrid(grid, grid)
    axis.contour(x, y, 2 * (x - oracle[0]) ** 2 + (y - oracle[1]) ** 2,
                 levels=[.02, .08, .2, .45, .9], colors="0.72", linewidths=.8)
    axis.fill(*contour, alpha=.25, color="steelblue", label="Predictor ellipsoid")
    axis.plot(*limit, linestyle="--", color=".35", label="Reference-only limit")
    for point, name, marker in ((oracle, "Population optimum", "*"),
                                (reference, "Reference ERM", "o"), (finite_end, "Endpoint", "s")):
        axis.scatter(*point, marker=marker, label=name, zorder=3)
    axis.set(xlabel="$w_1$", ylabel="$w_2$", aspect="equal")
    axis.legend(fontsize=8, loc="lower right")
    save(fig, output, "decision_geometry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "generated/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for plot in (geometry, real, gaussian, moments):
        plot(args.output)
