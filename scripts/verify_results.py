"""Validate frozen results, regenerate table data, and export the paper's table fragments."""
import argparse
import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t
from rebuild_figures import ROOT, ARCHIVE, index, rows

RESULTS = ROOT / "results"


def cells(table):
    for line in (RESULTS / "tables" / f"{table}.tex").read_text(encoding="utf-8").splitlines():
        if re.search(r"(?<![\w.])-?\d+\.\d+", line) and "&" in line:
            yield [s.strip() for s in line.split(r"\\", 1)[0].split("&")]


def numeric_cells(items):
    return [float(x) for cell in items for x in re.findall(r"-?\d+\.\d+", cell)]


def compare(table, expected, atol):
    rendered = list(cells(table))
    assert len(rendered) == len(expected), table
    for printed, values in zip(rendered, expected):
        np.testing.assert_allclose(numeric_cells(printed), values, rtol=0, atol=atol, err_msg=table)


def real_tables():
    data = index("paper_real_statistics.csv", "dataset", "fold", "nd", "method")
    assert len(data) == 200
    methods = ("REF_ERM", "TASK_ERM_FIXED", "TASK_GROUP_FIXED", "TASK_GROUP_L2_FIXED",
               "TASK_GROUP_L2_FREE", "TASK_W2_FREE", "TASK_ANCHOR_FREE",
               "PAIRED_AUGMENT_FREE", "MECH_ENV")
    primary = [[float(data[dataset, "0", "64", method]["risk"])
                for dataset in ("mpi3d", "smallnorb")] for method in methods]
    for printed, exact in zip(cells("primary"), primary, strict=True):
        assert np.all(np.abs(np.asarray(numeric_cells(printed)) - exact) <= [5.1e-5, .0051])
    attribution = ("risk", "difference_vs_limit", "difference_ci_low", "difference_ci_high")
    order = ("REFERENCE_LIMIT", "MECH_ENV", "ISO_KTRACE_ENV", "ROT_ENV_MEAN", "TASK_GROUP_L2_FIXED")
    primary_attribution = [[float(data[ds, "0", "64", method][field]) for field in attribution]
                           for ds in ("mpi3d", "smallnorb") for method in order]
    all_attribution = []
    for ds in ("mpi3d", "smallnorb"):
        for fold in ("0", "1", "2"):
            for nd in ("16", "32", "64", "128"):
                limit = data[ds, fold, nd, "REFERENCE_LIMIT"]
                finite = data[ds, fold, nd, "MECH_ENV"]
                all_attribution.append([float(limit["risk"]), *(float(finite[f]) for f in attribution)])
    for table, values, mpi_count, mpi_atol in (
            ("primary_attribution", primary_attribution, 5, 5.1e-7),
            ("all_attribution", all_attribution, 12, 5.1e-6)):
        for i, (printed, exact) in enumerate(zip(cells(table), values, strict=True)):
            np.testing.assert_allclose(numeric_cells(printed), exact, rtol=0,
                                       atol=mpi_atol if i < mpi_count else 5.1e-4)


def gaussian_tables():
    raw = rows("all_metrics.csv")
    assert len(raw) == 8840
    gaussian = [r for r in raw if r["stage"] == "gaussian"]
    cases = {(r["seed"], r["spectrum"], r["m"], r["nd"]) for r in gaussian}
    assert len(cases) == 640 and len(gaussian) == 3200
    groups = defaultdict(list)
    modern = defaultdict(list)
    for r in gaussian:
        groups[r["spectrum"], r["nd"], r["method"]].append(float(r["test_worst_mse"]))
        assert r["envelope_covers_A"] == "True"
    for r in raw:
        if r["stage"] == "modern":
            modern[r["method"]].append(float(r["test_worst_mse"]))
    assert len(groups) == 40 and all(len(group) == 80 for group in groups.values())
    assert len(modern) == 5 and all(len(group) == 40 for group in modern.values())
    summary = index("gaussian_summary_40seeds.csv", "spectrum", "nd", "method")
    modern_summary = index("modern_summary_40seeds.csv", "method", "metric")
    for key, group in groups.items():
        np.testing.assert_allclose(np.mean(group), float(summary[key]["mean"]), rtol=1e-13)
    for key, group in modern.items():
        np.testing.assert_allclose(np.mean(group), float(modern_summary[key, "test_worst_mse"]["mean"]), rtol=1e-13)
    methods = ("REF_ERM", "TASK_GROUP_FIXED", "TASK_GROUP_L2_FIXED", "MECH_ENV", "ISO_KTRACE_ENV")
    compare("gaussian", [[np.mean(groups[s, n, m]) for m in methods]
                         for s in ("rank2", "fast") for n in ("16", "32", "64", "128")], 5.1e-7)
    compare("modern_main", [[np.mean(modern[m])] for m in (
        "TASK_GROUP_FIXED", "TASK_GROUP_L2_FIXED", "ISO_KTRACE_ENV",
        "LOSS_AWARE_DRO_OFFICIAL_ADAPTED", "MECH_ENV")], 5.1e-7)


def moments_and_certificates():
    samples = rows("gaussian_moment_rate_raw.csv")
    assert len(samples) == 640
    for r in rows("gaussian_moment_rate_summary.csv"):
        group = np.array([float(x[r["metric"]]) for x in samples
                          if x["axis"] == r["axis"] and x["budget"] == r["budget"]])
        assert len(group) == 80
        mean = group.mean()
        half = t.ppf(.975, 79) * group.std(ddof=1) / np.sqrt(80)
        np.testing.assert_allclose([mean, max(1e-12, mean - half), mean + half],
                                   [float(r[k]) for k in ("mean", "ci_low", "ci_high")],
                                   rtol=1e-10, atol=1e-12)
    checks = rows("solver_checks.csv")
    gaps = [abs(float(r["gap_relative"])) for r in checks if r["gap_relative"]]
    stationary = [float(r["stationarity"]) for r in checks if r["stationarity"]]
    feasible = [float(r["feasibility"]) for r in checks if r["feasibility"]]
    assert len(gaps) == len(feasible) == 7680
    assert len(stationary) == 7640
    assert max(gaps) <= 1e-6 and max(stationary) <= 1e-5 and max(feasible) <= 1e-6
    sensitivity = rows("sensitivity/report/head_metrics.csv")
    assert len(sensitivity) == 200


def main(output):
    manifest = json.loads((RESULTS / "SHA256.json").read_text())
    for relative, digest in manifest.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest, relative
    real_tables()
    gaussian_tables()
    moments_and_certificates()
    output.mkdir(parents=True, exist_ok=True)
    for table in (RESULTS / "tables").glob("*.tex"):
        shutil.copyfile(table, output / table.name)
    print(json.dumps({"verified_files": len(manifest), "metrics_rows": 8840, "controlled_cases": 640,
                      "moment_rows": 640, "sensitivity_heads": 200, "status": "PASS"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "generated/paper_tables")
    main(parser.parse_args().output)
