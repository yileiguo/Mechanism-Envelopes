"""Re-aggregate frozen object losses and rerun paired bootstrap without fitting."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/archive"
with (EVIDENCE / "paper_real_statistics.csv").open(newline="", encoding="utf-8") as file:
    archived = list(csv.DictReader(file))


def summarize(loss, unique_limit, names, seed_indices=None, object_indices=None):
    if seed_indices is not None:
        loss = loss[seed_indices][..., object_indices, :]
        unique_limit = unique_limit[seed_indices][..., object_indices, :]
    risks = loss.mean(axis=-2).max(axis=-1).mean(axis=(0, 1))
    out = dict(zip(names, risks))
    out["ROT_ENV_MEAN"] = np.mean([out[f"ROT_ENV_{i}"] for i in range(5)])
    out["REFERENCE_LIMIT"] = unique_limit.mean(axis=-2).max(axis=-1).mean()
    return out


def resample(loss, limit, names, mode):
    rng = np.random.default_rng(337119)
    seeds, objects = loss.shape[0], loss.shape[-2]
    if mode == "interleaved":
        indices = ((rng.integers(seeds, size=seeds), rng.integers(objects, size=objects)) for _ in range(2000))
    else:
        indices = zip(rng.integers(seeds, size=(2000, seeds)), rng.integers(objects, size=(2000, objects)))
    return [summarize(loss, limit, names, s, o) for s, o in indices]


def main(output):
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in ("mpi3d", "smallnorb"):
        # Protocol Appendix (SmallNORB): y was standardized by 20 degrees.
        scale = 20**2 if ds == "smallnorb" else 1
        expanded = np.load(EVIDENCE / f"{ds}_primary_all_methods.npz")
        for fold in range(3):
            with np.load(EVIDENCE / f"{ds}_fold{fold}.npz") as saved:
                for j, nd in enumerate(saved["nd"]):
                    if fold == 0 and nd == 64:
                        loss, names = expanded["loss"], list(expanded["methods"])
                        np.testing.assert_array_equal(loss[:, :, :11], saved["old_loss"][:, j])
                        np.testing.assert_array_equal(expanded["objects"], saved["objects"])
                    else:
                        loss, names = saved["old_loss"][:, j], list(saved["methods"])
                    loss = loss * scale
                    limit = saved["limit_loss"][:, j] * scale
                    result = summarize(loss, limit, names)
                    conditions = [r for r in archived if (r["dataset"], int(r["fold"]), int(r["nd"])) ==
                                  (ds, fold, nd)]
                    for mode in ("interleaved", "batched"):
                        samples = resample(loss, limit, names, mode)
                        for r in conditions:
                            method = r["method"]
                            boot_risk = np.array([s[method] for s in samples])
                            limit_risk = np.array([s["REFERENCE_LIMIT"] for s in samples])
                            method_risk = np.array([s["MECH_ENV"] for s in samples])
                            new = {
                                "risk": result[method], "difference_vs_limit": result[method] - result["REFERENCE_LIMIT"],
                                "mech_minus_method": result["MECH_ENV"] - result[method],
                            }
                            for columns, data in [(("ci_low", "ci_high"), boot_risk),
                                                  (("difference_ci_low", "difference_ci_high"), boot_risk - limit_risk),
                                                  (("mech_minus_method_low", "mech_minus_method_high"), method_risk - boot_risk)]:
                                new.update(zip(columns, np.quantile(data, [.025, .975])))
                            rows.append({"dataset": ds, "fold": fold, "nd": int(nd), "method": method, "rng": mode,
                                         "max_point_difference": max(abs(new[k] - float(r[k]))
                                                                     for k in ("risk", "difference_vs_limit", "mech_minus_method")),
                                         "max_interval_difference": max(abs(new[k] - float(r[k])) for k in new if
                                                                        k not in ("risk", "difference_vs_limit", "mech_minus_method"))})
        expanded.close()

    with (output / "ARCHIVED_RISK_REPLAY.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for mode in ("interleaved", "batched"):
        variant = [r for r in rows if r["rng"] == mode]
        summary[mode] = {"rows": len(variant), "max_point_difference": max(r["max_point_difference"] for r in variant),
                         "max_interval_difference": max(r["max_interval_difference"] for r in variant)}
    print(json.dumps(summary, indent=2))
    (output / "ARCHIVED_RISK_REPLAY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    assert summary["interleaved"]["rows"] == len(archived)
    assert summary["interleaved"]["max_point_difference"] < 1e-10
    assert summary["interleaved"]["max_interval_difference"] < 1e-10


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "generated/replay")
    main(parser.parse_args().output)
