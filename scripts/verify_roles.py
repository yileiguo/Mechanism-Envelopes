"""Check all archived image-task role and sampling IDs without loading image features."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/formal"))
from mdlab import io, sampling


def mpi_data():
    plan = ROOT / "data/mpi3d/outputs/mpi3d_plan"
    metadata = io.read(plan / "plan.json")
    outputs = [[], [], []]
    for role in ("train", "calibration", "validation", "test"):
        path = plan / f"{role}_meta.npz"
        assert io.digest(path) == metadata["metadata_sha256"][role], path.name
        with np.load(path, allow_pickle=False) as arrays:
            for output, values in zip(outputs, (arrays["rows"][:, 0], arrays["objects"], arrays["y"])):
                output.append(values)
    assert io.digest(ROOT / "data/mpi3d/outputs/mpi3d_vit_b16/projection.npz") == (
        "35368b0abc73723e7f65c51a18dee1d414d26cd1aaf86b717dc1ace81504ff14")
    return tuple(np.concatenate(parts) for parts in outputs)


def norb_data():
    # np.unique orders (category, instance, elevation, azimuth) lexicographically.
    keys = np.array(list(itertools.product(range(5), range(10), range(9), range(0, 36, 2))))
    return np.arange(len(keys)), keys[:, 0] * 10 + keys[:, 1], (30 + 5 * keys[:, 2] - 50) / 20


def verify():
    data = {"mpi3d": mpi_data(), "smallnorb": norb_data()}
    locked = io.read(ROOT / "configs/role_objects.json")
    cases = io.read(ROOT / "configs/sampled_block_ids.json")
    assert len(locked) == 6 and len(cases) == 480
    checked = 0
    for record in locked:
        dataset, fold, roles = record["dataset"], record["fold"], record["roles"]
        mpi = dataset == "mpi3d"
        reconstructed = (sampling.mpi_roles if mpi else sampling.norb_roles)(fold)
        assert io.clean(reconstructed) == roles
        sampling.assert_roles(roles)
        ids, objects, targets = data[dataset]
        memberships = np.stack([np.isin(objects, values) for values in roles.values()])
        assert np.all(memberships.sum(0) == 1)
        assert memberships.sum(1).tolist() == ([10800, 1800, 1800, 1800, 5400] if mpi else
                                                  [1620, 810, 810, 810, 4050])
        site_cases = [r for r in cases if r["case"].startswith(f"stage-{dataset}_fold-{fold}_")]
        assert {(r["seed"], r["n_C"], r["n_D"]) for r in site_cases} == set(
            itertools.product(range(92000, 92010), (4, 8), (16, 32, 64, 128)))
        for case in site_cases:
            assert case["role_objects"] == roles
            for role, count, code in (("C", case["n_C"], 101), ("D", case["n_D"], 102), ("V", 128, 103)):
                selection = np.flatnonzero(np.isin(objects, roles[role]))
                seed = [1 if mpi else 2, fold, case["seed"], code]
                if role == "C":
                    order = io.rng(*seed).permutation(len(selection))
                else:
                    order = sampling.balanced_order(objects[selection], targets[selection], seed, mpi)
                positions = selection[order[:count]]
                expected = {"ids": ids[positions], "objects": objects[positions], "targets": targets[positions]}
                assert io.clean(expected) == case[role], (case["case"], role)
            checked += 1
    assert checked == len(cases)
    print(json.dumps({"object_splits": len(locked), "sampling_cases": checked, "status": "PASS"}))


if __name__ == "__main__":
    verify()
