"""Small CPU diagnostics for the G02 proofs. No training, fixtures, or GPU."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

ROOT = Path(__file__).resolve().parents[1]
START = time.perf_counter()
RNG = np.random.default_rng(56121)


def roots(matrix):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(values)) @ vectors.T, (vectors / np.sqrt(values)) @ vectors.T


def shape(K, b, M, scale):
    _, inverse_root = roots(K)
    v = inverse_root @ b
    T = inverse_root @ M @ inverse_root
    D = np.eye(len(v)) - np.linalg.inv(np.eye(len(v)) + scale * T)
    return v - D @ v / 2, (v @ D @ v / 4) * D, D


def smooth_checks():
    identity = np.eye(2)
    true_penalty = np.diag([1, 100])
    output = []
    for i, b in enumerate(identity):
        u = np.linalg.solve(identity + true_penalty, b)
        threshold = np.linalg.norm(true_penalty @ u)**2 / (u @ true_penalty @ u)
        n = -2 * (b - u) / threshold + (2 * u - b)
        kappa = np.linalg.norm(b - u)**2 / threshold**2
        limiting_coefficient = kappa**2 / (n @ np.linalg.solve(identity + true_penalty, n))
        np.testing.assert_allclose(threshold, [1, 100][i])
        for fraction in (0.01, 0.002, 0.0004):
            step = fraction * threshold
            scale = threshold - step
            center, S, _ = shape(identity, b, identity, scale)
            attained_coordinate = center[i] - np.sqrt(S[i, i])
            exact_gap = (1 + threshold) * (attained_coordinate - u[i])**2
            formula = step**2 / ((1 + threshold) * (1 + scale)**2)
            np.testing.assert_allclose(exact_gap, formula, rtol=1e-9)
            output.append({"task_coordinate": i + 1, "threshold": threshold, "step": step,
                           "gap_over_step_squared": exact_gap / step**2,
                           "limit": limiting_coefficient})
    return output


def finite_maximum_checks():
    u = np.ones(2)
    b = np.array([1.75, 1.25])
    a = b - u
    curvatures = np.array([np.diag([2., 1.]), np.diag([1., 2.])])
    gradients = 2 * (curvatures @ u - b)
    scales = np.geomspace(0.03, 0.0003, 9)
    output = {}
    for name, inverse_cap, expected in [
        ("linear", np.array([[4., -5.], [-5., 10.]]), 2 / 13),
        ("quadratic", np.eye(2) * 1.6, 0.),
    ]:
        np.testing.assert_allclose(a @ inverse_cap @ a, u @ a)
        n = -2 * inverse_cap @ a + (2 * u - b)
        p = linprog([0., 0., 1.],
                    A_ub=np.vstack((np.c_[gradients, -np.ones(2)], np.r_[n, 0.])),
                    b_ub=[0., 0., -1.], bounds=[(None, None)] * 3, method="highs")
        assert p.success, p.message
        np.testing.assert_allclose(p.fun, expected, atol=1e-10)
        results = []
        for step in scales:
            t = 1 - step
            H = inverse_cap / t + np.eye(2)
            normal = -2 * inverse_cap @ a / t + (2 * u - b)
            bias = (a @ inverse_cap @ a / t - u @ a) / step
            # Optimize in the rescaled displacement v=h/step, and return gap/step.
            constraints = [
                {"type": "ineq",
                 "fun": lambda z: z[2] - gradients @ z[:2] - step *
                 np.einsum("i,eij,j->e", z[:2], curvatures, z[:2])},
                {"type": "ineq",
                 "fun": lambda z: -bias - normal @ z[:2] - step * z[:2] @ H @ z[:2]},
            ]
            sol = minimize(lambda z: z[2], p.x, method="SLSQP", constraints=constraints,
                           options={"ftol": 1e-13, "maxiter": 200})
            assert sol.success and min(np.min(c["fun"](sol.x)) for c in constraints) > -1e-8, sol.message
            results.append({"s": step, "gap_over_s": sol.fun, "gap_over_s_squared": sol.fun / step})
        exponent = np.polyfit(np.log(scales[-4:]), np.log(scales[-4:] *
                                                  [row["gap_over_s"] for row in results[-4:]]), 1)[0]
        assert abs(exponent - (1 if expected else 2)) < 0.04, exponent
        if expected:
            assert abs(results[-1]["gap_over_s"] - expected) < .002
        output[name] = {"analytic_linear_coefficient": expected, "lp_coefficient": p.fun,
                        "empirical_loglog_slope": exponent, "grid": results}
    return output


def randomized_geometry_checks():
    residuals = {"action": 0., "scale": 0., "shape_trace": 0., "signed_constraint": 0.}
    for case in range(60):
        d = 6
        X, Y, Z = RNG.normal(size=(3, d, d))
        K, M = X @ X.T + np.eye(d), Y @ Y.T + np.eye(d)
        # Alternate rank deficiency and full rank.
        G = Z[:, :3] @ Z[:, :3].T if case % 2 else Z @ Z.T
        U, _ = np.linalg.qr(RNG.normal(size=(d, 2)))
        vals, vecs = np.linalg.eigh(G)
        root = (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.T
        basis, _ = np.linalg.qr(root @ U, mode="reduced")
        realizer = root @ basis @ basis.T @ root
        L = root @ np.linalg.solve(M, root)
        scale = np.linalg.eigvalsh(basis.T @ L @ basis)[-1]
        _, Minvroot = roots(M)
        realized_scale = np.linalg.eigvalsh(Minvroot @ realizer @ Minvroot)[-1]
        residuals["action"] = max(residuals["action"], np.linalg.norm((realizer - G) @ U))
        residuals["scale"] = max(residuals["scale"], abs(realized_scale - scale))
        b = RNG.normal(size=d)
        C = Z.T @ Z
        _, Kinvroot = roots(K)
        v = Kinvroot @ b
        Cw = Kinvroot @ C @ Kinvroot
        center, S, D = shape(K, b, M, scale)
        width_ratio = (v @ D @ v) / (v @ v) * np.trace(D @ Cw) / np.trace(Cw)
        residuals["shape_trace"] = max(residuals["shape_trace"],
                                      abs(width_ratio - np.trace(S @ Cw) / ((v @ v) * np.trace(Cw) / 4)))
        assert 0 < width_ratio < 1
        boundary = center + S @ v / np.sqrt(v @ S @ v)
        w = Kinvroot @ boundary
        a = b - K @ w
        residuals["signed_constraint"] = max(residuals["signed_constraint"],
                                            abs(a @ np.linalg.solve(M, a) / scale - w @ a))
    assert max(residuals.values()) < 1e-9, residuals
    return residuals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "generated/theory.json")
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    evidence = {"seed": 56121, "random_cases": 60, "smooth": smooth_checks(),
                "finite_maximum": finite_maximum_checks(),
                "random_geometry_max_residual": randomized_geometry_checks()}
    evidence["elapsed_seconds"] = time.perf_counter() - START
    output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "PASS", "seconds": evidence["elapsed_seconds"],
                      "finite_maximum": {k: x["empirical_loglog_slope"]
                                         for k, x in evidence["finite_maximum"].items()}}))
