"""Frozen Monte Carlo behind ``test_dec20b_proximal_bridges_parity.py``.

Every design has an unmeasured confounder that moves treatment and outcome, so
regression or weighting on the observed columns is biased. Each scenario is
run through the public function and compared with the planted effect. Writes
``dec20b_proximal_mc.json`` (bias, standard deviation, mean standard error and
coverage of the 95 percent interval, plus the estimates of the first draws,
which the test recomputes).

Run this file with ``PYTHONPATH=src`` from the repository root (about five
minutes on one core).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

import statspai as sp

REPS = 1000
FROZEN = 2  # draws whose estimates are stored one by one
SEED = 20261220

Estimates = Dict[str, Tuple[float, float]]


def _expit(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-v))


def _naive(df: pd.DataFrame, controls: list) -> Estimates:
    """OLS and logit IPW that take the proxies as ordinary controls."""
    n = len(df)
    d = df["d"].to_numpy(float)
    y = df["y"].to_numpy(float)
    C = np.column_stack([np.ones(n), df[controls]])
    ols = np.linalg.lstsq(np.column_stack([d, C]), y, rcond=None)[0][0]
    t = np.zeros(C.shape[1])
    for _ in range(30):
        p = _expit(C @ t)
        t = t + np.linalg.solve((C * (p * (1 - p))[:, None]).T @ C, C.T @ (d - p))
    p = _expit(C @ t)
    ipw = np.average(y, weights=d / p) - np.average(y, weights=(1 - d) / (1 - p))
    return {"ols": (float(ols), np.nan), "ipw": (float(ipw), np.nan)}


# ---- sp.proximal_regression ------------------------------------------------


def _confounded(rng: np.random.Generator, case: str) -> pd.DataFrame:
    """Effect 2. ``case`` says which parametric bridge the design breaks."""
    n = 2000
    u, x = rng.normal(size=(2, n))
    if case == "q_wrong":
        # Not a logit: the treatment bridge has another functional form.
        p = np.where((u + 0.5 * x > 0.3) & (np.abs(u) < 1.5), 0.9, 0.1)
    else:
        p = _expit(u + 0.5 * x)
    d = (rng.random(n) < p).astype(float)
    z = u + 0.7 * rng.normal(size=n)
    w = u + 0.7 * rng.normal(size=n)
    y = 2 * d + 2 * u + x + rng.normal(size=n)
    if case == "h_wrong":
        # Quadratic in u: no outcome bridge is linear in w.
        y = y - 1.5 * d * (u**2 - 1)
    if case == "q_wrong":
        # The effect moves with u, so the outcome bridge needs d x w.
        y = y + 2 * d * u
    return pd.DataFrame({"y": y, "d": d, "z": z, "w": w, "x": x})


def _pdr(case: str, by_arm: str) -> Callable[[np.random.Generator], Estimates]:
    def draw(rng: np.random.Generator) -> Estimates:
        df = _confounded(rng, case)
        r = sp.proximal_regression(
            df, y="y", treat="d", z_proxy="z", w_proxy="w", covariates=["x"],
            by_arm=by_arm,
        )  # fmt: skip
        out = {
            "pdr": (r.ate, r.se),
            "por": (r.detail["por"], r.detail["por_se"]),
            "pipw": (r.detail["pipw"], r.detail["pipw_se"]),
        }
        return {**out, **_naive(df, ["z", "w", "x"])}

    return draw


# ---- sp.fortified_pci ------------------------------------------------------


def _one_invalid_proxy(rng: np.random.Generator, case: str) -> pd.DataFrame:
    """Yu, Shi and Tchetgen Tchetgen (2025), section 4. Effect 2.

    ``z2`` enters the outcome and ``w``, so it is not a valid treatment proxy.

    With a wrong outcome bridge the estimate rests on the weights. In the
    design of the paper they are so dispersed (a logit index with standard
    deviation 1.7) that the scaled standard error still grows between 3,000
    and 2,000,000 rows and a normal interval covers 90 percent at any of the
    sizes tried. ``h_wrong`` therefore halves the slope of the index, and
    ``h_wrong_paper`` keeps the slope of the paper to put the shortfall on
    record.
    """
    n = 3000
    chol = np.linalg.cholesky(np.full((3, 3), 0.5) + 0.5 * np.eye(3))
    slope = 1.0 if case == "h_wrong" else 2.0  # 2 in the paper
    x, z2, u = chol @ rng.normal(size=(3, n))
    d = (rng.random(n) < _expit(slope * (u - 0.5 * x))).astype(float)
    z1 = 2 * (2 * d - 1) * (u - 0.5 * x) + 0.5 * rng.normal(size=n)
    w = -1 - x - 0.5 * u + 0.25 * z2 + 0.5 * rng.normal(size=n)
    y = 1 + x + 0.25 * u + 2 * d - 0.25 * z2 + 0.25 * rng.normal(size=n)
    if case.startswith("h_wrong"):
        y = y + 0.25 * d * (u**2 - 1)
    return pd.DataFrame({"y": y, "d": d, "z1": z1, "z2": z2, "w": w, "x": x})


def _pmr(case: str, by_arm: str) -> Callable[[np.random.Generator], Estimates]:
    def draw(rng: np.random.Generator) -> Estimates:
        df = _one_invalid_proxy(rng, case)
        r = sp.fortified_pci(
            df, y="y", treat="d", proxy_z=["z1", "z2"], proxy_w=["w"],
            covariates=["x"], gamma=1, by_arm=by_arm,
        )  # fmt: skip
        rows = r.detail.set_index("estimator")
        out = {
            k.lower(): (float(rows.loc[k, "estimate"]), float(rows.loc[k, "se"]))
            for k in ("fPMR", "fPOR", "fPIPW")
        }
        return {**out, **_naive(df, ["z1", "z2", "w", "x"])}

    return draw


# ---- sp.bidirectional_pci --------------------------------------------------


def _feedback(rng: np.random.Generator) -> Estimates:
    """Min, Zhang and Luo (2025), section 4.1. Effects 0.5 and -0.5."""
    n = 2000
    sign = rng.choice([-1.0, 1.0], size=(3, n))
    v = rng.normal(size=n)
    u = np.exp(v) + sign[0]
    z = 1 + u - 0.5 * v + rng.normal(size=n)
    w = 1 - u + 0.5 * v + rng.normal(size=n)
    a = 1 + v + z + 0.5 * u + sign[1]
    g = -1 - v + 2 * w - 0.5 * u + sign[2]
    df = pd.DataFrame(
        {"d": (a - 0.5 * g) / 1.25, "y": (g + 0.5 * a) / 1.25, "z": z, "w": w, "v": v}
    )
    r = sp.bidirectional_pci(
        df, y="y", treat="d", proxy_z=["z"], proxy_w=["w"], covariates=["v"]
    )
    X = np.column_stack([np.ones(n), df[["d", "z", "w", "v"]]])
    ols = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0][1]
    return {
        "d_to_y": (float(r.estimate), float(r.se)),
        "y_to_d": (r.model_info["reverse_estimate"], r.model_info["reverse_se"]),
        "ols": (float(ols), np.nan),
    }


# ---- sp.bridge(kind="did_sc") ----------------------------------------------


def _one_treated_unit(rng: np.random.Generator) -> Estimates:
    """Two-way panel, 25 units, one treated, effect 2, serially correlated."""
    units, periods = 25, 16
    e = rng.normal(size=(units, periods))
    for t in range(1, periods):
        e[:, t] = 0.5 * e[:, t - 1] + np.sqrt(0.75) * e[:, t]
    y = rng.normal(size=(units, 1)) + rng.normal(size=periods) + e
    y[0, 10:] += 2.0
    i, t = np.indices(y.shape)
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "y": y.ravel()})
    r = sp.bridge(
        kind="did_sc", data=df, y="y", unit="i", time="t", treated_unit=0,
        treatment_time=10,
    )  # fmt: skip
    return {"did": (r.estimate_a, r.se_a), "sc": (r.estimate_b, r.se_b)}


# name -> (one draw, planted effect by estimator)
SCENARIOS: Dict[str, Tuple[Callable[[np.random.Generator], Estimates], Dict]] = {
    "regression_both_right": (_pdr("both_right", "none"), {"": 2.0}),
    "regression_h_wrong": (_pdr("h_wrong", "none"), {"": 2.0}),
    "regression_q_wrong": (_pdr("q_wrong", "outcome"), {"": 2.0}),
    "fortified_both_right": (_pmr("both_right", "treatment"), {"": 2.0}),
    "fortified_h_wrong": (_pmr("h_wrong", "treatment"), {"": 2.0}),
    "fortified_h_wrong_paper": (_pmr("h_wrong_paper", "treatment"), {"": 2.0}),
    "fortified_q_wrong": (_pmr("both_right", "none"), {"": 2.0}),
    "bidirectional": (_feedback, {"": 0.5, "y_to_d": -0.5}),
    "did_sc": (_one_treated_unit, {"": 2.0}),
}


def run(name: str, draw_number: int) -> Estimates:
    """Draw ``draw_number`` of scenario ``name``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SCENARIOS[name][0](np.random.default_rng([SEED, draw_number]))


def main() -> None:
    out: Dict[str, object] = {"seed": SEED, "reps": REPS, "scenarios": {}}
    for name, (_, truths) in SCENARIOS.items():
        draws, failed = [], 0
        for b in range(REPS):
            try:
                draws.append(run(name, b))
            except (
                sp.exceptions.ConvergenceFailure,
                sp.exceptions.IdentificationFailure,
            ):
                failed += 1  # the function refused to report a number
                draws.append(None)
        ok = [d for d in draws if d is not None]
        table = {}
        for k in ok[0]:
            est, se = np.array([d[k] for d in ok]).T
            error = est - truths.get(k, truths[""])
            row = {"bias": error.mean(), "sd": error.std(ddof=1)}
            if np.isfinite(se).all():
                row["mean_se"] = se.mean()
                row["coverage"] = np.mean(np.abs(error) <= 1.959963984540054 * se)
            table[k] = {a: float(v) for a, v in row.items()}
        out["scenarios"][name] = {
            "failed": failed,
            "estimators": table,
            "first_draws": [
                {k: v for k, v in d.items() if np.isfinite(v[1])} if d else None
                for d in draws[:FROZEN]
            ],
        }
        print(name, "failed", failed)
        for k, row in table.items():
            print("  ", k, {a: round(v, 4) for a, v in row.items()}, flush=True)
    path = Path(__file__).with_name("dec20b_proximal_mc.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
