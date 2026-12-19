"""Data files of ``test_dec20_design1_parity.py`` (written once, read by all sides).

    python tests/reference_parity/_fixtures/_generate_dec20_design1_data.py

Every file is written with ``%.17g`` so that Python, R and Stata read the
same doubles. The files are committed; rerunning this script must give the
same bytes (fixed seeds, NumPy ``Generator``).

* ``dec20_design1_adaptive.csv``: a three-arm Thompson-sampling experiment of
  300 periods with a probability floor (``sp.bandit_experiment``), with the
  assignment probability of every arm in every period.
* ``dec20_design1_bandit.csv``: small histories (``case``, ``arm``, ``y``)
  for the allocation rule: 0/1 rewards and real-valued rewards.
* ``dec20_design1_cuped.csv``: an A/B test with two pre-experiment
  covariates, an individually randomised treatment ``d`` (unequal arms) and
  a cluster-randomised one ``dc``.
* ``dec20_design1_msprt.csv``: a two-arm stream in pairs (control row, then
  treated row; ``pair`` is the look).
* ``dec20_design1_switchback.csv``: four switchback experiments (``case``),
  three under the optimal design (m = 1, 2, 3) and one that flips a coin
  every four periods.
* ``dec20_design1_postest.csv``: a log outcome and two non-nested sets of
  regressors.
* ``dec20_design1_declare.csv``: one draw of a declared design (potential
  outcomes, assignment, revealed outcome).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
FMT = "%.17g"


def adaptive() -> pd.DataFrame:
    means = [0.0, 0.3, 0.5]
    exp = sp.bandit_experiment(
        lambda k, rng: means[k] + rng.normal(),
        300,
        n_arms=3,
        sigma=1.0,
        prob_floor=0.05,
        seed=7,
    )
    return exp.data


def bandit() -> pd.DataFrame:
    rng = np.random.default_rng(20261220)
    rows = []
    # 0/1 rewards: (case, successes and trials per arm)
    binary = {
        "bern2": [(12, 40), (19, 45)],
        "bern3": [(20, 100), (25, 100), (31, 110)],
        "bern4": [(3, 10), (5, 12), (2, 9), (6, 11)],
        "bern_far": [(5, 60), (30, 60), (33, 61)],
    }
    for case, arms in binary.items():
        for k, (x, n) in enumerate(arms):
            for i in range(n):
                rows.append((case, f"a{k}", 1.0 if i < x else 0.0))
    # real rewards, rounded so that the arm means are short decimals
    real = {
        "gauss2": ([0.0, 0.25], [30, 35]),
        "gauss3": ([0.0, 0.2, 0.35], [25, 40, 33]),
        "gauss5": ([0.0, 0.1, 0.2, 0.15, 0.3], [20, 22, 18, 25, 21]),
    }
    for case, (mu, ns) in real.items():
        for k, (m, n) in enumerate(zip(mu, ns)):
            for v in np.round(m + rng.normal(size=n), 3):
                rows.append((case, f"a{k}", float(v)))
    return pd.DataFrame(rows, columns=["case", "arm", "y"])


def cuped() -> pd.DataFrame:
    rng = np.random.default_rng(20261221)
    n, n_cl = 400, 40
    cl = np.repeat(np.arange(1, n_cl + 1), n // n_cl)
    pre1 = rng.normal(size=n) + 0.5 * rng.normal(size=n_cl)[cl - 1]
    pre2 = rng.gamma(2.0, 1.0, size=n)
    d = rng.permutation(np.repeat([0, 1], [240, 160]))
    dc = rng.permutation(np.repeat([0, 1], [22, 18]))[cl - 1]
    noise = rng.normal(scale=0.6, size=n) + 0.4 * rng.normal(size=n_cl)[cl - 1]
    base = 2.0 + 0.9 * pre1 + 0.3 * pre2 + noise
    return pd.DataFrame(
        {
            "cl": cl,
            "pre1": pre1,
            "pre2": pre2,
            "d": d,
            "dc": dc,
            "y": base + d * (0.25 + 0.2 * pre1),
            "yc": base + 0.25 * dc,
        }
    )


def msprt() -> pd.DataFrame:
    rng = np.random.default_rng(20261222)
    pairs = 250
    y0 = rng.normal(loc=1.0, scale=1.5, size=pairs)
    y1 = rng.normal(loc=1.35, scale=1.5, size=pairs)
    return pd.DataFrame(
        {
            "pair": np.repeat(np.arange(1, pairs + 1), 2),
            "d": np.tile([0, 1], pairs),
            "y": np.column_stack([y0, y1]).ravel(),
        }
    )


def switchback() -> pd.DataFrame:
    frames = []
    cases = {
        "opt_m1": dict(n_periods=120, m=1, design="optimal", seed=11),
        "opt_m2": dict(n_periods=120, m=2, design="optimal", seed=12),
        "opt_m3": dict(n_periods=120, m=3, design="optimal", seed=13),
        "every4_m2": dict(n_periods=120, m=2, design=4, seed=14),
    }
    for i, (case, kw) in enumerate(cases.items()):
        plan = sp.switchback_design(**kw)
        rng = np.random.default_rng(20261223 + i)
        d = plan["treat"].to_numpy(dtype=float)
        carry = d + 0.6 * np.r_[0.0, d[:-1]] + 0.3 * np.r_[0.0, 0.0, d[:-2]]
        t = np.arange(120)
        y = 10 + 0.02 * t + np.sin(t / 7.0) + 1.0 * carry + rng.normal(size=120)
        plan.insert(0, "case", case)
        plan["m"] = kw["m"]
        plan["randomize"] = plan["randomize"].astype(int)
        plan["y"] = y
        frames.append(plan)
    return pd.concat(frames, ignore_index=True)


def postest() -> pd.DataFrame:
    rng = np.random.default_rng(20261224)
    n = 240
    x1 = rng.normal(size=n)
    x2 = rng.uniform(0, 2, size=n)
    z1 = 0.6 * x1 + rng.normal(scale=0.8, size=n)
    z2 = rng.normal(size=n)
    ly = 1.0 + 0.3 * x1 + 0.25 * x2 + 0.15 * z2 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"ly": ly, "x1": x1, "x2": x2, "z1": z1, "z2": z2})


def declare_model(rng, n, tau):
    x, u = rng.normal(size=(2, n))
    base = 0.8 * x + u
    return pd.DataFrame({"X": x, "Y0": base, "Y1": base + tau * (1 + 0.3 * x)})


def declare() -> pd.DataFrame:
    design = sp.declare_design(
        declare_model,
        {"ATE": "Y1 - Y0"},
        {"plain": "Y ~ Z", "adjusted": "Y ~ Z + X"},
        assignment={"prob": [0.6, 0.4]},
        measurement={"Y": ("Y0", "Y1")},
        n=80,
        tau=0.3,
    )
    return design.draw(seed=20261225)


def main() -> None:
    for name, build in (
        ("adaptive", adaptive),
        ("bandit", bandit),
        ("cuped", cuped),
        ("msprt", msprt),
        ("switchback", switchback),
        ("postest", postest),
        ("declare", declare),
    ):
        path = HERE / f"dec20_design1_{name}.csv"
        build().to_csv(path, index=False, float_format=FMT)
        print("wrote", path.name)


if __name__ == "__main__":
    main()
