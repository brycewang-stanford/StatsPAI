"""Data behind ``test_ldv2_options_parity.py`` (written once, read by all sides).

Run from anywhere: ``python _generate_ldv2_options_data.py``. Writes
``ldv2_options_data.csv`` next to this file; Stata and R read those bytes.
Values are rounded to six decimals so that every reader parses the same
double.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(20261223)
    n_groups, size = 240, 4
    n = n_groups * size
    d = pd.DataFrame({"id": np.arange(1, n + 1)})
    d["grp"] = np.repeat(np.arange(1, n_groups + 1), size)
    d["alt"] = np.tile(np.arange(1, size + 1), n_groups)
    d["gc"] = (d["grp"] - 1) // 8 + 1  # 30 clusters, nest grp
    for v in ("x1", "x2", "z1", "z2", "z3"):
        d[v] = rng.normal(size=n)
    d["inc"] = np.repeat(rng.normal(size=n_groups), size)  # case variable
    u_g = rng.normal(size=30)[d["gc"] - 1]  # cluster effect

    def gumbel():
        return rng.gumbel(size=n)

    # ordered (values 1, 2, 3, 4) and nominal (1, 2, 3; 2 is the mode)
    lat = 0.7 * d.x1 - 0.4 * d.x2 + 0.4 * u_g + rng.logistic(size=n)
    d["yo"] = 1 + (lat > -1.2).astype(int) + (lat > 0.1) + (lat > 1.4)
    u = np.column_stack(
        [
            gumbel(),
            0.6 + 0.5 * d.x1 + 0.3 * u_g + gumbel(),
            -0.3 + 0.8 * d.x2 + gumbel(),
        ]
    )
    d["ym"] = u.argmax(axis=1) + 1
    # one choice per group; and a binary panel outcome: groups with 0-4 ones
    util = 0.8 * d.x1 - 0.5 * d.x2 + 0.3 * d.inc * (d.alt == 2) + gumbel()
    d["choice"] = (util == util.groupby(d.grp).transform("max")).astype(int)
    d["yk"] = (
        0.7 * d.x1 - 0.5 * d.x2 + np.repeat(rng.normal(size=n_groups), size)
        + rng.logistic(size=n) > 0
    ).astype(int)  # fmt: skip
    # zero-inflated counts, and hurdle counts
    mu = np.exp(0.7 + 0.4 * d.x1 - 0.2 * d.x2 + 0.2 * u_g)
    keep = rng.uniform(size=n) > 1 / (1 + np.exp(0.6 - 0.7 * d.z1))
    d["yz"] = np.where(keep, rng.poisson(mu), 0)
    d["yzn"] = np.where(keep, rng.poisson(rng.gamma(2.0, mu / 2.0)), 0)
    # truncated regression: the latent outcome; each fit truncates it
    d["yt"] = 1.0 + 0.8 * d.x1 - 0.5 * d.x2 + 0.3 * u_g + 1.2 * rng.normal(size=n)
    # beta outcome with modelled precision
    m = 1 / (1 + np.exp(-(0.3 + 0.6 * d.x1 - 0.4 * d.x2)))
    phi = np.exp(2.0 + 0.4 * d.z1)
    d["yf"] = np.clip(rng.beta(m * phi, (1 - m) * phi), 1e-4, 1 - 1e-4)
    # two probits, rho = 0.5
    e1 = rng.normal(size=n)
    e2 = 0.5 * e1 + np.sqrt(0.75) * rng.normal(size=n)
    d["b1"] = (0.3 + 0.5 * d.x1 + e1 > 0).astype(int)
    d["b2"] = (-0.2 + 0.4 * d.x2 + 0.3 * d.z1 + e2 > 0).astype(int)
    # linear IV: d endogenous, z1-z3 excluded, heteroskedastic errors
    v = rng.normal(size=n)
    d["endo"] = 0.35 * d.z1 + 0.25 * d.z2 + 0.1 * d.z3 + 0.3 * d.x1 + v
    d["yiv"] = (
        1 + 0.7 * d.endo + 0.4 * d.x1 + v + 0.4 * u_g
        + (0.6 + 0.4 * d.z1.abs()) * rng.normal(size=n)
    )  # fmt: skip
    # three seemingly unrelated equations
    cov = [[1.0, 0.6, 0.3], [0.6, 1.5, -0.2], [0.3, -0.2, 0.8]]
    e = rng.multivariate_normal(np.zeros(3), cov, size=n)
    d["s1"] = 1.0 + 0.8 * d.x1 + 0.4 * d.z1 + e[:, 0]
    d["s2"] = -0.5 + 0.6 * d.x2 - 0.3 * d.z1 + e[:, 1]
    d["s3"] = 0.2 + 0.7 * d.x1 + 0.2 * d.z2 + 0.1 * d.z3 + e[:, 2]
    d.round(6).to_csv(HERE / "ldv2_options_data.csv", index=False)


if __name__ == "__main__":
    main()
