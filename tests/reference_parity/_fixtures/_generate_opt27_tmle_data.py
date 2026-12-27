"""Data and shared nuisance predictions for the ``opt27_tmle`` fixtures.

Run before ``_generate_opt27_tmle_*.R``. The columns ``hz_*`` are the pooled
hazard densities of ``sp.conditional_density``: no program has the smoothed
version, so both sides of the ``sp.tmle_shift`` comparison take them as given.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp
from statspai.tmle._fluctuation import draw_folds

HERE = Path(__file__).parent


def make():
    rng = np.random.default_rng(2712)
    n = 420
    w1 = rng.normal(size=n).round(3)
    w2 = rng.integers(0, 2, n)
    # unbalanced clusters, labels that are neither consecutive nor sorted
    cl = rng.choice(np.r_[3, 7, 20, 21, 40:90:2], n)
    shock = pd.Series(rng.normal(size=100))[cl].to_numpy()
    # two decimals: ties in the treatment
    a = np.exp(0.3 * w1 + 0.2 * w2 + 0.4 * rng.normal(size=n)).round(2)
    yc = (a + w1 + 0.4 * shock + rng.normal(size=n)).round(4)
    yb = (rng.uniform(size=n) < 1 / (1 + np.exp(1 - a + 0.6 * w1))).astype(int)
    d = pd.DataFrame(dict(w1=w1, w2=w2, a=a, yc=yc, yb=yb, cl=cl))
    d["wt"] = np.exp(0.5 * rng.normal(size=n)).round(3)
    d["fold"] = rng.permutation(n) % 3
    # whole clusters in a fold, for the clustered fits
    codes = pd.factorize(d["cl"])[0]
    d["cfold"] = (rng.permutation(codes.max() + 1) % 3)[codes]
    d["bt"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.8 * w1 + 0.4 * w2))) * 1
    for cols, k in ((["w1"], 5), (["yc", "yb"], 4)):  # incomplete rows
        d.loc[rng.choice(n, k, replace=False), cols] = np.nan
    return d


def make_curves():
    """Periods 1-6 with censoring and two event types, two and three arms."""
    rng = np.random.default_rng(99)
    n = 480
    x = rng.normal(size=n).round(3)
    z = rng.integers(0, 2, n)
    d = pd.DataFrame(dict(x=x, z=z))
    d["a2"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.5 * x + 0.3 * z))) * 1
    p = np.column_stack([np.ones(n), np.exp(0.4 * z), np.exp(0.4 * x)])
    p = p / p.sum(axis=1, keepdims=True)
    code = (rng.uniform(size=n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    d["a3"] = np.array(["drug", "mix", "none"])[code]
    treated = d["a2"] - 0.7 * (d["a3"] == "none")
    time, kind = np.full(n, 6), np.zeros(n, int)
    for t in range(6, 0, -1):
        lost = rng.uniform(size=n) < 1 / (1 + np.exp(2.6 - 0.3 * x))
        time[lost], kind[lost] = t, 0
        for j in (1, 2):
            haz = 1 / (1 + np.exp(2.3 - 0.1 * t + 0.5 * treated - 0.4 * x - 0.2 * z))
            hit = rng.uniform(size=n) < haz / j
            time[hit], kind[hit] = t, j
    d["time"], d["kind"], d["any"] = time, kind, (kind > 0) * 1
    d["cl"] = rng.choice(np.r_[2, 5, 11, 30:95:2], n)
    d["wt"] = np.exp(0.5 * rng.normal(size=n)).round(3)
    d["fold"] = rng.permutation(n) % 4
    d["pk"] = np.where(z == 1, 0.35, 0.6)  # a known assignment probability
    d["ak"] = (rng.uniform(size=n) < d["pk"]) * 1
    gain = d["ak"] * (0.8 * x + 0.3 * z)
    d["y"] = (z + gain + rng.normal(size=n)).round(4)
    d["y2"] = (z + d["a2"] * (0.8 * x + 0.3 * z) + rng.normal(size=n)).round(4)
    gain = (d["a3"] == "mix") * x + (d["a3"] == "none") * z
    d["y3"] = (z + gain + rng.normal(size=n)).round(4)
    d["b2"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-d["y2"]))) * 1
    return d


def make_resamples():
    """Rows (and clusters) that ``sp.tmle(se_method='bootstrap')`` draws from the
    first 240 rows of the curves data with ``random_state=42``, one draw a line."""
    codes = pd.factorize(make_curves()["cl"][:240])[0]
    for name, m in (("", 240), ("_cluster", codes.max() + 1)):
        rng = np.random.default_rng(42)
        yield name, np.vstack([rng.integers(0, m, m) for _ in range(40)])


if __name__ == "__main__":
    for name, index in make_resamples():
        path = HERE / f"opt27_tmle_boot{name}.csv"
        pd.DataFrame(index).to_csv(path, index=False, header=False)
    make_curves().to_csv(
        HERE / "opt27_tmle_curves.csv", index=False, float_format="%.17g"
    )
    d = make()
    ok = d[["w1", "yc"]].notna().all(axis=1)
    fit = sp.conditional_density(
        d[ok], "a", ["w1", "w2"], learner="linear", n_bins=6, smooth=True
    )
    a = d.loc[ok, "a"]
    d["la"] = np.log(d["a"]).round(3)
    for name, at in dict(down=a - 0.3, no=a, up=a + 0.3, upup=a + 0.6).items():
        d.loc[ok, f"hz_{name}"] = fit.predict(d[ok], at=at)
    # the folds that conditional_density(n_folds=4, random_state=1) draws
    d.loc[ok, "cvfold"] = draw_folds(int(ok.sum()), 4, 1)
    d.to_csv(HERE / "opt27_tmle.csv", index=False, float_format="%.17g")
