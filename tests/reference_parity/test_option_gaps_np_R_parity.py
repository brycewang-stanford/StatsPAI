"""Kernels, discrete kernels, degrees and bandwidth rules of the
semiparametric estimators and kernel tests, against R ``np`` 0.70-5.

``np`` has the Gaussian, the unit-variance Epanechnikov (``'epan'`` here) and
the uniform kernel. The other kernels of ``sp`` go through the same product
kernel, which ``test_option_gaps_st_Stata_parity.py`` compares with Stata's
``npregress`` for all eight kernels Stata has. Reference values:
``_fixtures/_generate_option_gaps_np_R.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "option_gaps_np_R.json").read_text(encoding="utf-8"))
KERNELS = {"gaussian": "gaussian", "epan": "epanechnikov", "uniform": "uniform"}
UNORDERED = {"aitchison-aitken": "aitchisonaitken", "li-racine": "liracine"}
ORDERED = {
    "wang-van-ryzin": "wangvanryzin",
    "li-racine": "liracine",
    "racine-li-yan": "racineliyan",
}
DEGREE = {"lc": 0, "ll": 1}


@pytest.fixture(scope="module")
def d():
    out = pd.read_csv(HERE / "np_semi_data.csv")
    return out.assign(u=out["g"] % 3, o=out["t"])


def close(got, want, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol, atol
    )


kernels = pytest.mark.parametrize("kernel", sorted(KERNELS))


@kernels
def test_npdeneqtest_kernels(d, kernel):
    r = sp.npdeneq_test(d.a, d.b, bandwidth=0.4, n_boot=9, kernel=kernel)
    close([r.raw, r.statistic], R["kernel"][KERNELS[kernel]]["deneq"])


@kernels
def test_npcmstest_kernels(d, kernel):
    c = R["kernel"][KERNELS[kernel]]["cms"]
    r = sp.npspec_test(d, "y ~ a + w", bandwidth=c["bw"], n_boot=9, kernel=kernel)
    n = len(d)  # npcmstest divides by n^2 where the U-statistic has n (n - 1)
    close(r.raw * (n - 1) / n, c["In"])
    close(r.statistic * np.sqrt((n - 1) / n), c["Jn"])


@kernels
@pytest.mark.parametrize("rt", sorted(DEGREE))
def test_npsigtest_kernels(d, kernel, rt):
    for v, want in zip(("a", "w"), R["kernel"][KERNELS[kernel]]["sig"][rt]):
        r = sp.npsig_test(
            d,
            "y",
            ["a", "w"],
            v,
            degree=DEGREE[rt],
            bandwidth=[2.2, 2.6],
            pivot=False,
            n_boot=9,
            kernel=kernel,
        )
        close(r.raw, want)


@kernels
@pytest.mark.parametrize("rt", sorted(DEGREE))
def test_npplreg_kernels(d, kernel, rt):
    r = sp.semipar(
        d,
        "y",
        ["a", "w"],
        "z",
        degree=DEGREE[rt],
        bandwidth={"y": 0.5, "a": 0.6, "w": 0.7},
        kernel=kernel,
    )
    close(r.params, R["kernel"][KERNELS[kernel]]["plreg"][rt])


@kernels
def test_npscoef_kernels(d, kernel):
    r = sp.smooth_coef(d, "y", ["a", "w"], "z", bandwidth=0.55, kernel=kernel)
    want = R["kernel"][KERNELS[kernel]]["scoef"]
    close(r.coefficients, want["coef"], atol=1e-11)
    close(r.fitted, want["fitted"], atol=1e-11)


@kernels
def test_density_kernels(d, kernel):
    want = R["kernel"][KERNELS[kernel]]
    r = sp.npdensity(d, ["a", "z"], bandwidth=[0.5, 0.6], kernel=kernel)
    close(r.density, want["den"])
    r = sp.npcdensity(
        d, "y", ["a", "w"], bandwidth={"y": 0.6, "a": 1.1, "w": 1.3}, kernel=kernel
    )
    close(r.density, want["cden"])


@pytest.mark.parametrize("ordered", sorted(ORDERED))
@pytest.mark.parametrize("unordered", sorted(UNORDERED))
def test_discrete_kernels(d, unordered, ordered):
    key = f"{UNORDERED[unordered]}_{ORDERED[ordered]}"
    kw = dict(
        unordered=["u"],
        ordered=["o"],
        unordered_kernel=unordered,
        ordered_kernel=ordered,
    )
    r = sp.npdensity(d, ["z", "u", "o"], bandwidth=[0.6, 0.3, 0.4], **kw)
    close(r.density, R["den_mixed"][key])
    h = {"y": 0.6, "z": 0.6, "u": 0.3, "o": 0.4}
    r = sp.npcdensity(d, "y", ["z", "u", "o"], bandwidth=h, **kw)
    close(r.density, R["cden_mixed"][key])


def test_discrete_regressors_in_semiparametric_models(d):
    """np's default for an unordered variable is Aitchison and Aitken's kernel
    (1 - l for the same category, l / (c - 1) otherwise), ours Li and Racine's
    (1 and l). Up to a factor they are one kernel."""
    kw = dict(unordered=["u"], ordered=["o"])
    h = {"z": 0.6, "u": 0.3 / (2 * (1 - 0.3)), "o": 0.4}
    r = sp.smooth_coef(d, "y", ["a", "w"], ["z", "u", "o"], bandwidth=h, **kw)
    close(r.fitted, R["scoef_mixed"])
    h = list(h.values())
    r = sp.semipar(d, "y", ["a", "w"], ["z", "u", "o"], degree=0, bandwidth=h, **kw)
    close(r.params, R["plreg_mixed"])


def test_least_squares_and_likelihood_bandwidths_of_a_density(d):
    for rule, key in (("cv_ls", "cv.ls"), ("cv_ml", "cv.ml")):
        r = sp.npdensity(d, ["a", "z"], bandwidth=rule)
        close(r.bandwidths, R["bw_den"][key]["bw"], 1e-5)
    # cv_ls of a conditional density: test_np_kernel_parity.py, which also
    # says where np's criterion differs
    want = R["bw_cden"]["cv.ml"]
    r = sp.npcdensity(d, "y", "z", bandwidth="cv_ml")
    close(r.bandwidths, [want["ybw"], want["xbw"]], 1e-5)


def test_rule_of_thumb_and_the_one_of_np(d):
    """Ours is ``1.06 min(sd, IQR / 1.349)``. np takes the exact constants and
    the median absolute deviation as a third measure of spread."""

    def spread(v, as_np):
        x = d[v]
        iqr = float(np.subtract(*np.percentile(x, [75, 25])))
        if not as_np:
            return 1.06 * min(x.std(), iqr / 1.349)
        mad = 1.4826 * float((x - x.median()).abs().median())
        return 1.059224 * min(x.std(), iqr / (2 * stats.norm.ppf(0.75)), mad)

    rate = len(d) ** (-1 / 6)
    r = sp.npdensity(d, ["a", "z"], bandwidth="rot").bandwidths
    close(r, [spread(v, False) * rate for v in "az"])
    want = R["bw_den"]["normal-reference"]["bw"]
    close([spread(v, True) * rate for v in "az"], want)
    r = sp.npcdensity(d, "y", "z", bandwidth="rot").bandwidths
    close(r, [spread(v, False) * rate for v in "yz"])
    want = R["bw_cden"]["normal-reference"]
    close([spread(v, True) * rate for v in "yz"], [want["ybw"], want["xbw"]])


def test_ichimura_epanechnikov(d):
    want = R["index"]
    r = sp.single_index(d, "s", ["a", "b", "w"], kernel="epan", n_starts=8)
    close(r.diagnostics["Criterion"], want["value"], 1e-12)
    close([*r.params, r.bandwidth], [*want["beta"], want["bw"]], 1e-6)
    close(r.predict(), want["fitted"], 1e-6, atol=1e-7)
