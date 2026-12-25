"""Options of the selectors, smoothers and tests, against R.

``nnmatch``, ``bwregul`` and ``bwcheck`` of ``nprobust::lpbwselect``;
``loess.control(cell, iterations)``; ``multimode::bw.crit`` on an interval; the
Sheather-Jones bandwidth inside the kernel tests; ``np`` tests with categorical
variables. Reference values:
``_fixtures/_generate_option_values_smooth_R.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "option_values_smooth_R.json").read_text(encoding="utf-8"))
SELECT = {
    "mse-dpi": sp.lpbwselect_mse_dpi,
    "ce-rot": sp.lpbwselect_ce_rot,
    "imse-dpi": sp.lpbwselect_imse_dpi,
}


@pytest.fixture(scope="module")
def d():
    out = pd.read_csv(HERE / "np_semi_data.csv")
    return out.assign(u=out["g"] % 3, o=out["t"])


def close(got, want, rtol=1e-6, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol, atol
    )


@pytest.mark.parametrize("case", R["selectors"])
def test_bandwidth_selectors(case):
    s = pd.read_csv(HERE / "lprobust_selectors_data.csv").query("design == 'smooth'")
    kw = dict(n_neighbors=case["nn"], bwregul=case["regul"], bwcheck=case["check"], p=1)
    at = {"imsegrid": 12} if case["rule"] == "imse-dpi" else {"eval_point": 0.4}
    got = SELECT[case["rule"]](s.x.to_numpy(), s.y.to_numpy(), **at, **kw)
    close([got["h"], got["b"]], [case["h"], case["b"]])


@pytest.mark.parametrize("case", R["loess"])
def test_loess_cells_and_iterations(d, case):
    kw = dict(cell=case["cell"], iterations=case["iterations"])
    r = sp.loess(d, "y", "z", span=0.5, family="symmetric", **kw)
    close(r.predict(R["at"]), case["fit"], 1e-7)


@pytest.mark.parametrize("case", R["critical"])
def test_critical_bandwidth_on_an_interval(d, case):
    box = None if case["low"] == -99 else (case["low"], case["high"])
    r = sp.silverman_test(d.a, modes=case["modes"], support=box, n_boot=1)
    close(r.statistic, case["h"])


def test_sheather_jones_bandwidth_of_the_tests(d):
    a = sp.npsym_test(d.a, bandwidth="sj", n_boot=0)
    b = sp.npsym_test(d.a, bandwidth=R["sj"]["a"], n_boot=0)
    close(list(a.bandwidth.values()), R["sj"]["a"])
    close(a.statistic, b.statistic)
    a = sp.npdeneq_test(d.a, d.b, bandwidth="sj", n_boot=0)
    close(list(a.bandwidth.values()), R["sj"]["pooled"])


def test_categorical_variables(d):
    kw = dict(unordered=["u"], ordered=["o"], bandwidth=[0.6, 0.3, 0.4], n_boot=9)
    names = ["z", "u", "o"]
    r = sp.npdeneq_test(d[names].iloc[:40], d[names].iloc[40:], **kw)
    # np makes the unordered kernel of a density add up to one over the three
    # categories, 1 + 2 * 0.3 = 1.6: a factor of I that cancels in T
    close([r.statistic, r.raw / 1.6], R["deneq_mixed"], 1e-9)
    r = sp.npsig_test(d, "y", names, "z", degree=0, pivot=False, **kw)
    close(r.raw, R["sig_mixed"][0], 1e-9)


def test_partial_effect_of_a_category(d):
    """np takes the difference between the category an observation has and
    the first one (the one below, if ordered), averaged over observations.
    ``npsig_test`` adds up every category's difference from the first at every
    observation, the statistic of Racine, Hart and Li (2006). Both are
    functions of the same regression."""
    names = ["z", "u", "o"]
    kw = dict(degree=0, bandwidth=[0.6, 0.3, 0.4], unordered=["u"], ordered=["o"])
    fit = sp.npregress(d, "y", names, vce="none", **kw)
    close(fit.fitted, R["reg_mixed"], 1e-9)

    def m(**change):
        out = fit.predict(d[names].assign(**change))
        return np.asarray(out["fit"] if isinstance(out, pd.DataFrame) else out)

    levels = np.sort(d.o.unique())
    below = np.where(d.o == levels[0], levels[1], d.o - 1)
    own = [np.mean((m() - m(u=0)) ** 2), np.mean((m() - m(o=below)) ** 2)]
    close(own, R["sig_mixed"][1:], 1e-9)
    every = [
        sum(np.mean((m(**{v: k}) - m(**{v: lev[0]})) ** 2) for k in lev[1:])
        for v, lev in (("u", [0, 1, 2]), ("o", levels))
    ]
    got = [
        sp.npsig_test(d, "y", names, v, pivot=False, n_boot=9, **kw).raw for v in "uo"
    ]
    close(got, every, 1e-9)
