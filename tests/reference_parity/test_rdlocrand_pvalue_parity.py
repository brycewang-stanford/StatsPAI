"""The two-sided p-values of ``sp.rdrandinf`` and ``sp.rdwinselect``:
``pvalue="abs"`` against R rdlocrand, ``pvalue="doubled"`` against Stata's.

Since the Stata 16 update of 28 April 2020 ``permute`` reports twice the
smaller one-sided p-value, and the two commands with it; R counts the draws
with ``|T| >= |T(obs)|``. The assignments each program drew are in the
fixtures and replace ours, so the comparisons have no simulation error
(``_generate_rdlocrand_doubled_Stata.do``, ``_generate_rdlocrand_abs_R.R``).
"""

import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.rd import _locrand_core

FIX = Path(__file__).parent / "_fixtures"
REPS = 500


@lru_cache(maxsize=None)
def _tables():
    d = pd.read_csv(FIX / "rdlocrand_doubled_data.csv")
    row = np.arange(1, len(d) + 1)
    d["rx"] = np.where(d.d == 1, 0.3 + 0.7 * (row % 3 == 0), 1.0 * (row % 5 == 0))
    ref = pd.read_csv(FIX / "rdlocrand_doubled_Stata.csv", skipinitialspace=True)
    return d, ref.set_index("case").value, _draws("rdlocrand_doubled_draws.csv")


def _draws(name):
    return {
        w: np.array([[int(ch) for ch in a[1:]] for a in g.assignment])
        for w, g in pd.read_csv(FIX / name).groupby("window")
    }


@lru_cache(maxsize=None)
def _r_tables():
    ref = json.loads((FIX / "rdlocrand_abs_R.json").read_text(encoding="utf-8"))
    return ref, _draws("rdlocrand_abs_draws.csv")


@pytest.fixture
def replay(monkeypatch):
    """Make the permutations those of the other program; every test starts
    from the first one, as the commands do with seed 777."""

    def use(lab, repeats=1):
        ones, zeros = np.flatnonzero(lab[0] == 1), np.flatnonzero(lab[0] == 0)
        index = np.empty((REPS, lab.shape[1]), dtype=int)
        for r, a in enumerate(lab[1:]):
            index[r, a == 1], index[r, a == 0] = ones, zeros
        index = np.vstack([index] * repeats)
        at = {"row": 0}

        def permutation_indices(rng, size, n):
            assert n == index.shape[1]
            out = index[at["row"] : at["row"] + size]
            at["row"] += size
            assert len(out) == size
            return out

        monkeypatch.setattr(_locrand_core, "permutation_indices", permutation_indices)

    return use


@pytest.fixture
def stata_draws(replay):
    return lambda window, repeats=1: replay(_tables()[2][window], repeats)


@pytest.fixture
def r_draws(replay):
    return lambda window, repeats=1: replay(_r_tables()[1][window], repeats)


def _rdrandinf(**kw):
    opts = dict(c=0, wl=-1.2, wr=1.2, n_perms=REPS, pvalue="doubled", ci=False)
    opts.update(kw)
    return sp.rdrandinf(_tables()[0], "y", "x", **opts)


@pytest.mark.parametrize("statistic", ["diffmeans", "ranksum", "ksmirnov"])
def test_statistics(stata_draws, statistic):
    stata_draws(12)
    fit = _rdrandinf(statistic=statistic)
    np.testing.assert_allclose(
        fit.pvalue, _tables()[1][f"rdrandinf_{statistic}"], rtol=1e-12
    )
    assert fit.model_info["pvalue_rule"] == "doubled"


def test_null_effect_and_fuzzy_design(stata_draws):
    ref = _tables()[1]
    stata_draws(12)
    np.testing.assert_allclose(
        _rdrandinf(nulltau=0.4).pvalue, ref["rdrandinf_nulltau"], rtol=1e-12
    )
    stata_draws(12)
    np.testing.assert_allclose(
        _rdrandinf(fuzzy="rx").pvalue, ref["rdrandinf_fuzzy"], rtol=1e-12
    )


def test_interval_inverts_the_same_test(stata_draws):
    stata_draws(12)
    ref = _tables()[1]
    fit = _rdrandinf(ci=np.arange(-40, 41) * 0.05)
    np.testing.assert_allclose(
        fit.ci, [ref["rdrandinf_ci_low"], ref["rdrandinf_ci_high"]], rtol=1e-12
    )


@pytest.mark.parametrize("statistic", ["diffmeans", "ranksum", "ksmirnov", "hotelling"])
@pytest.mark.parametrize("window", [6, 9, 12])
def test_window_selection(stata_draws, window, statistic):
    stata_draws(window, repeats=1 if statistic == "hotelling" else 2)
    np.testing.assert_allclose(
        _one_window(window, statistic, "doubled"),
        _tables()[1][f"rdwinselect_{statistic}_{window}"],
        rtol=1e-12,
    )


@pytest.mark.parametrize("statistic", ["diffmeans", "ranksum", "ksmirnov"])
def test_abs_is_r_rdrandinf(r_draws, statistic):
    ref = _r_tables()[0]
    r_draws(12)
    fit = _rdrandinf(statistic=statistic, pvalue="abs")
    np.testing.assert_allclose(fit.pvalue, ref[f"rdrandinf_{statistic}"], rtol=1e-12)
    if statistic == "diffmeans":
        r_draws(12)
        fit = _rdrandinf(nulltau=0.4, pvalue="abs")
        np.testing.assert_allclose(fit.pvalue, ref["rdrandinf_nulltau"], rtol=1e-12)


def _one_window(window, statistic, pvalue):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # one window: nothing to select
        return sp.rdwinselect(
            _tables()[0],
            "x",
            covs=["w", "y"],
            wmin=window / 10,
            wstep=0.3,
            nwindows=1,
            n_perms=REPS,
            statistic=statistic,
            pvalue=pvalue,
        ).p_value[0]


@pytest.mark.parametrize("statistic", ["diffmeans", "ranksum", "ksmirnov", "hotelling"])
@pytest.mark.parametrize("window", [6, 9, 12])
def test_abs_is_r_rdwinselect(r_draws, window, statistic):
    r_draws(window, repeats=1 if statistic == "hotelling" else 2)
    np.testing.assert_allclose(
        _one_window(window, statistic, "abs"),
        _r_tables()[0][f"rdwinselect_{statistic}_{window}"],
        rtol=1e-12,
    )


def test_rules_agree_when_the_distribution_is_symmetric():
    """Every split of a window with equal sides has its mirror image."""
    from itertools import combinations

    y = _tables()[0].y.to_numpy()[26:34]
    n = len(y)
    lab = np.zeros((70, n))
    for r, idx in enumerate(combinations(range(n), n // 2)):
        lab[r, list(idx)] = 1.0
    t = lab @ y / 4 - (1 - lab) @ y / 4
    from statspai.rd.locrand import _TailCounts

    for observed in t[:10]:
        p = {}
        for rule in ("abs", "doubled"):
            tails = _TailCounts(rule, observed, tol=1e-12)
            tails.add(t)
            p[rule] = float(tails.pvalue(len(t)))
        # the two tails overlap when T(obs) = 0
        expected = min(1.0, p["abs"]) if abs(observed) > 1e-12 else 1.0
        np.testing.assert_allclose(p["doubled"], expected, rtol=1e-12)


def test_default_is_unchanged_and_unknown_rules_are_refused():
    base = _rdrandinf(pvalue="abs", seed=1)
    assert sp.rdrandinf(
        _tables()[0], "y", "x", wl=-1.2, wr=1.2, n_perms=REPS, seed=1, ci=False
    ).pvalue == pytest.approx(base.pvalue, rel=1e-15)
    with pytest.raises(MethodIncompatibility, match="doubled"):
        _rdrandinf(pvalue="twice")
    with pytest.raises(MethodIncompatibility, match="doubled"):
        sp.rdwinselect(_tables()[0], "x", covs=["y"], pvalue="twice")
