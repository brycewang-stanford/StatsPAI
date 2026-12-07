"""Reference check: risk measures and extreme value fits recover known truth.

Each DGP has a known population value; estimates must be within four
standard errors (4-sigma convention of this suite). Cross-language
numbers for the same functions (R MASS / fGarch / evir / evd, Stata 18
``mlexp`` and ``_pctile``) are pinned in ``tests/test_book_dec05r2_risk.py``.

=====================================  ==============================
function                               population value
=====================================  ==============================
``sp.hill`` (Pareto, alpha = 3)        xi = 1/3
``sp.gpd_fit`` (GPD xi=.2, beta=1)     xi = 0.2, beta = 1
``sp.gev_fit`` (GEV xi=.1, 1, 0)       (0.1, 1, 0)
``sp.fit_distribution`` (t, df = 5)    (m, s, df) = (0, 1, 5)
``sp.value_at_risk`` normal            mu + sigma * z_alpha
``sp.extremal_index`` iid / AR max     1 / 0.5
=====================================  ==============================
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import statspai as sp


def _within(est: float, truth: float, se: float, n_sigma: float = 4.0) -> bool:
    return abs(est - truth) <= n_sigma * se


def test_hill_recovers_pareto_index():
    x = stats.pareto.rvs(3.0, size=20000, random_state=11)
    res = sp.hill(x, k=2000)
    assert _within(res.xi, 1 / 3, res.se)


def test_gpd_recovers_parameters():
    y = stats.genpareto.rvs(0.2, scale=1.0, size=4000, random_state=12)
    fit = sp.gpd_fit(y, threshold=0.0)
    assert _within(fit.xi, 0.2, fit.se["xi"])
    assert _within(fit.beta, 1.0, fit.se["beta"])


def test_gev_recovers_parameters():
    # scipy's genextreme shape c is -xi
    m = stats.genextreme.rvs(-0.1, loc=0.0, scale=1.0, size=3000, random_state=13)
    fit = sp.gev_fit(m)
    for name, truth in (("xi", 0.1), ("sigma", 1.0), ("mu", 0.0)):
        assert _within(fit[name], truth, fit.se[name])


def test_t_fit_recovers_parameters():
    x = stats.t.rvs(5.0, size=5000, random_state=14)
    fit = sp.fit_distribution(x, dist="t")
    for name, truth in (("m", 0.0), ("s", 1.0), ("df", 5.0)):
        assert _within(fit.params[name], truth, fit.se[name])


def test_normal_var_es_closed_form():
    x = stats.norm.rvs(0.001, 0.02, size=20000, random_state=15)
    res = sp.value_at_risk(x, alpha=0.01, method="normal")
    m, s = x.mean(), x.std(ddof=1)
    z = stats.norm.ppf(0.01)
    assert res.var == pytest.approx(m + s * z, rel=1e-12)
    assert res.es == pytest.approx(m - s * stats.norm.pdf(z) / 0.01, rel=1e-12)
    # and both are close to the population values (sampling error of a few 1e-4)
    assert res.var == pytest.approx(0.001 + 0.02 * z, abs=1.5e-3)


def test_extremal_index_iid_and_paired_clusters():
    rs = np.random.RandomState(16)
    e = rs.standard_normal(40000)
    assert sp.extremal_index(e, 2.5).theta == pytest.approx(1.0, abs=0.1)
    # max(e_t, e_{t-1}) makes exceedances come in pairs: theta = 1/2
    paired = np.maximum(e[1:], e[:-1])
    assert sp.extremal_index(paired, 2.5).theta == pytest.approx(0.5, abs=0.1)
