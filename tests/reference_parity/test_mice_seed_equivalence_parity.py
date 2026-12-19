"""``sp.mice`` against R ``mice``: seed-replication equivalence (T3).

Multiple imputation is random by construction, and R's and NumPy's
generators cannot be aligned, so the comparison is between seed
distributions. Fixed data (``_fixtures/misc_sens_mi.csv``: 200 rows, ``y``
missing in 18 and ``x2`` in 38, so the equations do chain), Bayesian linear
regression imputation (``method="norm"``), m = 5 imputations after 10
iterations, then ``y ~ x1 + x2 + x3`` by least squares pooled with Rubin's
rules. 150 well-separated seeds (``1000 + 100000 k``) on each side:
``mice::mice`` 3.19.0 + ``pool`` (``_generate_mice_seed_R.R`` ->
``mice_seed_R.json``) and ``sp.mice`` (``_generate_mice_seed_py.py`` ->
``mice_seed_py.json``; about a second per call, hence frozen).

Pre-stated equivalence bound, fixed before either side was run: for each of
the four pooled coefficients the two seed means differ by less than 0.1
pooled standard errors, judged by two one-sided tests at 5% (the 90%
interval of the difference of seed means lies inside the bound). Observed:
differences of 0.0001 to 0.006 pooled SE, half-widths below 0.04.

The frozen StatsPAI side is re-derived here for three seeds on macOS, where
it was made. ``Generator.multivariate_normal`` factors the covariance by SVD,
and the signs of singular vectors are the LAPACK build's choice, so one seed
gives another draw from the same distribution on another platform (on Linux
the pooled coefficients of a seed move by 0.02 to 2 per cent, well inside the
between-seed spread). Every platform therefore also runs 40 seeds live and
compares their mean with R's.

Not covered: ``method="pmm"`` (the R side is in the fixture; the StatsPAI
side was not run), ``logreg`` / ``polyreg``, and ``predictors=``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "mice_seed_R.json").read_text(encoding="utf-8"))
PY = json.loads((FX / "mice_seed_py.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "misc_sens_mi.csv")
TERMS = ["(Intercept)", "x1", "x2", "x3"]
BOUND_IN_POOLED_SE = 0.1


def _arrays(side, what):
    return np.asarray(side["norm"][what], dtype=float)


def test_design_of_the_study():
    assert R["seeds"] == PY["seeds"] == [1000 + 100000 * k for k in range(150)]
    assert R["meta"]["terms"] == TERMS
    assert R["meta"]["m"] == PY["meta"]["m"] == 5
    assert R["meta"]["maxit"] == PY["meta"]["max_iter"] == 10


@pytest.mark.parametrize("j,term", list(enumerate(TERMS)))
def test_seed_means_of_the_pooled_coefficient_are_equivalent(j, term):
    r, py = _arrays(R, "est")[:, j], _arrays(PY, "est")[:, j]
    bound = BOUND_IN_POOLED_SE * _arrays(R, "se")[:, j].mean()
    diff = py.mean() - r.mean()
    se = np.sqrt(py.var(ddof=1) / len(py) + r.var(ddof=1) / len(r))
    half = stats.t.ppf(0.95, len(py) + len(r) - 2) * se
    # TOST at 5%: the 90% interval of the difference lies inside the bound
    assert -bound < diff - half and diff + half < bound
    # the study can tell: the interval is narrower than half the bound
    assert half < bound / 2


@pytest.mark.parametrize("j,term", list(enumerate(TERMS)))
def test_pooled_standard_errors_and_seed_spread_are_comparable(j, term):
    """Rubin's total variance and the between-seed spread: within 10% and
    25% of R's (observed 1.3% and 9%)."""
    se_ratio = _arrays(PY, "se")[:, j].mean() / _arrays(R, "se")[:, j].mean()
    assert se_ratio == pytest.approx(1.0, abs=0.10)
    sd_ratio = _arrays(PY, "est")[:, j].std(ddof=1) / _arrays(R, "est")[:, j].std(
        ddof=1
    )
    assert sd_ratio == pytest.approx(1.0, abs=0.25)


def _generator():
    spec = importlib.util.spec_from_file_location(
        "_mice_seed_generator", FX / "_generate_mice_seed_py.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


same_lapack = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="frozen on macOS; SVD signs make a seeded draw platform-specific",
)


@pytest.mark.parametrize("n_seeds", [40])
def test_live_seed_means_agree_with_r(n_seeds):
    """Holds on any platform: live seed means within 4.5 Monte Carlo standard
    errors of R's (two-sided p of 7e-6 per coefficient), and the mean pooled
    standard error within 10%."""
    gen = _generator()
    runs = [gen.pooled(DATA, "norm", s) for s in PY["seeds"][:n_seeds]]
    est, se = (np.asarray([run[i] for run in runs]) for i in (0, 1))
    r_est = _arrays(R, "est")
    mc = np.sqrt(est.var(axis=0, ddof=1) / n_seeds + r_est.var(axis=0, ddof=1) / 150)
    z = (est.mean(axis=0) - r_est.mean(axis=0)) / mc
    assert np.all(np.abs(z) < 4.5), z
    np.testing.assert_allclose(se.mean(axis=0), _arrays(R, "se").mean(axis=0), rtol=0.1)


@same_lapack
def test_frozen_statspai_side_reproduces():
    gen = _generator()
    for k in (74, 149):
        est, se = gen.pooled(DATA, "norm", PY["seeds"][k])
        # the same generator stream and least-squares fits over ten chained
        # iterations
        np.testing.assert_allclose(est, PY["norm"]["est"][k], rtol=1e-8)
        np.testing.assert_allclose(se, PY["norm"]["se"][k], rtol=1e-8)


def test_observed_cells_are_left_as_they_were():
    imp = sp.mice(DATA, m=5, max_iter=10, method="norm", seed=PY["seeds"][0])
    seen = DATA.notna().to_numpy()
    for i in range(5):
        c = imp.complete(i)
        np.testing.assert_array_equal(c.to_numpy()[seen], DATA.to_numpy()[seen])
        assert not c.isna().any().any()


@same_lapack
def test_first_seed_from_a_direct_call():
    """The frozen row of seed 1000 from ``sp.mice`` called here."""
    imp = sp.mice(DATA, m=5, max_iter=10, method="norm", seed=PY["seeds"][0])
    coefs = []
    for i in range(5):
        c = imp.complete(i)
        X = np.column_stack([np.ones(len(c)), c["x1"], c["x2"], c["x3"]])
        coefs.append(np.linalg.lstsq(X, c["y"].to_numpy(), rcond=None)[0])
    np.testing.assert_allclose(np.mean(coefs, axis=0), PY["norm"]["est"][0], rtol=1e-8)
