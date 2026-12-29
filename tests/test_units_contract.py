"""Results do not depend on the units of the data.

The example on the card of every function is run again with the outcome, and
then the covariates, multiplied by 1,024 and by 1/1,024 (see
``tests/_units_scan.py``). Every estimate, standard error and variance must
come back multiplied by the matching power of the factor.

A function that fails here has an absolute tolerance, a start value, a bound,
a fixed ridge or a penalty on raw columns. ``docs/dev/handbook/
cross_cutting.md`` says how to write it. ``EXEMPT`` is for examples whose
answer must move, with the reason; it names the side that moves, so the other
side is still checked.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any, Dict, Tuple

import numpy as np
import pytest

import statspai as sp
from tests._units_scan import examples, scan

BOTH = ("outcome", "covariates")
Y = ("outcome",)
X = ("covariates",)

# ---------------------------------------------------------------- reasons
PRIOR = "fixed prior scales in the units of the data, set by the user"
LOGLIK = "a log-likelihood or a criterion: it shifts by a constant"
LOGSCALE = "log scale or log rate parameter: it shifts by the log of the factor"
WINDOW = "cutoffs, windows or bandwidths fixed in the example"
BOUND_M = "the smoothness bound M is fixed in the example"
PART = "only one of several inputs in the same units is rescaled"
FIXED = "a number in the units of the data is fixed in the example"
LEARNER = "the example passes its own penalised learners, fitted as given"
FIXED_PARAMS = "the example fixes the variances of the model in units of the data"
KAPPA = "init='diffuse' gives the first state a fixed variance kappa; use init='exact'"
LOGOUT = "the model is in logs of the outcome: indices and ratios are invariant"
SHARE = "the outcome is a share, which a rescaled outcome is not"
CONSTRAINT = "the constraint in the example is a fixed number in units of the data"
EXPB = "exp(b) of a coefficient is not a power of the factor"
THRESHOLD = "a threshold or block size fixed in units of the data"
BOUNDS = "the bounds of the outcome are fixed numbers in the example"
SIMEX = "the measurement error SD is given in units of the covariate"
START = "user start values in units of the data"
LCSF = "degenerate example with a single class: a different local maximum"
CE_DPI = (
    "the published criterion has a term in the units of x times y squared, reported "
    "by a warning, and the line search the absolute tolerance of R and Stata in x"
)
GRID = "the grid of the Rotemberg intervals is -10 to 10, documented; use ci_grid="

#: name -> (what moves, why it must)
EXEMPT: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "bayes_arima": (Y, PRIOR),
    "bayes_clogit": (X, PRIOR),
    "bayes_cox": (X, PRIOR),
    "bayes_frontier": (BOTH, PRIOR),
    "bayes_heckman": (BOTH, PRIOR),
    "bayes_impute_po": (BOTH, PRIOR),
    "bayes_ivqr": (BOTH, PRIOR),
    "bayes_ivreg": (BOTH, PRIOR),
    "bayes_measurement_error": (BOTH, PRIOR),
    "bayes_mixed": (BOTH, PRIOR),
    "bayes_mixlogit": (X, PRIOR),
    "bayes_mnprobit": (X, PRIOR),
    "bayes_mvn": (Y, PRIOR),
    "bayes_nl": (BOTH, PRIOR),
    "bayes_shrink": (Y, PRIOR),
    "bayes_tar": (Y, PRIOR),
    "betareg": (Y, SHARE),
    "betel": (BOTH, PRIOR),
    "bjs_pretrend_joint": (Y, PART),
    "boxcox": (Y, LOGSCALE),
    "cnsreg": (BOTH, CONSTRAINT),
    "compare_distributions": (X, LOGLIK),
    "conditional_density": (Y, LOGLIK),
    "conformal_continuous": (X, PART),
    "conformal_regression": (X, PART),
    "conjugate_mvreg": (X, PRIOR),
    "countfit": (X, EXPB),
    "did_calibrated_simulation": (Y, FIXED),
    "dlm": (Y, FIXED_PARAMS),
    "dml_model_averaging": (X, LEARNER),
    "etregress": (Y, LOGSCALE),
    "extremal_index": (X, THRESHOLD),
    "fit_distribution": (X, LOGLIK),
    "fracreg": (Y, SHARE),
    "frontier": (Y, LOGSCALE),
    "gengam": (Y, LOGSCALE),
    "gev_fit": (X, LOGLIK),
    "gpd_fit": (X, THRESHOLD),
    "grf_calibration": (Y, PART),
    "horowitz_manski": (Y, BOUNDS),
    "inla": (X, PRIOR),
    "ivtobit": (Y, LOGSCALE),
    "kalman_filter": (Y, FIXED_PARAMS),
    "lagged_regression": (BOTH, THRESHOLD),
    "lcsf": (Y, LCSF),
    "lpbwselect_ce_dpi": (BOTH, CE_DPI),
    "lpbwselect_ce_rot": (X, WINDOW),
    "lpbwselect_mse_dpi": (X, WINDOW),
    "lpbwselect_mse_rot": (X, WINDOW),
    "lprobust": (X, WINDOW),
    "lprobust_at_point": (X, WINDOW),
    "malmquist": (Y, LOGOUT),
    "megamma": (Y, LOGSCALE),
    "mestreg": (Y, LOGSCALE),
    "metafrontier": (Y, LOGOUT),
    "mr_multivariable": (Y, PART),
    "msprt": (Y, PRIOR),
    "multi_cutoff_rd": (X, WINDOW),
    "nls": (X, START),
    "notch": (X, WINDOW),
    "npadditive": (X, WINDOW),
    "npdeneq_test": (BOTH, PART),
    "npdensity": (X, LOGLIK),
    "nppanel": (X, WINDOW),
    "npshape": (X, WINDOW),
    "pate": (X, PART),
    "pglm": (Y, LOGSCALE),
    "pp_fit": (X, THRESHOLD),
    "ppi_mean": (Y, PART),
    "rd_bias_aware_fuzzy": (BOTH, BOUND_M),
    "rd_diff_in_disc": (X, WINDOW),
    "rd_honest": (BOTH, BOUND_M),
    "rd_multi_extrapolate": (X, WINDOW),
    "rd_optimized": (BOTH, BOUND_M),
    "rdmc": (X, WINDOW),
    "rdmcplot": (X, WINDOW),
    "rdrandinf": (X, WINDOW),
    "rdrbounds": (X, WINDOW),
    "rdsensitivity": (X, WINDOW),
    "rotemberg_summary": (BOTH, GRID),
    "semiparametric_bayes": (BOTH, PRIOR),
    "simex": (X, SIMEX),
    "smc_filter": (Y, PRIOR),
    "smoothed_gph": (Y, LOGLIK),
    "statespace": (Y, KAPPA),
    "stochvol": (Y, PRIOR),
    "structural_break": (Y, LOGLIK),
    "super_learner": (X, LEARNER),
    "survreg": (Y, LOGSCALE),
    "truncreg": (Y, LOGSCALE),
    "waic": (X, LOGLIK),
    "xtfrontier": (Y, LOGSCALE),
    "zisf": (Y, LOGSCALE),
}

#: name -> (entries of the result that may move, why): diagnostics of a search
IGNORE: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "blp": (
        (
            "model_info.sigma0",
            "model_info.step1_sigma",
            "model_info.projected_gradient_norm",
        ),
        "start value and first-step search in scaled units; estimates are checked",
    ),
}

#: two minutes or more each; run by hand after a change
SLOW = frozenset(
    {"bcf_factor_exposure", "bcf_longitudinal", "bcf_ordinal", "did_workflow"}
)


@functools.lru_cache(maxsize=1)
def _examples() -> Dict[str, str]:
    return examples()


@pytest.mark.parametrize("name", sorted(set(_examples()) - SLOW))
def test_an_example_in_other_units(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # some examples write a table or a figure
    moves = scan(name, _examples()[name])
    if moves is None:
        pytest.skip("no continuous outcome or covariate in the example")
    allowed, _ = EXEMPT.get(name, ((), ""))
    entries, _ = IGNORE.get(name, ((), ""))
    left = [
        str(m)
        for m in moves
        if m.what not in allowed and not m.entry.startswith(entries)
    ]
    assert not left, f"sp.{name} depends on units:\n" + "\n".join(left[:12])


def test_exemptions_name_functions_and_a_reason():
    assert set(EXEMPT) | set(IGNORE) | SLOW <= set(_examples())
    for name, (kinds, why) in EXEMPT.items():
        assert kinds and set(kinds) <= set(BOTH), name
        assert len(why) > 20, name


# ------------------------------------------------------ the scanner itself
def _ridge(y: np.ndarray, X: np.ndarray, penalty: Any = 1.0) -> Dict[str, Any]:
    """Ridge regression with a fixed penalty: what the scan is there to find."""
    A = X.T @ X + penalty * np.eye(X.shape[1])
    return {"coef": np.linalg.solve(A, X.T @ y)}


EXAMPLE = """
rng = np.random.default_rng(0)
X = rng.normal(size=(60, 2))
y = X @ np.array([1.0, 2.0]) + rng.normal(size=60)
sp._probe(y, X, penalty=%s)
"""


def test_the_scan_finds_a_fixed_penalty(monkeypatch):
    monkeypatch.setattr(sp, "_probe", _ridge, raising=False)
    assert scan("_probe", EXAMPLE % "0.0") == []
    found = scan("_probe", EXAMPLE % "1.0")
    assert found and {m.what for m in found} == {"covariates"}


@pytest.mark.parametrize("name", ["regress", "did", "rdrobust", "synth", "ivreg"])
def test_the_scan_reads_the_main_estimators(name):
    """An example the scan cannot rescale would pass without being checked."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert scan(name, _examples()[name], factors=(2.0**10,)) is not None
