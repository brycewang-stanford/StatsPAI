"""Options of ``sp.tmle``, ``sp.ctmle`` and ``sp.hal_tmle`` against R.

``_fixtures/_generate_opt27_tmle.R``: R ``tmle`` 2.1.1 given out-of-fold fits
(``fold_indices``), refitted on the same resampled rows
(``se_method='bootstrap'``, ``n_boot``) and combined over three arms
(``reference``); ``ctmle`` 0.1.2 with bounds that bind; hal9001 / LiblineaR fits
with other costs and bounds.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_tmle_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "opt27_tmle_curves.csv")
W = ["x", "z"]
OLS = [LinearRegression()]
LOGIT = [LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-13)]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _tmle(y, data=DATA, treat="a2", **options):
    return sp.tmle(
        data,
        y,
        treat,
        W,
        outcome_library=LOGIT if y == "b2" else OLS,
        propensity_library=LOGIT,
        q_bound=5e-4,  # tmle's alpha = 0.9995
        **options,
    )


def _check(table, ref, rtol):
    for name, r in ref.items():
        row = table.loc[name]
        se = row["se_log"] if name.startswith(("RR", "OR")) else row["se"]
        np.testing.assert_allclose(
            [row["estimate"], se], [r["psi"], r["se"]], rtol=rtol
        )
        if "ci" in r:
            np.testing.assert_allclose(
                row[["ci_lower", "ci_upper"]].astype(float), r["ci"], rtol=rtol
            )
            np.testing.assert_allclose(row["pvalue"], r["p"], rtol=1e-6)


@pytest.mark.parametrize("y", ["y2", "b2"])
def test_cross_fitted(y):
    options = dict(estimand="ATE", fluctuation="per_arm")
    fit = _tmle(y, fold_indices=DATA["fold"], **options)
    # 1e-7: tmle leaves the logit of its fluctuation at glm's default stop
    _check(fit.detail.set_index("parameter"), R[f"cv_{y}"], 1e-7)
    folds = (pd.factorize(DATA["cl"], sort=True)[0] + 1) % 3
    fit = _tmle(y, fold_indices=folds, cluster="cl", **options)
    _check(fit.detail.set_index("parameter"), R[f"cv_cluster_{y}"], 1e-7)


@pytest.mark.parametrize("cluster", [None, "cl"])
@pytest.mark.parametrize("y", ["y2", "b2"])
def test_bootstrap(y, cluster):
    """Standard deviation and percentile limits of the same 40 refits."""
    kw = dict(data=DATA[:240], n_boot=40, cluster=cluster)
    kw.update(estimand="ATE", fluctuation="per_arm")
    fit = _tmle(y, se_method="bootstrap", **kw)
    ref = R[f"boot_{'cluster_' if cluster else ''}{y}"]
    table = fit.detail.set_index("parameter")
    for name, (se, low, high, _) in ref.items():
        got = table.loc[name, ["se", "ci_lower", "ci_upper"]].astype(float)
        np.testing.assert_allclose(got, [se, low, high], rtol=1e-7)
    np.testing.assert_allclose([fit.se, *fit.ci], ref["ATE"][:3], rtol=1e-7)
    same = _tmle(y, vce="bootstrap", **kw)
    assert (same.se, same.ci) == (fit.se, fit.ci)


def test_vce_robust_is_the_default():
    a, b = _tmle("y2"), _tmle("y2", vce="robust")
    assert (a.estimate, a.se, a.ci) == (b.estimate, b.se, b.ci)


@pytest.mark.parametrize("y", ["y3", "b2"])
def test_reference_level(y):
    ref = R[f"tsm_{y}"]
    fit = sp.tmle(
        DATA,
        y,
        "a3",
        W,
        estimand="TSM",
        reference="mix",
        weights="wt",
        propensity_bounds=(0.025, 1.0),
        q_bound=5e-4,
        Q=np.array(ref["Q"]),
        g1W=np.array(ref["g"]),
    )
    table = fit.detail.set_index("parameter")
    names = {
        "diff": "E[Y({})] - E[Y(mix)]",
        "RR": "E[Y({})] / E[Y(mix)]",
        "OR": "OR {} vs mix",
    }
    for key, r in ref["table"].items():
        kind, _, arm = key.partition(" ")
        row = table.loc[names[kind].format(arm) if kind in names else key]
        se = row["se_log"] if kind in ("RR", "OR") else row["se"]
        np.testing.assert_allclose(
            [row["estimate"], se], [r["psi"], r["se"]], rtol=1e-8
        )
    assert fit.model_info["reference"] == "mix"


# ------------------------------------------------------------------- ctmle

WEAK = pd.read_csv(FX / "ctmle_data.csv")
WEAK = WEAK[WEAK["rep"] == 0].reset_index(drop=True)
X = ["x1", "x2", "x3"]


def _ctmle(**options):
    options = {"penalty": "search", "fold_indices": WEAK["fold"], **options}
    return sp.ctmle(WEAK, "y", "a", X, **options)


@pytest.mark.parametrize("alpha", [0.995, 0.7])
@pytest.mark.parametrize("bound", [0.025, 0.2])
def test_ctmle_bounds(alpha, bound):
    """Both truncations bind (``gbound = 0.2``; ``alpha = 0.7`` on outcome
    predictions between 0.19 and 0.49 of the range)."""
    fit = _ctmle(
        Q=WEAK[["q0w", "q1w"]].to_numpy(),
        propensity_bounds=(bound, 1 - bound),
        q_bound=1 - alpha,
    )
    ref = R[f"ctmle_{alpha:g}_{bound:g}"]
    assert fit.model_info["candidate_order"] == ref["terms"][1:]
    # 1e-7: ctmle leaves its glm fits at R's default tolerance
    np.testing.assert_allclose(fit.detail["estimate"], ref["estimates"], rtol=1e-7)


def test_ctmle_fits_the_library_it_is_given():
    fit = _ctmle(
        outcome_library=[_WithoutX1()], propensity_bounds=(0.05, 0.95), n_folds=3
    )
    ref = R["ctmle_library"]
    assert fit.model_info["candidate_order"] == ref["terms"][1:]
    np.testing.assert_allclose(fit.detail["estimate"], ref["estimates"], rtol=1e-7)
    # a library of one has nothing to weigh: its folds do not matter
    again = _ctmle(
        outcome_library=[_WithoutX1()], propensity_bounds=(0.05, 0.95), n_folds=7
    )
    assert (again.estimate, again.se) == (fit.estimate, fit.se)


class _WithoutX1(LinearRegression):
    """E(Y | A, x2): a wrong outcome model, which leaves x1 to the propensity."""

    def fit(self, X, y, sample_weight=None):
        return super().fit(np.asarray(X)[:, [0, 2]], y, sample_weight)

    def predict(self, X):
        return super().predict(np.asarray(X)[:, [0, 2]])


def test_ctmle_bootstrap_reruns_the_procedure():
    """ctmle has no bootstrap: the same loop, written out."""
    kw = dict(outcome_library=OLS, cv_folds=3, fold_indices=None, penalty="none")
    fit = _ctmle(se_method="bootstrap", n_boot=20, **kw)
    kw.pop("fold_indices")
    rng, draws = np.random.default_rng(42), []
    for b in range(20):
        sample = WEAK.iloc[rng.integers(0, len(WEAK), len(WEAK))]
        draws.append(sp.ctmle(sample, "y", "a", X, random_state=43 + b, **kw).estimate)
    np.testing.assert_allclose(fit.se, np.std(draws, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(fit.ci, np.quantile(draws, [0.025, 0.975]), rtol=1e-12)
    same = _ctmle(vce="bootstrap", n_boot=20, fold_indices=None, **kw)
    assert (same.se, same.ci) == (fit.se, fit.ci)
    a, b = _ctmle(**kw), _ctmle(vce="robust", **kw)
    assert (a.estimate, a.se, a.ci) == (b.estimate, b.se, b.ci)


# ---------------------------------------------------------------- hal_tmle

HAL = pd.read_csv(FX / "hal_tmle_data.csv")
HAL["b"] = (HAL["y"] > HAL["y"].median()) * 1


def _hal(y, estimand, **options):
    kw = dict(lambda_outcome=0.002, max_anchors_per_col=len(HAL), **options)
    return sp.hal_tmle(HAL, y, "d", ["x1", "x2", "x3"], estimand=estimand, **kw)


@pytest.mark.parametrize("y", ["y", "b"])
@pytest.mark.parametrize(
    "cost, bound", [(0.3, 0.025), (0.3, 0.3), (4, 0.025), (4, 0.3)]
)
def test_hal_cost_bounds_and_ratios(cost, bound, y):
    ref = R[f"hal_{cost:g}_{bound:g}_{y}"]
    fit = _hal(
        y,
        "EY1",
        C_propensity=cost,
        propensity_bounds=(bound, 1 - bound),
        se_method="influence",
    )
    table = fit.detail.set_index("parameter")
    for name in set(ref) - {"q_range"}:
        r, row = ref[name], table.loc[name]
        se = row["se_log"] if name in ("RR", "OR") else row["se"]
        # inherited from glmnet's early stop (test_hal_tmle_R_parity.py)
        np.testing.assert_allclose(
            [row["estimate"], se], [r["psi"], r["se"]], rtol=1e-6
        )
    if y == "b":
        for name in ("RR", "OR"):
            one = _hal(y, name, C_propensity=cost, propensity_bounds=(bound, 1 - bound))
            assert (one.estimate, one.se) == (
                table.loc[name, "estimate"],
                table.loc[name, "se"],
            )


@pytest.mark.parametrize("estimand", ["ATT", "ATC"])
def test_hal_effect_on_the_treated_is_tmle_on_the_hal_fits(estimand):
    """sp.tmle's effects among the treated are compared with R in
    test_tmle_parameters_R_parity.py; hal_tmle hands its fits to them."""
    from statspai.tmle.hal_tmle import HALClassifier, HALRegressor

    n = len(HAL)
    kw = dict(max_anchors_per_col=n, random_state=42)
    Y, A = HAL["y"].to_numpy(), HAL["d"].to_numpy(float)
    V = HAL[["x1", "x2", "x3"]].to_numpy()
    low, span = Y.min(), Y.max() - Y.min() + 1e-10
    q = HALRegressor(lambda_=0.002, **kw).fit(np.column_stack([A, V]), (Y - low) / span)
    Q = [
        q.predict(np.column_stack([np.full(n, a), V])) * span + low for a in (0.0, 1.0)
    ]
    g = HALClassifier(C=1.0, **kw).fit(V, A).predict_proba(V)[:, 1]
    want = sp.tmle(
        HAL,
        "y",
        "d",
        ["x1", "x2", "x3"],
        Q=np.column_stack(Q),
        g1W=g,
        estimand=estimand,
        propensity_bounds=(0.025, 0.975),
    )
    got = _hal("y", estimand, n_folds=3, C_propensity=1.0)
    np.testing.assert_allclose(
        [got.estimate, got.se], [want.estimate, want.se], rtol=1e-9
    )
    # a library of one has nothing to weigh: its folds do not matter
    assert got.estimate == _hal("y", estimand, n_folds=5, C_propensity=1.0).estimate


def test_hal_propensity_without_a_basis_function():
    """Under a strong penalty no basis function stays and the free constant
    gives every row the treated share. It used to stop."""
    from statspai.tmle.hal_tmle import HALClassifier

    X = HAL[["x1", "x2"]]
    for period in (2, 5):
        treated = (np.arange(len(HAL)) % period == 0).astype(float)
        g = HALClassifier(C=1e-4).fit(X, treated).predict_proba(X)[:, 1]
        np.testing.assert_allclose(g, treated.mean(), rtol=1e-12)


def test_hal_projection_is_refused():
    with pytest.raises(NotImplementedError, match="variant='delta'"):
        _hal("y", "ATE", variant="projection")


BOOT = json.loads((FX / "hal_bootstrap_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("y", ["y", "b"])
def test_hal_bootstrap(y):
    """hal9001 and tmle refitted on the same 20 resamples
    (``_generate_hal_bootstrap.R``)."""
    rng = np.random.default_rng(42)  # random_state: R got the rows we draw
    rows = pd.read_csv(FX / "hal_bootstrap_rows.csv", header=None).to_numpy()
    np.testing.assert_array_equal(
        rows, [rng.integers(0, len(HAL), len(HAL)) for _ in range(20)]
    )
    # EY1, not ATE: the table of all parameters, with tmle's two fluctuations
    fit = _hal(y, "EY1", C_propensity=1.0, se_method="bootstrap", n_boot=20)
    ref = BOOT[y]
    # 1e-6 is inherited from glmnet's early stop (test_hal_tmle_R_parity.py)
    draws = fit.model_info["bootstrap_estimates"]
    np.testing.assert_allclose(draws, ref["EY1"]["draws"], rtol=1e-6)
    table = fit.detail.set_index("parameter")
    for name, r in ref.items():
        got = table.loc[name, ["se", "ci_lower", "ci_upper"]].astype(float)
        np.testing.assert_allclose(got, [r["se"], *r["ci"]], rtol=1e-6)
    np.testing.assert_allclose(
        [fit.se, *fit.ci], [ref["EY1"]["se"], *ref["EY1"]["ci"]], rtol=1e-6
    )
