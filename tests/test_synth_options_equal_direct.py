"""The sensitivity functions of synthetic control refit the estimate they
check: every predictor and penalty option gives what ``sp.synth`` gives on the
data in question. The transformed-outcome and penalised variants equal
``sp.synth`` on the transformed data and the quadratic program they state.

``sp.synth`` itself is compared with R ``Synth`` / ``scpi`` and Stata
``synth`` in ``tests/reference_parity``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
J, T, START = 9, 16, 11
W = dict(outcome="y", unit="u", time="t", treated_unit="u0", treatment_time=START)
X = ["x1", "x2", "x3"]
OPTIONS = {
    "penalty": dict(penalization=0.5),
    "equal": dict(covariates=X, v_method="equal"),
    "regression": dict(covariates=X, v_method="regression"),
    "raw scale": dict(covariates=X, v_method="equal", standardize_predictors=False),
    "nested": dict(covariates=X, v_method="nested"),
    "special": dict(
        covariates=["x1"],
        v_method="equal",
        special_predictors=[("y", [2, 3], "mean"), ("y", [6], "mean")],
    ),
}


@pytest.fixture(scope="module")
def d():
    rng = np.random.default_rng(6)
    f = np.cumsum(rng.normal(size=(T, 2)), 0)
    lam = rng.uniform(0, 1, (J, 2))
    y = 10 + f @ lam.T + rng.normal(0, 0.3, (T, J))
    y[START:, 0] += 2
    out = pd.DataFrame(
        {
            "u": np.repeat([f"u{j}" for j in range(J)], T),
            "t": np.tile(np.arange(T), J),
            "y": y.T.ravel(),
        }
    )
    level = np.c_[lam, rng.uniform(0, 1, J)] * [1, 5, 0.2]
    # above the donors in one predictor, so that V matters
    level[0] = [1.1 * level[1:, 0].max(), level[1:, 1].mean(), level[1:, 2].mean()]
    for k, name in enumerate(X):
        out[name] = np.repeat(level[:, k], T)
    out["y2"] = 3 * out.y + rng.normal(0, 1, J * T)
    return out


def _att(data, **options):
    return sp.synth(data, **{**W, **options}, placebo=False).estimate


def test_the_options_matter(d):
    assert len({round(_att(d, **o), 6) for o in OPTIONS.values()}) == len(OPTIONS)


@pytest.mark.parametrize("name", OPTIONS)
def test_sensitivity_functions_refit_with_the_options(d, name):
    o = OPTIONS[name]
    loo = sp.synth_loo(d, **W, **o).set_index("dropped_unit")["att"]
    for u in ("u1", "u5"):
        assert loo[u] == pytest.approx(_att(d[d.u != u], **o), rel=1e-10)
    times = sp.synth_time_placebo(d, **W, **o).set_index("placebo_time")["att"]
    direct = _att(d[d.t < START], treatment_time=8, **o)
    assert times[8] == pytest.approx(direct, rel=1e-10)
    pools = sp.synth_donor_sensitivity(d, **W, k=5, n_samples=2, seed=0, **o)
    for row in pools.itertuples():
        sample = d[d.u.isin(["u0", *row.donors_used.split(",")])]
        assert row.att == pytest.approx(_att(sample, **o), rel=1e-10)
    kept = sp.synth_rmspe_filter(d, **W, thresholds=[1e6], **o).iloc[0]
    fit = sp.synth(d, **W, **o)
    pre = fit.model_info["pre_treatment_rmse"]  # rounded to six digits
    assert kept["treated_pre_rmspe"] == pytest.approx(pre, abs=1e-6)


@pytest.mark.parametrize("penalization", [0.0, 0.5])
@pytest.mark.parametrize("variant", ["demeaned", "detrended"])
def test_transformed_outcomes(d, variant, penalization):
    z = d.copy()
    for u, g in d.groupby("u"):
        pre = g[g.t < START]
        b = np.polyfit(pre.t, pre.y, 0 if variant == "demeaned" else 1)
        z.loc[g.index, "y"] = g.y - np.polyval(b, g.t)
    o = dict(variant=variant, penalization=penalization)
    fit = sp.demeaned_synth(d, **W, **o, placebo=False)
    want = _att(z, penalization=penalization)
    assert fit.estimate == pytest.approx(want, rel=1e-7)


def _wide(d, y="y"):
    w = d.pivot(index="t", columns="u", values=y)
    return w["u0"].to_numpy(), w.drop(columns="u0").to_numpy()


@pytest.mark.parametrize("l2", [0.0, 0.7])
@pytest.mark.parametrize("intercept", [True, False])
def test_ridge_weights_in_closed_form(d, l2, intercept):
    y, D = _wide(d)
    keep = ["u0", "u1", "u2", "u3"]  # fewer donors than periods: l2=0 is defined
    y, D = _wide(d[d.u.isin(keep)])
    o = dict(variant="elastic_net", l2_penalty=l2, intercept=intercept)
    fit = sp.robust_synth(d[d.u.isin(keep)], **W, **o, placebo=False)
    m = D[:START].mean(0) * intercept
    c = y[:START].mean() * intercept
    A = D[:START] - m
    w = np.linalg.solve(A.T @ A + l2 * np.eye(3), A.T @ (y[:START] - c))
    want = (y - c - (D - m) @ w)[START:].mean()
    assert fit.estimate == pytest.approx(want, rel=1e-7)


def test_simplex_with_a_ridge(d):
    y, D = _wide(d)
    a, A = y[:START], D[:START]
    o = dict(variant="penalized", l2_penalty=2.0)
    fit = sp.robust_synth(d, **W, **o, placebo=False)
    H = A.T @ A + 2.0 * np.eye(J - 1)
    opt = minimize(
        lambda w: w @ H @ w - 2 * w @ A.T @ a,
        np.full(J - 1, 1 / (J - 1)),
        jac=lambda w: 2 * (H @ w - A.T @ a),
        bounds=[(0, None)] * (J - 1),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options=dict(ftol=1e-15, maxiter=2000),
    )
    assert fit.estimate == pytest.approx((y - D @ opt.x)[START:].mean(), rel=1e-6)


@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("penalization", [0.0, 0.5])
def test_concatenated_outcomes_are_one_long_series(d, standardize, penalization):
    names = ["y", "y2"]
    fit = sp.multi_outcome_synth(
        d,
        names,
        "u",
        "t",
        "u0",
        START,
        standardize=standardize,
        penalization=penalization,
        placebo=False,
    )
    parts = []
    for k, name in enumerate(names):
        pre = d[d.t < START]
        by_unit = pre.pivot(index="t", columns="u", values=name).drop(columns="u0")
        scale = by_unit.to_numpy().std() if standardize else 1.0
        parts.append(
            pre.assign(y=pre[name] / scale, t=pre.t + k * START)[["u", "t", "y"]]
        )
    last = d[d.t == START].assign(t=2 * START)[["u", "t", "y"]]
    one = pd.concat([*parts, last])
    ref = sp.synth(
        one,
        **{**W, "treatment_time": 2 * START},
        penalization=penalization,
        placebo=False,
    )
    want = ref.model_info["weights"]
    want = want if isinstance(want, dict) else dict(want.to_numpy())
    got = fit.model_info["weights"]
    for u in got:
        assert got[u] == pytest.approx(want.get(u, 0.0), abs=1e-6)


def test_an_option_no_refit_accepts_is_refused(d):
    """It used to return an empty table with a warning."""
    for f in (sp.synth_loo, sp.synth_time_placebo, sp.synth_donor_sensitivity):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="v_method"):
            f(d, **W, covariates=X, v_method="mean")
