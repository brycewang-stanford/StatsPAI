"""Stacking and rigorous-Lasso functions against Stata.

Their other reference is R. Generator:
``_fixtures/_generate_side_s2_ml_Stata.do`` -- ``pystacked`` and ``ddml`` with
supplied folds, ``pdslasso`` / ``rlasso`` / ``rlassologit``, ``dslogit``.

The learners, the folds and hence the cross-validated predictions are the same
to rounding. The stacking weights are not: pystacked and ddml solve the
quadratic programme of ``nnls1`` with a general-purpose optimiser that stops
within 1e-5 of the minimum, ours is the exact solution (it equals R's quadprog
to 1e-10, tests/reference_parity/test_ml_causal_dml_parity.py). So the tests
hold Stata's weights to the optimality gap, and then compare every later
number at Stata's weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s2_ml_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=["."],
)["value"].astype(float)


def ref(key):
    if key in S.index:
        return float(S[key])
    k = [i for i in S.index if i.startswith(f"{key}[")]
    assert k, key
    return S[k].to_numpy()


def close(ours, want, rtol=1e-9, atol=0.0):
    ours = np.asarray(ours, float).ravel()
    np.testing.assert_allclose(ours, np.ravel(want), rtol=rtol, atol=atol)


def near_optimal(y, preds, ours, theirs, tol=1e-6):
    """Both weight vectors are feasible, and ours has the smaller loss."""

    def loss(w):
        return float(np.mean((y - preds @ w) ** 2))

    for w in (ours, theirs):
        assert abs(w.sum() - 1) < 1e-9 and w.min() > -1e-12
    gap = loss(theirs) / loss(ours) - 1
    assert -1e-12 < gap < tol


def _first(k):
    return FunctionTransformer(lambda Z: np.asarray(Z)[:, :k])


SL = pd.read_csv(FIX / "super_learner_data.csv")
X4 = SL[["x1", "x2", "x3", "x4"]].to_numpy()


def test_super_learner_pystacked():
    """Weights on the simplex by cross-validated least squares (nnls1)."""
    library = [
        LinearRegression(),
        make_pipeline(_first(1), LinearRegression()),
        make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()),
    ]
    sl = sp.super_learner(
        X4, SL["y"].to_numpy(), library=library, fold_indices=SL["fold_reg"].to_numpy()
    )
    close(sl.cv_preds_[:25], ref("sl.reg.cv"))
    y, w = SL["y"].to_numpy(), ref("sl.reg.w")
    near_optimal(y, sl.cv_preds_, sl.weights_, w)
    base = np.column_stack([m.fit(X4, y).predict(X4[:25]) for m in library])
    close(sl.predict(X4[:25]), base @ sl.weights_)
    close(base @ w, ref("sl.reg.pred"), rtol=1e-7)  # stored in float


def test_super_learner_pystacked_classification():
    """Unpenalised logits at scikit-learn's default tolerance, as pystacked."""
    logit = dict(C=np.inf)
    library = [
        LogisticRegression(**logit),
        make_pipeline(_first(1), LogisticRegression(**logit)),
    ]
    y, w = SL["yb"].to_numpy(), ref("sl.clf.w")
    sl = sp.super_learner(
        X4,
        y,
        library=library,
        task="classification",
        fold_indices=SL["fold_clf"].to_numpy(),
    )
    close(sl.cv_preds_[:25], ref("sl.clf.cv"))
    near_optimal(y, sl.cv_preds_, sl.weights_, w)
    base = [m.fit(X4, y).predict_proba(X4[:25])[:, 1] for m in library]
    base = np.column_stack(base)
    close(sl.predict(X4[:25]), base @ sl.weights_)
    close(base @ w, ref("sl.clf.pred"), rtol=1e-7)  # stored in float


def test_dml_model_averaging_ddml():
    """ddml partial, shortstack: weights, coefficient and robust SE."""
    df = pd.read_csv(FIX / "ml_causal_panel.csv")
    for c in ("x1", "x2", "x3"):
        df[c + "sq"] = df[c] ** 2

    def ols(k):
        return make_pipeline(_first(k), LinearRegression())

    fit = sp.dml_model_averaging(
        df,
        y="y",
        treat="d",
        covariates=["x1", "x2", "x3", "x1sq", "x2sq", "x3sq"],
        candidates=[
            (ols(3), ols(3), "lin"),
            (ols(1), ols(1), "x1"),
            (ols(6), ols(6), "quad"),
        ],
        fold_indices="fold",
    )
    wg = np.array(list(fit.model_info["weights_g"].values()))
    wm = np.array(list(fit.model_info["weights_m"].values()))
    cov = ["x1", "x2", "x3", "x1sq", "x2sq", "x3sq"]

    def cross_fit(v):
        out = np.empty((len(df), 3))
        for k in df["fold"].unique():
            out_of, inside = df["fold"] == k, df["fold"] != k
            for j, p in enumerate((3, 1, 6)):
                m = LinearRegression().fit(df.loc[inside, cov[:p]], df.loc[inside, v])
                out[out_of, j] = m.predict(df.loc[out_of, cov[:p]])
        return out

    Py, Pd = cross_fit("y"), cross_fit("d")
    y, d = df["y"].to_numpy(), df["d"].to_numpy()
    near_optimal(y, Py, wg, ref("ma.wy"))
    near_optimal(d, Pd, wm, ref("ma.wd"))

    # ours: residual on residual without a constant, divisor n
    def plr(yr, dr):
        b = (yr @ dr) / (dr @ dr)
        return [b, np.sqrt(np.sum(((yr - b * dr) * dr) ** 2)) / (dr @ dr)]

    close([fit.estimate, fit.se], plr(y - Py @ wg, d - Pd @ wm))
    yr, dr = y - Py @ ref("ma.wy"), d - Pd @ ref("ma.wd")
    close(plr(yr, dr), [ref("ma.b0"), ref("ma.se0")])
    # ddml: a constant in the last regression, HC1
    last = sp.regress("yr ~ dr", pd.DataFrame({"yr": yr, "dr": dr}), vce="hc1")
    close([last.params["dr"], last.std_errors["dr"]], [ref("ma.b"), ref("ma.se")])
    # the weights move the estimate by 4e-6 of its value
    close(fit.estimate, ref("ma.b0"), rtol=1e-5)


FE = pd.read_csv(FIX / "rlasso_fe_panel.csv")


@pytest.mark.parametrize("vce", ["robust", "cluster"])
@pytest.mark.parametrize(
    "method, key", [("double selection", "pds"), ("partialling out", "plasso")]
)
def test_rlasso_effects_pdslasso(vce, method, key):
    """Four targets on a panel with fixed effects, each penalised out in turn."""
    names = ["d"] + [f"x{j}" for j in range(1, 31)]
    targets = ["d", "x1", "x2", "x5"]
    kw = {"robust": True} if vce == "robust" else {"cluster": "id"}
    r = sp.rlasso_effects(
        names,
        "y",
        index=[names.index(t) for t in targets],
        method=method,
        data=FE,
        absorb="id",
        **kw,
    )
    tag = "fe" if vce == "robust" else "fecl"
    for t in targets:
        close(r[t].alpha, ref(f"{tag}.{t}.{key}.b"))
        close(r[t].se ** 2, ref(f"{tag}.{t}.{key}.V"))


def test_rlassologit_effect_lassopack():
    """The three steps of the estimator with rlassologit, rlasso and logit."""
    df = pd.read_csv(FIX / "hdm_rlassologit_effect_data.csv")
    X = [f"x{j}" for j in range(1, 31)]
    r = sp.rlassologit_effect(X, "y", "d", data=df)
    assert r.n_selected == ref("lg.nsel")
    close([r.alpha, r.se], [ref("lg.b"), ref("lg.se")], rtol=1e-7)
    # dslogit keeps three of the four controls (its own plug-in penalties);
    # its coefficient is the logit on those three
    close(ref("lg.ds_b"), ref("lg.ds_logit"), rtol=1e-7)
    assert abs(r.alpha - ref("lg.ds_b")) < 0.01 * r.se
