"""``sp.tmle(estimand='TSM')``: several treatment levels."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

LIB = dict(
    outcome_library=[LinearRegression()], propensity_library=[LogisticRegression()]
)


def _df(n, seed, labels=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    u = np.column_stack([np.zeros(n), 0.5 * x[:, 0], 0.4 * x[:, 1] - 0.2])
    p = np.exp(u) / np.exp(u).sum(axis=1, keepdims=True)
    a = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    y = np.array([1.0, 1.5, 2.2])[a] + x[:, 0] + 0.5 * x[:, 1] + rng.normal(size=n)
    out = pd.DataFrame({"y": y, "a": a, "x1": x[:, 0], "x2": x[:, 1]})
    if labels:
        out["a"] = np.array(["low", "mid", "top"])[a]
    return out


def test_two_levels_are_the_per_arm_tmle():
    df = _df(600, 1).query("a < 2")
    a = sp.tmle(df, "y", "a", ["x1", "x2"], estimand="TSM", **LIB).detail
    b = sp.tmle(df, "y", "a", ["x1", "x2"], estimand="EY1", **LIB)
    b = b.detail.set_index("parameter")
    for row, name in ((0, "EY0"), (1, "EY1"), (2, "ATE")):
        assert a.loc[row, "estimate"] == pytest.approx(
            b.loc[name, "estimate"], rel=1e-9
        )
        assert a.loc[row, "se"] == pytest.approx(b.loc[name, "se"], rel=1e-9)


def test_truth_coverage_and_score_equations():
    truth = np.array([1.0, 1.5, 2.2, 0.5, 1.2])
    hit = np.zeros(5)
    for s in range(60):
        df = _df(500, 50 + s)
        e = np.exp(
            np.column_stack([np.zeros(500), 0.5 * df["x1"], 0.4 * df["x2"] - 0.2])
        )
        X = np.column_stack([np.ones(500), df["x1"], df["x2"]])
        dum = np.column_stack([df["a"] == 1, df["a"] == 2]).astype(float)
        b = np.linalg.lstsq(np.column_stack([X, dum]), df["y"], rcond=None)[0]
        Q = np.column_stack([X @ b[:3], X @ b[:3] + b[3], X @ b[:3] + b[4]])
        r = sp.tmle(
            df,
            "y",
            "a",
            ["x1", "x2"],
            estimand="TSM",
            Q=Q,
            g1W=e / e.sum(axis=1, keepdims=True),
        )
        t = r.detail.iloc[:5]
        hit += (t["ci_lower"] < truth) & (truth < t["ci_upper"])
        ic = r.model_info["influence_functions"].to_numpy()
        assert np.abs(ic.mean(axis=0)).max() < 1e-9
    # 95% nominal, Monte Carlo SE 2.8 points
    assert (hit / 60 >= 0.86).all()


def test_labels_reference_and_joint_test():
    df = _df(1500, 3, labels=True)
    r = sp.tmle(df, "y", "a", ["x1", "x2"], estimand="TSM", reference="top", **LIB)
    t = r.detail.set_index("parameter")["estimate"]
    assert t["E[Y(low)] - E[Y(top)]"] == pytest.approx(
        t["E[Y(low)]"] - t["E[Y(top)]"], rel=1e-12
    )
    assert "E[Y(mid)] / E[Y(top)]" not in t.index  # y takes negative values
    j = r.model_info["joint_test"]
    assert j["df"] == 2 and j["pvalue"] < 1e-10
    # the Wald statistic does not depend on the reference level
    s = sp.tmle(df, "y", "a", ["x1", "x2"], estimand="TSM", **LIB)
    assert s.model_info["joint_test"]["chi2"] == pytest.approx(j["chi2"], rel=1e-8)


def test_weights_clusters_and_cross_fitting():
    df = _df(900, 4)
    df["w"] = 1.0 + np.arange(900) % 2
    df["g"] = np.arange(900)
    base = sp.tmle(df, "y", "a", ["x1", "x2"], estimand="TSM", **LIB)
    cl = sp.tmle(df, "y", "a", ["x1", "x2"], estimand="TSM", cluster="g", **LIB)
    assert cl.se == pytest.approx(base.se, rel=1e-10)
    one = sp.tmle(
        df.assign(w=3.0), "y", "a", ["x1", "x2"], estimand="TSM", weights="w", **LIB
    )
    assert one.estimate == pytest.approx(base.estimate, rel=1e-8)
    cv = sp.tmle(
        df,
        "y",
        "a",
        ["x1", "x2"],
        estimand="TSM",
        fold_indices=np.arange(900) % 3,
        **LIB,
    )
    assert cv.model_info["n_cv_folds"] == 3
    assert abs(cv.estimate - base.estimate) < 0.5 * base.se


def test_refusals():
    df = _df(300, 5)
    X = ["x1", "x2"]
    with pytest.raises(MethodIncompatibility, match="reference"):
        sp.tmle(df, "y", "a", X, estimand="TSM", reference=7, **LIB)
    with pytest.raises(MethodIncompatibility, match="base level"):
        sp.tmle(df.query("a<2"), "y", "a", X, reference=0, **LIB)
    with pytest.raises(MethodIncompatibility, match="shape"):
        sp.tmle(df, "y", "a", X, estimand="TSM", Q=np.zeros((300, 2)), **LIB)
    with pytest.raises(MethodIncompatibility, match="takes 300 values"):
        sp.tmle(df, "y", "x1", ["x2"], estimand="TSM", **LIB)
    with pytest.raises(MethodIncompatibility, match="do not apply"):
        sp.tmle(df, "y", "a", X, estimand="TSM", se_method="bootstrap", **LIB)
    rare = df.assign(a=np.where(np.arange(300) < 3, 9, df["a"]))
    with pytest.raises(DataInsufficient, match="only 3 rows"):
        sp.tmle(rare, "y", "a", X, estimand="TSM", **LIB)
    # the two-level estimands still refuse a three-level treatment
    with pytest.raises(MethodIncompatibility):
        sp.tmle(df, "y", "a", X, **LIB)
