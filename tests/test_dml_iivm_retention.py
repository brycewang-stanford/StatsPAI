"""``sp.dml(model='iivm', store_oof=True)``: the retained table rebuilds the
estimate, the standard error and the cross-fitted predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import statspai as sp


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=(n, 2))
    z = rng.binomial(1, 1 / (1 + np.exp(-0.5 * x[:, 0])))
    d = rng.binomial(1, 1 / (1 + np.exp(-(1.5 * z - 0.7 + 0.4 * x[:, 1]))))
    y = 1.0 * d + x @ [1.0, -0.5] + rng.normal(size=n)
    out = pd.DataFrame({"y": y, "d": d, "z": z, "x1": x[:, 0], "x2": x[:, 1]})
    out["w"] = rng.uniform(0.5, 2, size=n)
    out["g"] = np.arange(n) // 5
    return out.set_index(np.arange(n) + 1000)


KW = dict(
    y="y",
    treat="d",
    covariates=["x1", "x2"],
    instrument="z",
    model="iivm",
    ml_g=LinearRegression(),
    ml_m=LogisticRegression(),
    ml_r=LogisticRegression(),
    n_folds=4,
    random_state=3,
    store_oof=True,
)


def test_table_rebuilds_estimate_and_error(df):
    res = sp.dml(df, **KW)
    t = res.get_residuals()
    assert len(t) == 400 and (t["rep"] == 0).all()
    assert t.psi_y.mean() / t.psi_d.mean() == pytest.approx(res.estimate, rel=1e-12)
    assert t.psi.sum() == pytest.approx(0, abs=1e-9)
    se = np.sqrt(np.mean(t.psi**2) / 400) / t.psi_d.mean()
    assert se == pytest.approx(res.se, rel=1e-12)
    # the scores from their definition
    for v, hat in (("y", "g"), ("d", "r")):
        by_hand = (
            t[f"{hat}1_hat"]
            - t[f"{hat}0_hat"]
            + t.z * (t[v] - t[f"{hat}1_hat"]) / t.m_hat
            - (1 - t.z) * (t[v] - t[f"{hat}0_hat"]) / (1 - t.m_hat)
        )
        assert t[f"psi_{v}"].to_numpy() == pytest.approx(by_hand.to_numpy(), rel=1e-12)


def test_predictions_are_refits_on_the_other_folds(df):
    t = sp.dml(df, **KW).get_residuals()
    X = df[["x1", "x2"]].to_numpy()
    for k in range(4):
        test = (t.fold_id == k).to_numpy()
        for z in (0, 1):
            arm = ~test & (df.z == z).to_numpy()
            g = LinearRegression().fit(X[arm], df.y[arm]).predict(X[test])
            r = LogisticRegression().fit(X[arm], df.d[arm]).predict_proba(X[test])
            assert t[f"g{z}_hat"][test].to_numpy() == pytest.approx(g, rel=1e-9)
            assert t[f"r{z}_hat"][test].to_numpy() == pytest.approx(r[:, 1], rel=1e-9)
        m = LogisticRegression().fit(X[~test], df.z[~test]).predict_proba(X[test])
        assert t.m_hat_raw[test].to_numpy() == pytest.approx(m[:, 1], rel=1e-9)
    own = np.where(t.z == 1, t.g1_hat, t.g0_hat)
    assert t.y_resid.to_numpy() == pytest.approx(t.y.to_numpy() - own, abs=1e-12)


def test_repetitions_weights_clusters_and_row_ids(df):
    res = sp.dml(df, n_rep=2, **KW)
    t = res.get_residuals()
    assert t["rep"].value_counts().to_dict() == {0: 400, 1: 400}
    each = [b.psi_y.mean() / b.psi_d.mean() for _, b in t.groupby("rep")]
    assert np.median(each) == pytest.approx(res.estimate, rel=1e-12)
    pd.testing.assert_frame_equal(
        res.get_residuals(rep=1), t[t["rep"] == 1].reset_index(drop=True)
    )
    res = sp.dml(df, sample_weight="w", **KW)
    t = res.get_residuals()
    ratio = np.average(t.psi_y, weights=df.w) / np.average(t.psi_d, weights=df.w)
    assert ratio == pytest.approx(res.estimate, rel=1e-12)
    t = sp.dml(df, cluster="g", **KW).get_residuals()
    assert (t.fold_id.groupby(df.g.to_numpy()).nunique() == 1).all()
    holes = df.copy()
    holes.loc[1003, "x1"] = np.nan
    t = sp.dml(holes, **KW).get_residuals()
    assert len(t) == 399 and 3 not in set(t.input_position)


def test_trimming_shows_in_m_hat_and_get_oof_points_to_the_table(df):
    res = sp.dml(df, trimming_threshold=0.4, **KW)
    t = res.get_residuals()
    assert t.m_hat.to_numpy() == pytest.approx(np.clip(t.m_hat_raw, 0.4, 0.6))
    assert (t.m_hat != t.m_hat_raw).any()
    with pytest.raises(ValueError, match="get_residuals"):
        res.get_oof()
    plain = sp.dml(df, **{**KW, "store_oof": False})
    assert plain.estimate == sp.dml(df, **KW).estimate
