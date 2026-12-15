"""Known truth, double robustness and refusals of ``sp.dml_sequence``."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    IdentificationFailure,
    MethodIncompatibility,
)


def expit(z):
    return 1 / (1 + np.exp(-z))


def _panel(n, seed, case="right"):
    """Three periods; always against never treated is 3.75 (see below)."""
    rng = np.random.default_rng(seed)
    p = 0.4 if case == "treatment models wrong" else 0.0
    q = 0.4 if case == "outcome models wrong" else 0.0
    x0 = rng.normal(size=n)
    d1 = (rng.random(n) < expit(0.5 * x0 + p * x0**2)).astype(int)
    x1 = 0.4 * x0 + 0.5 * d1 + rng.normal(size=n)
    d2 = (rng.random(n) < expit(0.5 * x1 + 0.3 * d1 - 0.2 + p * x1**2)).astype(int)
    x2 = 0.3 * x1 + 0.4 * d2 + rng.normal(size=n)
    d3 = (rng.random(n) < expit(0.4 * x2)).astype(int)
    y = d1 + 0.8 * d2 + 0.5 * d3 + 0.4 * d1 * d2 + x0 + x1 + x2
    y = y + q * x2**2 + rng.normal(size=n)
    return pd.DataFrame(dict(y=y, d1=d1, d2=d2, d3=d3, x0=x0, x1=x1, x2=x2))


# direct 1 + .8 + .5 + .4, through x1 .5, through x2 .3 * .5 + .4
TRUTH = 3.75
D, X = ["d1", "d2", "d3"], [["x0"], ["x1"], ["x2"]]


@pytest.mark.parametrize(
    "case", ["right", "treatment models wrong", "outcome models wrong"]
)
def test_doubly_robust(case):
    df = _panel(60000, 1, case)
    r = sp.dml_sequence(df, "y", D, X, trim=0)
    # with the quadratic term the shift of E[x2] by .55 adds .4 * .55^2
    truth = TRUTH + (0.4 * 0.55**2 if case == "outcome models wrong" else 0.0)
    assert abs(r.estimate - truth) < 4 * r.se


def test_coverage():
    hit = 0
    for s in range(150):
        lo, hi = sp.dml_sequence(_panel(600, 900 + s), "y", D, X, trim=0).ci
        hit += lo < TRUTH < hi
    # 95% nominal; the Monte Carlo SE at 150 draws is 1.8 points
    assert 0.88 <= hit / 150 <= 0.99


def test_one_period_is_aipw():
    """With one period the score is the usual doubly robust one."""
    df = _panel(800, 3)
    r = sp.dml_sequence(df, "y", ["d1"], [["x0"]], normalize=False, trim=0)
    X0 = np.column_stack([np.ones(800), df["x0"]])
    import statsmodels.api as sm

    e = sm.Logit(df["d1"], X0).fit(disp=0, tol=1e-14).predict()
    psi = []
    for v, p in ((1, e), (0, 1 - e)):
        on = (df["d1"] == v).to_numpy()
        b = np.linalg.lstsq(X0[on], df["y"][on], rcond=None)[0]
        mu = X0 @ b
        psi.append(on / p * (df["y"] - mu) + mu)
    diff = psi[0] - psi[1]
    assert r.estimate == pytest.approx(diff.mean(), rel=1e-9)
    assert r.se == pytest.approx(diff.std(ddof=0) / np.sqrt(800), rel=1e-8)


def test_every_sequence_and_the_joint_covariance():
    df = _panel(4000, 5)
    seqs = [(1, 1, 1), (1, 1, 0), (1, 0, 0), (0, 0, 0)]
    r = sp.dml_sequence(df, "y", D, X, sequences=seqs)
    t = r.detail.set_index("effect")["estimate"]
    assert t["(1, 1, 0) vs (0, 0, 0)"] == pytest.approx(
        t["E[Y(1, 1, 0)]"] - t["E[Y(0, 0, 0)]"], rel=1e-12
    )
    V = r.model_info["vcov"]
    a, b = "E[Y(1, 1, 1)]", "E[Y(0, 0, 0)]"
    var = V.loc[a, a] + V.loc[b, b] - 2 * V.loc[a, b]
    assert r.se == pytest.approx(np.sqrt(var), rel=1e-10)
    # without the last treatment the effect is smaller by .5
    gap = t["E[Y(1, 1, 1)]"] - t["E[Y(1, 1, 0)]"]
    assert abs(gap - 0.5) < 0.3


def test_multivalued_treatment():
    rng = np.random.default_rng(8)
    n = 8000
    x = rng.normal(size=n)
    a = rng.integers(0, 3, n)
    z = 0.5 * x + 0.3 * a + rng.normal(size=n)
    b = np.where(rng.random(n) < expit(z), 2, rng.integers(0, 2, n))
    y = a + 0.5 * b + x + z + rng.normal(size=n)
    df = pd.DataFrame(dict(y=y, a=a, b=b, x=x, z=z))
    r = sp.dml_sequence(df, "y", ["a", "b"], [["x"], ["z"]], sequences=[(2, 2), (0, 0)])
    assert abs(r.estimate - (2 + 1 + 0.6)) < 4 * r.se


def test_learners_and_folds():
    from sklearn.linear_model import LinearRegression, LogisticRegression

    df = _panel(3000, 9)
    r = sp.dml_sequence(
        df,
        "y",
        D,
        X,
        outcome_learner=LinearRegression(),
        treat_learner=LogisticRegression(C=1e6),
        fold_indices=np.arange(3000) % 4,
    )
    p = sp.dml_sequence(df, "y", D, X)
    assert r.model_info["n_folds"] == 4
    assert abs(r.estimate - p.estimate) < 0.5 * p.se


def test_index_missing_weights_and_clusters():
    df = _panel(900, 10)
    df["w"] = 1 + np.arange(900) % 2
    df["g"] = np.arange(900)
    rep = df.loc[df.index.repeat(df["w"])].reset_index(drop=True)
    a = sp.dml_sequence(df, "y", D, X, weights="w", trim=0)
    b = sp.dml_sequence(rep, "y", D, X, trim=0)
    assert a.estimate == pytest.approx(b.estimate, rel=1e-8)
    plain = sp.dml_sequence(df, "y", D, X, trim=0)
    cl = sp.dml_sequence(df, "y", D, X, trim=0, cluster="g")
    assert cl.se == pytest.approx(plain.se * np.sqrt(900 / 899), rel=1e-10)
    shuffled = df.sample(frac=1, random_state=0)
    shuffled.loc[shuffled.index[3], "x1"] = np.nan
    c = sp.dml_sequence(shuffled, "y", D, X, trim=0)
    d = sp.dml_sequence(shuffled.dropna().reset_index(drop=True), "y", D, X, trim=0)
    assert c.estimate == pytest.approx(d.estimate, rel=1e-10)
    assert c.n_obs == 899


def test_trimming_warns_and_reports():
    df = _panel(1500, 11)
    with pytest.warns(AssumptionWarning, match="probability of following"):
        r = sp.dml_sequence(df, "y", D, X, trim=0.03)
    assert r.model_info["n_trimmed"] == 1500 - r.n_obs > 0


def test_refusals():
    df = _panel(300, 12)
    with pytest.raises(MethodIncompatibility, match="covariate lists"):
        sp.dml_sequence(df, "y", D, [["x0"], ["x1"]])
    with pytest.raises(MethodIncompatibility, match="two periods"):
        sp.dml_sequence(df, "y", D, [["x0"], ["x0", "x1"], ["x2"]])
    with pytest.raises(MethodIncompatibility, match="more than one role"):
        sp.dml_sequence(df, "y", D, [["x0"], ["d1"], ["x2"]])
    with pytest.raises(MethodIncompatibility, match="two different"):
        sp.dml_sequence(df, "y", D, X, sequences=[(1, 1, 1)])
    with pytest.raises(MethodIncompatibility, match="entries"):
        sp.dml_sequence(df, "y", D, X, sequences=[(1, 1), (0, 0)])
    with pytest.raises(IdentificationFailure, match="does not occur"):
        sp.dml_sequence(df, "y", D, X, sequences=[(2, 1, 1), (0, 0, 0)])
    twice = df.assign(x9=0.1 * df["x0"])
    with pytest.raises(MethodIncompatibility, match="rank deficient"):
        sp.dml_sequence(twice, "y", D, [["x0", "x9"], ["x1"], ["x2"]])
    # nobody switches in period 2
    stuck = df.assign(d2=df["d1"])
    with pytest.raises(IdentificationFailure, match="same treatment"):
        sp.dml_sequence(stuck, "y", D, X)


def test_text_covariates():
    df = _panel(900, 5)
    df["g"] = np.where(df["x1"] > 0, "up", "down")
    df["up"] = (df["x1"] > 0).astype(float)
    a = sp.dml_sequence(df, "y", D, [["x0"], ["g"], ["x2"]])
    b = sp.dml_sequence(df, "y", D, [["x0"], ["up"], ["x2"]])
    assert a.estimate == pytest.approx(b.estimate, rel=1e-8)
