"""``sp.qte(parity='stata')`` and ``sp.dist_iv(method='aai')`` against Stata
``ivqte`` 2.1.15, same CSV bytes."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.qte._core import logit_propensity
from statspai.qte._firpo import firpo_weights

FIX = Path(__file__).parent / "_fixtures"
pytestmark = pytest.mark.filterwarnings("ignore:sp.qte")


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "ivqte_weights.csv")


@pytest.fixture(scope="module")
def stata():
    return pd.read_csv(FIX / "ivqte_weights_Stata.csv")


@pytest.mark.parametrize("trim", [0.0, 0.001, 0.05, 0.1])
def test_firpo_quantiles_with_the_weight_shift(data, stata, trim):
    spec = stata[stata["spec"] == "firpo" + f"{trim:g}".replace("0.", ".")]
    want = spec[spec["term"] == "dd"]
    res = sp.qte(
        data,
        "y",
        "dd",
        want["tau"].tolist(),
        controls=["x", "b"],
        trim=trim,
        parity="stata",
        se="analytic",
    )
    # data are rounded to 1e-4, so equal order statistics agree to rounding
    np.testing.assert_allclose(res.effects, want["value"], atol=1e-9)
    # ivqte saves its weights as float
    p = logit_propensity(data[["x", "b"]].to_numpy(), data["dd"].to_numpy())
    keep = (p >= trim) & (p <= 1 - trim)
    w1, w0 = firpo_weights(data["dd"].to_numpy()[keep], p[keep], "qte", equalize=True)
    total = spec.set_index("term")["value"]
    assert w1.sum() == pytest.approx(total["sum1"], rel=1e-6)
    assert w0.sum() == pytest.approx(total["sum0"], rel=1e-6)
    assert w1.sum() == pytest.approx(w0.sum(), rel=1e-12)


def test_the_shift_matters_here(data, stata):
    """Unshifted weights miss three of the five order statistics at trim .001."""
    want = stata[(stata["spec"] == "firpo.001") & (stata["term"] == "dd")]["value"]
    kw = dict(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9], controls=["x", "b"])
    plain = sp.qte(data, "y", "dd", trim_method="drop", se="analytic", **kw)
    assert (np.abs(plain.effects - want.to_numpy()) > 1e-3).sum() >= 3


@pytest.mark.parametrize("trim", [0.001, 0.25])
def test_aai_coefficients(data, stata, trim):
    spec = stata[stata["spec"] == "aai" + f"{trim:g}".replace("0.", ".")]
    res = sp.dist_iv(
        data, "y", "d", "z", ["x", "b"], [0.25, 0.5, 0.75], method="aai", trim=trim
    )
    got = res.coefficients.set_index(["quantile", "term"])["estimate"]
    n = 0
    for _, row in spec.iterrows():
        if row["term"] == "compliers":
            # ivqte rounds the share to three decimals
            assert round(res.complier_share, 3) == pytest.approx(
                row["value"], abs=1e-12
            )
            continue
        # quantile regression at a vertex: the solution of a linear system in
        # four observations, whatever the rounding of the weights
        assert got[(row["tau"], row["term"])] == pytest.approx(row["value"], rel=1e-9)
        n += 1
    assert n == 12
    assert (res.model_info["n_trimmed"] > 0) == (trim == 0.25)


def test_aai_standard_errors_are_not_those_of_ivqte(data, stata):
    """ivqte uses the variance of a weight step without functional form, while
    both programs compute a linear one. Ours agrees with the bootstrap;
    ``se='ivqte'`` gives Stata's (next test)."""
    spec = stata[(stata["spec"] == "aai.001") & (stata["tau"] == 0.5)]
    theirs = spec.set_index("term")["se"]
    kw = dict(covariates=["x", "b"], quantiles=[0.5], method="aai")
    ours = sp.dist_iv(data, "y", "d", "z", **kw)
    boot = sp.dist_iv(data, "y", "d", "z", se="bootstrap", n_boot=200, seed=3, **kw)
    ours = ours.coefficients.set_index("term")["se"]
    boot = boot.coefficients.set_index("term")["se"]
    for term in ("d", "x", "b", "_cons"):
        # 200 draws: standard error of a bootstrap SE is 5 percent
        assert ours[term] == pytest.approx(boot[term], rel=0.2)
    assert theirs["x"] > 1.7 * ours["x"]


@pytest.mark.parametrize("trim", [0.001, 0.25])
@pytest.mark.parametrize("tau", [0.25, 0.5, 0.75])
def test_aai_standard_errors_of_ivqte(data, stata, monkeypatch, tau, trim):
    """``se='ivqte'``. The fit passes through four observations. ivqte's score
    counts such a residual as negative when rounding leaves it below zero; we
    count none. One of the 16 assignments gives all four of its numbers."""
    from statspai.qte import _aai

    calls = []
    original = _aai.ivqte_covariances

    def spy(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(_aai, "ivqte_covariances", spy)
    res = sp.dist_iv(
        data, "y", "d", "z", ["x", "b"], [tau], method="aai", trim=trim, se="ivqte"
    )
    spec = stata[
        (stata["spec"] == "aai" + f"{trim:g}".replace("0.", "."))
        & (stata["tau"] == tau)
        & (stata["term"] != "compliers")
    ].set_index("term")
    want = spec["se"].to_numpy()
    assert len(want) == 4
    got = res.coefficients.set_index("term").loc[spec.index, "se"].to_numpy()
    np.testing.assert_allclose(got, want, rtol=0.03)

    y, *rest = calls[0]
    coef = rest[7][0]
    zero = np.flatnonzero(np.abs(y - rest[2] @ coef) < 1e-9)
    assert len(zero) == 4
    order = [list(res.coefficients["term"]).index(t) for t in spec.index]
    gaps = []
    for side in itertools.product([0.0, 1.0], repeat=4):
        moved = y.copy()
        moved[zero] -= 1e-7 * np.array(side)
        V = original(moved, *rest)[0]
        gaps.append(np.abs(np.sqrt(np.diag(V))[order] / want - 1).max())
    assert min(gaps) < 3e-7


def test_ivqte_standard_errors_need_the_aai_estimator(data):
    with pytest.raises(sp.MethodIncompatibility):
        sp.dist_iv(data, "y", "d", "z", ["x", "b"], [0.5], se="ivqte")
