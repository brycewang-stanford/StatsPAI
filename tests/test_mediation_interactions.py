"""Covariate interactions in ``sp.mediate``, ``sp.four_way_decomposition``
and ``sp.mediate_paths``, and the options of ``sp.mediate_interventional``.

The comparison with Stata ``cmed`` is in
``reference_parity/test_mediation_cmed_parity.py``; here: identities with
stratified fits, the two spellings, known truth and refusals.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIError

BOTH = dict(treat_by_covariates=True, mediator_by_covariates=True)


def _df(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    z = rng.normal(size=n)
    d = (rng.random(n) < 0.4 + 0.2 * x).astype(int)
    m = 0.5 * d + 0.4 * x + 0.6 * d * x + 0.2 * z + rng.normal(size=n)
    mb = (rng.random(n) < 0.2 + 0.3 * d + 0.2 * x).astype(int)
    y = 0.3 * d + 0.5 * m + 0.4 * x * m + 0.2 * d * x + 0.1 * z + rng.normal(size=n)
    c = rng.poisson(np.exp(-0.5 + 0.3 * d + 0.4 * mb + 0.2 * x * mb + 0.2 * x))
    yb = (rng.random(n) < 1 / (1 + np.exp(0.5 - 0.5 * m - 0.3 * d * x))).astype(int)
    return pd.DataFrame(dict(y=y, yb=yb, c=c, d=d, m=m, mb=mb, x=x, z=z))


@pytest.fixture(scope="module")
def df():
    return _df()


def test_formula_terms_and_arguments_are_the_same_model(df):
    k = dict(inference="robust", interaction=True)
    a = sp.mediate(df, "y", "d", "m", ["x", "z"], **BOTH, **k)
    terms = ["x", "z", "d:x", "z:d", "m:x", "z:m"]
    b = sp.mediate(df, "y", "d", "m", terms, **k)
    assert np.allclose(a.detail["estimate"], b.detail["estimate"], rtol=1e-12)
    assert np.allclose(a.detail["se"], b.detail["se"], rtol=1e-8)
    f = sp.four_way_decomposition(df, "y", "d", "m", ["x", "z"], **BOTH)
    g = sp.four_way_decomposition(df, "y", "d", "m", terms)
    assert f.se == pytest.approx(g.se, rel=1e-12)
    p = sp.mediate_paths(df, "y", "d", ["m"], ["x", "z"], n_boot=0, **BOTH)
    q = sp.mediate_paths(df, "y", "d", ["m"], terms, n_boot=0)
    assert p.model_info["type1"] == pytest.approx(q.model_info["type1"], rel=1e-12)


def test_mediate_recovers_effects_that_vary_with_the_covariate():
    """E[NIE] = E[(.5 + .4 x)(.5 + .6 x)], x fair coin: .615."""
    big = _df(40000, 3)
    for data, inference in ((_df(3000, 4), "bootstrap"), (big, "robust")):
        p = data["x"].mean()
        nie = 0.25 + p * (0.9 * 1.1 - 0.25)
        nde = 0.3 + 0.2 * p
        r = sp.mediate(
            data, "y", "d", "m", ["x", "z"], inference=inference, n_boot=60, **BOTH
        )
        t = r.detail.set_index("effect")
        assert abs(t.loc["NIE", "estimate"] - nie) < 4 * t.loc["NIE", "se"]
        assert abs(t.loc["NDE", "estimate"] - nde) < 4 * t.loc["NDE", "se"]
    # leaving the products out misses the truth
    plain = sp.mediate(big, "y", "d", "m", ["x", "z"], inference="robust")
    t = plain.detail.set_index("effect")
    assert abs(t.loc["NIE", "estimate"] - nie) > 3 * t.loc["NIE", "se"]


def test_mediate_nonlinear_outcome_equals_the_average_of_strata(df):
    """One binary covariate, all products: the model is fitted separately in
    the two strata, so the means are their weighted average."""
    k = dict(inference="robust", outcome_model="probit", mediator_model="probit")
    full = sp.mediate(df, "yb", "d", "mb", ["x"], **BOTH, **k)
    parts = [sp.mediate(g, "yb", "d", "mb", **k) for _, g in df.groupby("x")]
    share = df["x"].value_counts(normalize=True).sort_index().to_numpy()
    avg = sum(
        s * p.model_info["po_means"]["estimate"].to_numpy()
        for s, p in zip(share, parts)
    )
    assert np.allclose(full.model_info["po_means"]["estimate"], avg, rtol=1e-8)


def test_four_way_poisson_at_a_stratum_equals_that_stratum(df):
    """Same saturation argument; the information matrix splits as well, so
    the standard errors agree too."""
    k = dict(yreg="poisson", mreg="logistic", interaction=False)
    for v in (0, 1):
        full = sp.four_way_decomposition(
            df, "c", "d", "mb", ["x"], covariate_values={"x": v}, **BOTH, **k
        )
        part = sp.four_way_decomposition(df[df["x"] == v], "c", "d", "mb", **k)
        for name in ("cde", "int_med", "pie", "total_effect"):
            got, want = full.se[name], part.se[name]
            assert getattr(full, name) == pytest.approx(getattr(part, name), rel=1e-7)
            assert got == pytest.approx(want, rel=1e-6)


def test_paths_with_interactions_equal_strata(df):
    share = df["x"].value_counts(normalize=True).sort_index().to_numpy()
    # the treatment-mediator products are common to the strata in the full
    # model, so compare without them
    full = sp.mediate_paths(
        df, "y", "d", ["mb", "m"], ["x"], n_boot=0, interaction=False, **BOTH
    )
    parts = [
        sp.mediate_paths(g, "y", "d", ["mb", "m"], n_boot=0, interaction=False)
        for _, g in df.groupby("x")
    ]
    for key, value in full.model_info["type1"].items():
        want = sum(s * p.model_info["type1"][key] for s, p in zip(share, parts))
        assert value == pytest.approx(want, rel=1e-9)


def test_defaults_do_not_move(df):
    """False, None and an absent argument are the same call."""
    a = sp.mediate(df, "y", "d", "m", ["x"], inference="delta")
    b = sp.mediate(
        df,
        "y",
        "d",
        "m",
        ["x"],
        inference="delta",
        treat_by_covariates=False,
        mediator_by_covariates=[],
    )
    assert a.estimate == b.estimate and a.se == b.se


@pytest.mark.parametrize(
    "fn, med",
    [("mediate", "m"), ("four_way_decomposition", "m"), ("mediate_paths", ["m"])],
)
def test_refusals(df, fn, med):
    f = getattr(sp, fn)
    with pytest.raises(MethodIncompatibility, match="main effects"):
        f(df, "y", "d", med, ["x", "d:z"])
    with pytest.raises(MethodIncompatibility, match="interaction=True"):
        f(df, "y", "d", med, ["x", "d:m"])
    with pytest.raises(MethodIncompatibility, match="cannot read"):
        f(df, "y", "d", med, ["x", "z", "x:z"])
    with pytest.raises(MethodIncompatibility, match="main effects"):
        f(df, "y", "d", med, ["x"], treat_by_covariates=["z"])


def test_delta_refuses_covariate_products(df):
    with pytest.raises(MethodIncompatibility, match="covariate interactions"):
        sp.mediate(df, "y", "d", "m", ["x"], inference="delta", **BOTH)


# -------------------------------------------------- mediate_interventional


def _with_count(n, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    d = rng.integers(0, 2, n)
    lc = rng.poisson(np.exp(0.1 + 0.5 * d + 0.3 * z))
    m = 0.4 * d + 0.3 * lc + 0.2 * z + rng.normal(size=n)
    y = 0.3 * d + 0.5 * m + 0.2 * d * m + 0.4 * lc + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "l": lc, "m": m, "z": z})


def test_interventional_truth_with_a_count_confounder():
    """E[L | d] = exp(.1 + .5 d + .045); D x M product .2."""
    df = _with_count(40000, 2)
    l1, l0 = np.exp(0.645), np.exp(0.145)
    m1, m0 = 0.4 + 0.3 * l1, 0.3 * l0
    iie = 0.7 * (m1 - m0)
    ide = 0.3 + 0.2 * m0 + 0.4 * (l1 - l0)
    r = sp.mediate_interventional(
        df,
        "y",
        "d",
        "m",
        ["z"],
        ["l"],
        interaction=True,
        confounder_models="poisson",
        n_boot=40,
    )
    t = r.detail
    assert abs(t["estimate"][0] - iie) < 4 * t["se"][0]
    assert abs(t["estimate"][1] - ide) < 4 * t["se"][1]
    assert r.model_info["confounder_models"] == {"l": "poisson"}


def test_exact_means_are_the_limit_of_the_monte_carlo_default():
    df = _with_count(1500, 4)
    a = sp.mediate_interventional(
        df, "y", "d", "m", ["z"], ["l"], n_mc=400000, n_boot=2
    )
    b = sp.mediate_interventional(df, "y", "d", "m", ["z"], ["l"], n_mc=None, n_boot=2)
    # without the product every effect is a coefficient times a mean
    # difference, so the draws cancel and only rounding is left
    assert np.allclose(a.detail["estimate"], b.detail["estimate"], rtol=1e-8)


def test_interventional_model_refusals():
    df = _with_count(300, 5)
    with pytest.raises(MethodIncompatibility, match="does not fit"):
        sp.mediate_interventional(
            df, "y", "d", "m", ["z"], ["l"], confounder_models="logit", n_boot=2
        )
    with pytest.raises(MethodIncompatibility, match="not in"):
        sp.mediate_interventional(
            df, "y", "d", "m", ["z"], ["l"], confounder_models={"q": "logit"}, n_boot=2
        )
    with pytest.raises(StatsPAIError):
        sp.mediate_interventional(
            df.assign(z2=df["z"]), "y", "d", "m", ["z", "z2"], ["l"], n_mc=None
        )
