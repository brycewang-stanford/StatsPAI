"""``sp.mprobit`` and ``sp.mvprobit`` against Stata 18.

Reference numbers: ``_fixtures/_generate_b7_probit_Stata.do`` (official
``mprobit``, ``cmmprobit``, ``biprobit``; SSC ``mvprobit`` 3.0.2; ``egen mvnp``
of st0101). Three situations, with three kinds of tolerance:

* both programs integrate (``mprobit`` by Gauss rules, ``biprobit`` exactly);
* both use the same draws (``egen mvnp`` on columns of the data);
* Stata simulates with its own draws: only agreement within simulation error
  can be asked for, and the tolerance is a fraction of a standard error.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.regression._mvprobit_likelihood import joint_probability

FIX = Path(__file__).parent / "_fixtures"


def _read():
    values, names = {}, {}
    lines = (FIX / "b7_probit_stata.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        key, value = line.split(None, 1)
        if key.endswith(".names"):
            names[key[: -len(".names")]] = value.split()
        else:
            values[key] = float(value)
    return values, names


V, NAMES = _read()


def _stata(tag, stat):
    """``e(b)`` or the standard errors, without the base-outcome zeros."""
    out = [V[f"{tag}.{stat}{j}"] for j in range(1, len(NAMES[tag]) + 1)]
    return np.array([v for v, n in zip(out, NAMES[tag]) if ":o." not in n])


def _constants_first(x, sizes):
    """Stata ends each equation with the constant; here it comes first."""
    order, at = [], 0
    for k in sizes:
        order += [at + k - 1, *range(at, at + k - 1)]
        at += k
    return x[order + list(range(at, len(x)))]


# --- multinomial probit, independent errors --------------------------------


@pytest.fixture(scope="module")
def long():
    w = pd.read_csv(FIX / "b7_discrete.csv")
    w["id"] = np.arange(len(w))
    out = w.loc[w.index.repeat(4)].reset_index(drop=True)
    out["alt"] = np.tile([1, 2, 3, 4], len(w))
    out["c"] = (out["alt"] == out["y"]).astype(int)
    return out


def _mprobit(long, **options):
    return sp.mprobit(
        long,
        y="c",
        case_vars=["x1", "x2", "b"],
        chid="id",
        alt="alt",
        correlation="independent",
        stddev="homoskedastic",
        **options,
    )


@pytest.mark.parametrize(
    "tag, options",
    [("oim", {}), ("robust", {"vce": "robust"}), ("cluster", {"cluster": "g"})],
)
def test_independent_mprobit_matches_stata_mprobit(long, tag, options):
    # evaluated at Stata's optimum, refined by the fit itself: one Newton
    # step instead of a search over a two-dimensional quadrature
    start = _stata(f"mprobit.{tag}", "b")
    fit = _mprobit(long, start=start, **options)
    # Stata's rule has 64 points in one dimension, ours 24 in two
    np.testing.assert_allclose(fit.model_info["ll"], V[f"mprobit.{tag}.ll"], rtol=1e-8)
    np.testing.assert_allclose(fit.params, start, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        fit.std_errors, _stata(f"mprobit.{tag}", "se"), rtol=1e-5
    )


def test_vcov_after_mprobit_equals_the_direct_fit(long):
    # maxiter=0: the sandwich at given values, no search
    options = {"start": _stata("mprobit.oim", "b"), "maxiter": 0}
    small = long[long["id"] < 200]
    again = sp.vcov(_mprobit(small, **options), "cluster g")
    direct = _mprobit(small, cluster="g", **options)
    np.testing.assert_allclose(again.std_errors, direct.std_errors, rtol=1e-10)


# --- multinomial probit, unstructured covariance ----------------------------


@pytest.fixture(scope="module")
def mixed():
    return pd.read_csv(FIX / "b7_mixed.csv")


@pytest.mark.parametrize("tag", ["robust", "cluster"])
def test_unstructured_mprobit_within_simulation_error_of_cmmprobit(mixed, tag):
    options = {"vce": "robust"} if tag == "robust" else {"cluster": "pid"}
    fit = sp.mprobit(
        mixed, y="choice", x=["a", "b", "c"], chid="case", alt="alt", **options
    )
    ref, se = _stata(f"cmmprobit.{tag}", "b"), _stata(f"cmmprobit.{tag}", "se")
    # cmmprobit: 5000 Hammersley points a case; ours is a Gauss rule
    assert abs(fit.model_info["ll"] - V[f"cmmprobit.{tag}.ll"]) < 2e-3
    assert np.max(np.abs(fit.params.to_numpy() - ref) / se) < 0.01
    np.testing.assert_allclose(fit.std_errors, se, rtol=0.01)


def test_likelihood_at_given_values_matches_cmmprobit_iterate_0(mixed):
    b0 = [0.5, 0.9, -0.35, -0.15, -0.2, 0.1, 0.8]
    fit = sp.mprobit(
        mixed, "choice", ["a", "b", "c"], chid="case", alt="alt", start=b0, maxiter=0
    )
    assert fit.params.tolist() == b0
    # Stata's value moves by 3e-3 between 500 and 5000 points
    assert abs(fit.model_info["ll"] - V["cmmprobit.at_b0"]) < 1e-3


# --- multivariate probit ----------------------------------------------------

EQUATIONS = ["y1 ~ x", "y2 ~ x + z", "y3 ~ z"]
VCE = [("oim", {}), ("robust", {"vce": "robust"}), ("cluster", {"cluster": "g"})]


@pytest.fixture(scope="module")
def mvp():
    return pd.read_csv(FIX / "b7_mvp.csv")


def _draws(mvp, *stubs):
    return np.stack(
        [mvp[[f"{s}_{r}" for r in range(1, 11)]].to_numpy() for s in stubs], axis=1
    )


@pytest.mark.parametrize("tag, options", [VCE[0], VCE[2]])
def test_two_equations_match_biprobit(mvp, tag, options):
    fit = sp.mvprobit(EQUATIONS[:2], mvp, **options)
    tag = "biprobit" if tag == "oim" else "biprobit_cluster"
    np.testing.assert_allclose(fit.model_info["ll"], V[f"{tag}.ll"], rtol=1e-8)
    for stat, got in (("b", fit.params), ("se", fit.std_errors)):
        # the quadrature of the second equation is good to about 1e-7
        ref = _constants_first(_stata(tag, stat), (2, 3))
        np.testing.assert_allclose(got, ref, rtol=1e-5)


@pytest.mark.parametrize("tag, options", VCE)
def test_three_equations_on_the_same_draws_match_ml_with_mvnp(mvp, tag, options):
    fit = sp.mvprobit(EQUATIONS, mvp, draws=_draws(mvp, "u1", "u2"), **options)
    tag = f"triprobit.{tag}"
    np.testing.assert_allclose(fit.model_info["ll"], V[f"{tag}.ll"], rtol=1e-12)
    b = _constants_first(_stata(tag, "b"), (2, 3, 2))
    se = _constants_first(_stata(tag, "se"), (2, 3, 2))
    # Stata's ml lf has numerical derivatives; ours are closed form
    np.testing.assert_allclose(fit.params, b, rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors, se, rtol=1e-5)


def test_default_fit_within_simulation_error_of_mvprobit(mvp):
    fit = sp.mvprobit(EQUATIONS, mvp)
    b = _constants_first(_stata("mvprobit", "b"), (2, 3, 2))
    se = _constants_first(_stata("mvprobit", "se"), (2, 3, 2))
    # ssc mvprobit with 400 pseudo-random draws against a Gauss rule
    assert abs(fit.model_info["ll"] - V["mvprobit.ll"]) < 0.5
    assert np.max(np.abs(fit.params.to_numpy() - b) / se) < 0.08
    np.testing.assert_allclose(fit.std_errors, se, rtol=0.03)


def test_four_dimensional_probability_matches_mvnp(mvp):
    x, z = mvp["x"].to_numpy(), mvp["z"].to_numpy()
    xb = np.column_stack(
        [0.3 + 0.5 * x, -0.2 + 0.4 * z, 0.6 * x - 0.3 * z, np.full(len(x), 0.1)]
    )
    q = np.column_stack(
        [2.0 * mvp[f"y{m}"] - 1.0 for m in (1, 2, 3)] + [np.where(x > 0, 1.0, -1.0)]
    )
    R = np.array(
        [
            [1, 0.4, 0.2, -0.1],
            [0.4, 1, 0.3, 0.25],
            [0.2, 0.3, 1, 0.5],
            [-0.1, 0.25, 0.5, 1],
        ]
    )
    p = joint_probability(q * xb, q, R, _draws(mvp, "u1", "u2", "u3"), np.full(10, 0.1))
    ref = np.array([V[f"mvnp4.p{i}"] for i in range(1, 21)])
    # the same recursion on the same draws; stored by Stata in double
    np.testing.assert_allclose(p[:20], ref, rtol=1e-12)
    assert p.sum() == pytest.approx(V["mvnp4.sum"], rel=1e-12)
