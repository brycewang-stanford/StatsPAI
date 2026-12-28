"""Mixed models on untidy data against Stata 18 (``opt27_me.csv``).

What R does not settle: ordered outcomes with an offset and crossed factors
(``ordinal::clmm`` stops at gradients of 1e-3), 30-point quadrature with an
offset, and the clustered variance of a linear mixed model with residual
variances by arm (``_fixtures/_generate_opt27_me.do``).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FX / "opt27_me_Stata.csv", skipinitialspace=True)
X = ["x", "z"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "opt27_me.csv")


def _ref(key):
    ref = REF[REF["key"] == key]
    assert len(ref)
    return ref.set_index(ref["coef"].str.replace(r"^y[a-z]+:", "", regex=True))


def _slopes(fit, ref, names, rtol):
    np.testing.assert_allclose(fit.params[names], ref.loc[names, "b"], rtol=rtol)
    np.testing.assert_allclose(fit.std_errors[names], ref.loc[names, "se"], rtol=rtol)
    assert fit.n_obs == ref.loc["ll", "se"]
    assert fit.log_likelihood == pytest.approx(ref.loc["ll", "b"], rel=1e-10)


@pytest.mark.parametrize("curvature", ["observed", "expected"])
@pytest.mark.parametrize("command", ["meologit", "meoprobit"])
def test_ordered_outcome_with_an_offset(d, command, curvature):
    """At 30 points the scaling of the nodes no longer matters, so the Fisher
    curvature gives the same integral as Stata's observed one."""
    ref = _ref(f"{command}_offset")
    fit = getattr(sp, command)(
        d, "yor", X, "id", offset="lexp", nAGQ=30, tol=1e-12, curvature=curvature
    )
    rtol = 5e-7
    _slopes(fit, ref, X, rtol)
    cuts = ["/cut1", "/cut2", "/cut3"]
    np.testing.assert_allclose(fit.thresholds, ref.loc[cuts, "b"], rtol=rtol)
    np.testing.assert_allclose(fit.thresholds_se, ref.loc[cuts, "se"], rtol=rtol)
    var = ref.loc["/var(_cons[id])"]
    assert fit.variance_components["var(_cons)"] == pytest.approx(var["b"], rel=rtol)
    assert fit.variance_components_se["var(_cons)"] == pytest.approx(
        var["se"], rel=rtol
    )


def test_ordered_outcome_with_crossed_factors(d):
    ref = _ref("meologit_crossed")
    fit = sp.meologit(
        d, "yor", X, ["rater", "id"], offset="lexp", crossed=True, tol=1e-12
    )
    # Stata's Laplace fit stops 3e-11 short of our likelihood, which leaves up
    # to sqrt(2 * 3e-11) = 8e-6 standard errors in the parameters
    short = fit.log_likelihood - ref.loc["ll", "b"]
    assert 0 <= short < 1e-9
    got = [*fit.params[X], *fit.thresholds]
    want = ref.loc[X + ["/cut1", "/cut2", "/cut3"]]
    gap = abs(np.array(got) - want["b"]) / want["se"]
    assert gap.max() < np.sqrt(2 * short + 1e-12)
    np.testing.assert_allclose(got, want["b"], rtol=1e-6)
    comp = fit.variance_components
    for ours, theirs in (("rater", "_all>rater"), ("id", "id")):
        b, se = ref.loc[f"/var(_cons[{theirs}])", ["b", "se"]]
        assert abs(comp[f"var(_cons|{ours})"] - b) / se < 8e-6

    # Stata's standard errors are 3.5e-4 off here (its Hessian is numerical);
    # the next test takes them from the likelihood itself
    ours = np.array([*fit.std_errors[X], *fit.thresholds_se])
    np.testing.assert_allclose(ours, want["se"], rtol=5e-4)


def test_standard_errors_of_the_crossed_ordinal_model(d):
    """Laplace likelihood written out with one dense design, differentiated
    twice (central differences, Richardson): these are our standard errors."""
    d = d.dropna(subset=["yor", "lexp", *X])
    how = dict(offset="lexp", crossed=True, tol=1e-12)
    fit = sp.meologit(d, "yor", X, ["rater", "id"], **how)
    y, base = d["yor"].to_numpy(), d["lexp"].to_numpy()
    x = d[X].to_numpy()
    raters, ids = (pd.get_dummies(d[g]).to_numpy(float) for g in ("rater", "id"))
    Z = np.hstack([raters, ids])
    split = [raters.shape[1], ids.shape[1]]

    def loglik(theta):
        cuts = np.r_[-np.inf, theta[2:5], np.inf]
        v = np.repeat(np.exp(theta[5:]), split)
        eta0, b = base + x @ theta[:2], np.zeros(len(v))
        for _ in range(40):
            eta = eta0 + Z @ b
            hi, lo = expit(cuts[y] - eta), expit(cuts[y - 1] - eta)
            w = hi * (1 - hi) + lo * (1 - lo)
            H = (Z * w[:, None]).T @ Z + np.diag(1 / v)
            step = np.linalg.solve(H, Z.T @ (hi + lo - 1) - b / v)
            if abs(step).max() < 1e-13:
                break
            b = b + step
        logdet = np.linalg.slogdet(H)[1] + np.log(v).sum()
        return np.log(hi - lo).sum() - (b @ (b / v) + logdet) / 2

    comp = fit.variance_components
    ln_v = [np.log(comp[f"var(_cons|{g})"]) for g in ("rater", "id")]
    theta = np.array([*fit.params[X], *fit.thresholds, *ln_v])
    assert fit.log_likelihood == pytest.approx(loglik(theta), rel=1e-12)

    def hessian(h):
        e = np.eye(7) * h
        return np.array(
            [
                [
                    loglik(theta + a + b)
                    - loglik(theta + a - b)
                    - loglik(theta - a + b)
                    + loglik(theta - a - b)
                    for a in e
                ]
                for b in e
            ]
        ) / (4 * h * h)

    H = (4 * hessian(5e-3) - hessian(1e-2)) / 3
    se = np.sqrt(np.diag(np.linalg.inv(-H)))[:5]
    # the differences leave 1e-8; Stata is 1e-5 to 3.5e-4 away
    np.testing.assert_allclose([*fit.std_errors[X], *fit.thresholds_se], se, rtol=1e-6)
    stata = _ref("meologit_crossed").loc[X + ["/cut1", "/cut2", "/cut3"], "se"]
    assert abs(stata / se - 1).max() > 1e-4


@pytest.mark.parametrize("curvature", ["observed", "expected"])
@pytest.mark.parametrize("command, y", [("menbreg", "ynb"), ("megamma", "yga")])
def test_thirty_points_with_an_offset(d, command, y, curvature):
    """The curvature only scales the nodes: at 30 points both give Stata's fit."""
    ref = _ref(f"{command}_offset")
    how = dict(offset="lexp", nAGQ=30, tol=1e-12, curvature=curvature)
    fit = getattr(sp, command)(d, y, X, "id", **how)
    _slopes(fit, ref, ["_cons", *X], 1e-7)
    comp, comp_se = fit.variance_components, fit.variance_components_se
    var = ref.loc["/var(_cons[id])"]
    assert comp["var(_cons)"] == pytest.approx(var["b"], rel=1e-7)
    assert comp_se["var(_cons)"] == pytest.approx(var["se"], rel=1e-7)
    name, theirs, power = (
        ("dispersion(alpha)", "/lnalpha", 1)
        if command == "menbreg"
        else ("dispersion(phi)", "/logs", 2)
    )
    disp = np.exp(power * ref.loc[theirs, "b"])
    assert comp[name] == pytest.approx(disp, rel=1e-7)
    assert comp_se[name] == pytest.approx(
        power * disp * ref.loc[theirs, "se"], rel=1e-6
    )


@pytest.mark.parametrize(
    "key, how",
    [
        ("mixed_ml", dict(method="ml")),
        ("mixed_reml", dict(method="reml")),
        ("mixed_cluster", dict(method="ml", vce="cluster", cluster="state")),
    ],
)
def test_residual_variances_by_arm(d, key, how):
    ref = _ref(key)
    fit = sp.mixed(
        d, "yli", X, "id", residuals="independent", residuals_by="arm", **how
    )
    # Stata's REML search stops 1e-7 away, at a likelihood below ours
    _slopes(fit, ref, ["_cons", *X], 5e-7)
    # ln sd of the first arm, ln ratio of the second to it, both by delta method
    a, r, u = (
        ref.loc[k, "b"] for k in ("lnsig_e:_cons", "r_lns2ose:_cons", "lns1_1_1:_cons")
    )
    comp = fit.variance_components
    assert comp["var(Residual: arm=3)"] == pytest.approx(np.exp(2 * a), rel=1e-6)
    assert comp["var(Residual: arm=8)"] == pytest.approx(np.exp(2 * (a + r)), rel=1e-6)
    assert comp["var(_cons|id)"] == pytest.approx(np.exp(2 * u), rel=1e-6)
    se = fit.variance_components_se["var(_cons|id)"]
    want = 2 * np.exp(2 * u) * ref.loc["lns1_1_1:_cons", "se"]
    assert se == pytest.approx(want, rel=1e-6)


def test_random_slope_with_clustered_errors(d):
    ref = _ref("mixed_slope_cluster")
    fit = sp.mixed(
        d, "yli", X, "id", x_random=["x"], method="ml", vce="cluster", cluster="state"
    )
    _slopes(fit, ref, ["_cons", *X], 1e-7)
    for name, theirs in (
        ("var(x)", "lns1_1_1:_cons"),
        ("var(_cons)", "lns1_1_2:_cons"),
    ):
        b, se = ref.loc[theirs, ["b", "se"]]
        want = np.exp(2 * b)
        assert fit.variance_components[name] == pytest.approx(want, rel=1e-6)
        assert fit.variance_components_se[name] == pytest.approx(
            2 * want * se, rel=1e-6
        )
