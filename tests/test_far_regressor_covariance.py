"""Slopes and standard errors do not depend on the origin of a regressor.

Adding a constant to a column of a model with an intercept moves the intercept
and nothing else. The information matrix lost the digits for it: a million
standard deviations from zero (a Unix time within one day) the standard errors
were off by 0.1 to 1 per cent, those of ``cnsreg`` were zero, and
``etregress`` stopped at a wrong estimate. A constraint across the equations of
a system lost a digit in a thousand at 3,000 standard deviations.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

SHIFT = 1e6


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(3)
    n = 1200
    x, w, z, z2, u = (rng.normal(size=n) for _ in range(5))
    en = 0.7 * z + 0.4 * z2 + 0.3 * x + 0.5 * u + rng.normal(size=n)
    eta = 0.2 + 0.5 * x - 0.3 * w
    t = (0.8 * z + 0.3 * x + 0.6 * u + rng.normal(size=n) > 0).astype(int)
    ye = eta + 0.8 * en + u
    return pd.DataFrame(
        {
            "x": x,
            "w": w,
            "z": z,
            "z2": z2,
            "g": rng.integers(0, 40, n),
            "en": en,
            "b": (eta + rng.logistic(size=n) > 0).astype(int),
            "c": rng.poisson(np.exp(eta)),
            "nb": rng.negative_binomial(2, 2 / (2 + np.exp(eta))),
            "l": eta + u,
            "ye": ye,
            "be": (ye > 0).astype(int),
            "t0": ye.clip(min=0),
            "t": t,
            "yt": eta + t + u,
        }
    )


IV = {"x": ["x", "w"], "endog": "en", "instruments": ["z", "z2"]}
ET = {"y": "yt", "x": ["x", "w"], "treatment": "t", "z": ["z", "x"]}
FITS = {
    "logit": lambda d: sp.logit("b ~ x + w", d),
    "logit robust": lambda d: sp.logit("b ~ x + w", d, vce="robust"),
    "logit cluster": lambda d: sp.logit("b ~ x + w", d, cluster="g"),
    "logit hc3": lambda d: sp.logit("b ~ x + w", d, vce="hc3"),
    "probit": lambda d: sp.probit("b ~ x + w", d),
    "cloglog robust": lambda d: sp.cloglog("b ~ x + w", d, vce="robust"),
    "poisson": lambda d: sp.poisson("c ~ x + w", d),
    "poisson robust": lambda d: sp.poisson("c ~ x + w", d, vce="robust"),
    "poisson fweight": lambda d: sp.poisson(
        "c ~ x + w", d.assign(f=1 + d.g % 3), weights="f", weights_as="frequency"
    ),
    "nbreg": lambda d: sp.nbreg("nb ~ x + w", d),
    "nbreg nb1 cluster": lambda d: sp.nbreg(
        "nb ~ x + w", d, dispersion="constant", cluster="g"
    ),
    "nbreg expected": lambda d: sp.nbreg("nb ~ x + w", d, information="expected"),
    "ppmlhdfe": lambda d: sp.ppmlhdfe("c ~ x + w", d),
    "ppmlhdfe absorb": lambda d: sp.ppmlhdfe("c ~ x + w | g", d, cluster="g"),
    "glm binomial": lambda d: sp.glm("b ~ x + w", d, family="binomial"),
    "glm gaussian hc2": lambda d: sp.glm("l ~ x + w", d, family="gaussian", vce="hc2"),
    "glm poisson cluster": lambda d: sp.glm(
        "c ~ x + w", d, family="poisson", cluster="g"
    ),
    "glm constrained": lambda d: sp.glm(
        "c ~ x + w", d, family="poisson", constraints="x = -w"
    ),
    "cnsreg": lambda d: sp.cnsreg("l ~ x + w", d, "x = -w"),
    "cnsreg robust": lambda d: sp.cnsreg("l ~ x + w", d, "x = -w", vce="robust"),
    "cnsreg emd": lambda d: sp.cnsreg("l ~ x + w", d, "x = -w", method="emd"),
    "ivprobit": lambda d: sp.ivprobit(d, "be", **IV),
    "ivprobit twostep": lambda d: sp.ivprobit(d, "be", method="twostep", **IV),
    "ivtobit robust": lambda d: sp.ivtobit(d, "t0", ll=0, vce="robust", **IV),
    "ivtobit twostep": lambda d: sp.ivtobit(d, "t0", ll=0, method="twostep", **IV),
    "etregress": lambda d: sp.etregress(d, **ET),
    "etregress twostep": lambda d: sp.etregress(d, method="twostep", **ET),
    "ivqreg": lambda d: sp.ivqreg(
        d, y="ye", endog="en", instruments=["z"], exog=["x", "w"]
    ),
}


def _slopes(result):
    keep = [
        name
        for name in result.params.index
        if not any(s in str(name) for s in ("Intercept", "lnsigma", "athrho", "ln_"))
    ]
    return np.r_[result.params[keep], result.std_errors[keep]]


@pytest.mark.parametrize("name", list(FITS))
def test_slopes_and_standard_errors_ignore_the_origin(name, frame):
    near = _slopes(FITS[name](frame))
    far = _slopes(FITS[name](frame.assign(x=frame.x + SHIFT)))
    np.testing.assert_allclose(far, near, rtol=1e-7)


@pytest.mark.parametrize("column", ["en", "z"])
@pytest.mark.parametrize("name", ["ivprobit", "ivtobit twostep", "ivqreg"])
def test_origin_of_endogenous_variable_and_instrument(name, column, frame):
    near = _slopes(FITS[name](frame))
    far = _slopes(FITS[name](frame.assign(**{column: frame[column] + SHIFT})))
    np.testing.assert_allclose(far, near, rtol=1e-7)


def test_the_intercept_moves_by_the_shift(frame):
    near = sp.logit("b ~ x + w", frame)
    far = sp.logit("b ~ x + w", frame.assign(x=frame.x + SHIFT))
    moved = near.params["Intercept"] - SHIFT * near.params["x"]
    assert far.params["Intercept"] == pytest.approx(moved, rel=1e-9)
    # the prediction uses both, so it is the same
    np.testing.assert_allclose(
        far.predict(frame.assign(x=frame.x + SHIFT)), near.predict(frame), rtol=1e-7
    )


def test_an_offset_only_moves_the_constant(frame):
    """Adding 40 to the offset lowers the constant by 40."""
    d = frame.assign(o=0.1 * frame.z, far=0.1 * frame.z + 40.0)
    for family, y in (("binomial", "b"), ("poisson", "c"), ("negative_binomial", "nb")):
        near = sp.glm(f"{y} ~ w", d, family=family, offset="o")
        far = sp.glm(f"{y} ~ w", d, family=family, offset="far")
        np.testing.assert_allclose(far.params["w"], near.params["w"], rtol=1e-7)
        np.testing.assert_allclose(
            far.params["Intercept"], near.params["Intercept"] - 40.0, rtol=1e-8
        )


SUR = {"l": ("l", ["x", "w"]), "yt": ("yt", ["x", "z"])}
IV3 = {"l": ("l", ["x", "w"], ["en"]), "yt": ("yt", ["x"], ["en"])}
GMM = {"l": ("l", ["x", "w"], ["en"], ["z"]), "yt": ("yt", ["x"], ["en"], ["w", "z"])}
SYSTEMS = {
    "sureg": lambda d, c: sp.sureg(SUR, d, constraints=c),
    "sureg iterative": lambda d, c: sp.sureg(SUR, d, constraints=c, method="iterative"),
    "three_sls": lambda d, c: sp.three_sls(
        IV3, d, instruments=["x", "w", "z", "z2"], constraints=c
    ),
    "three_sls 2sls": lambda d, c: sp.three_sls(
        IV3, d, instruments=["x", "w", "z", "z2"], constraints=c, method="2sls"
    ),
    "gmm_system": lambda d, c: sp.gmm_system(GMM, d, constraints=c),
    "panel_system re": lambda d, c: sp.panel_system(SUR, d, id="g", constraints=c),
    "panel_system fe": lambda d, c: sp.panel_system(
        SUR, d, id="g", constraints=c, model="fe"
    ),
}


@pytest.mark.parametrize("constraint", [None, "[l]x = [yt]x", "[l]x = 0.4"])
@pytest.mark.parametrize("name", list(SYSTEMS))
def test_systems_ignore_the_origin(name, constraint, frame):
    c = constraint and [constraint]
    near = SYSTEMS[name](frame, c)
    far = SYSTEMS[name](frame.assign(x=frame.x + SHIFT), c)
    np.testing.assert_allclose(_slopes(far), _slopes(near), rtol=1e-8, atol=1e-14)
    # the covariance the tests read is the one of the reported errors
    np.testing.assert_allclose(
        np.sqrt(np.clip(np.diag(far.vcov), 0, None)), far.std_errors, rtol=1e-12
    )
    if "l:Intercept" in far.params:
        moved = near.params["l:Intercept"] - SHIFT * near.params["l:x"]
        assert far.params["l:Intercept"] == pytest.approx(moved, rel=1e-9)


def test_sureg_ols_ignores_the_origin(frame):
    near = sp.sureg(SUR, frame, method="ols")
    far = sp.sureg(SUR, frame.assign(x=frame.x + SHIFT), method="ols")
    np.testing.assert_allclose(_slopes(far), _slopes(near), rtol=1e-8)


def test_gmm_weights_are_for_the_instruments_as_given(frame):
    """An identity first step depends on the units of the instruments, so a
    far column must not change what it means; the weight is reported for them."""
    d = frame.assign(x=frame.x + 50.0)  # centred inside, and exact without it
    fit = sp.gmm_system(GMM, d, method="onestep", first_step="identity")
    np.testing.assert_allclose(fit.weight_matrix, np.eye(8), atol=1e-9)
    one = d.assign(Intercept=1.0)
    Z = one[["Intercept", "x", "w", "z"]].to_numpy()
    for y, names in (("l", ["x", "w", "en"]), ("yt", ["x", "en"])):
        names = ["Intercept"] + names
        # with weight I the estimate is least squares of Z'y on Z'X
        want = np.linalg.lstsq(Z.T @ one[names], Z.T @ one[y], rcond=None)[0]
        got = [fit.params[f"{y}:{v}"] for v in names]
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_constrained_var_ignores_the_level_of_the_series():
    rng = np.random.default_rng(3)
    y = np.zeros((300, 2))
    for t in range(1, 300):
        y[t] = y[t - 1] @ [[0.5, 0.1], [0.2, 0.4]] + rng.normal(size=2)
    d = pd.DataFrame(y, columns=["a", "b"])
    near = sp.var(d, lags=1, constraints=["[a]L.a = [b]L.b"])
    far = sp.var(d + 3e3, lags=1, constraints=["[a]L.a = [b]L.b"])
    keep = [k for k in near.params.index if "_cons" not in k]
    for part in ("params", "std_errors"):
        got, want = getattr(far, part)[keep], getattr(near, part)[keep]
        np.testing.assert_allclose(got, want, rtol=1e-8)


def test_gamma_lasso_offset_only_moves_the_constant(frame):
    d = frame.assign(o=0.1 * frame.z, far=0.1 * frame.z + 40.0)
    kw = dict(y="b", x=["x", "w"], family="binomial")
    near, far = (sp.gamma_lasso(d, offset=o, **kw) for o in ("o", "far"))
    np.testing.assert_allclose(far.params, near.params, rtol=1e-8)
    assert far.intercept == pytest.approx(near.intercept - 40.0, rel=1e-10)
