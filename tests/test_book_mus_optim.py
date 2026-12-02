"""Optimiser and precision fixes found replicating Cameron & Trivedi,
*Microeconometrics Using Stata* (2nd ed.), against Stata 18 MP.

Four problems, each on synthetic data with the Stata numbers hard-coded
(the Stata command is in the docstring of the test that uses it; every CSV
was written with ``%.17g`` and read with ``import delimited ..., clear
asdouble``):

* ``sp.gmm`` -- the sandwich variance of an exactly identified,
  ill-conditioned problem lost 3 to 4 digits in the ``D'WD`` form.
* ``sp.mixed`` -- a random-slope fit whose maximum has a singular ``G``
  (correlation 1) stopped short of it.
* ``sp.nls`` -- finite-difference steps sized by the parameter, not by the
  function, left the Jacobian 4e-4 off on ``exp(x'b)`` with a squared age.
* ``sp.fmm`` -- Newton-Raphson and BFGS depended on the units of the
  regressors; with an age-squared column the fit failed or passed
  depending on the seed.

The tests on the book's own files skip when ``~/.cache/mus2-data`` is
missing.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceFailure, ConvergenceWarning

MUS = Path.home() / ".cache" / "mus2-data"


def _read_mus(name: str, columns: list) -> pd.DataFrame:
    """A book data set as float64 (float32 converts exactly; Stata computes
    in double)."""
    df = pd.read_stata(MUS / f"{name}.dta", convert_categoricals=False)
    return df[columns].astype(float)


def _rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _fingerprint(df: pd.DataFrame, expected: float) -> None:
    """The Stata numbers below belong to one data set. If NumPy ever changes
    the stream of ``default_rng`` the comparison is void: say so."""
    got = float(np.abs(df.to_numpy(dtype=float)).sum())
    assert got == pytest.approx(expected, rel=1e-12), (
        "the synthetic data are not the ones the Stata reference was run on "
        f"(fingerprint {got!r}, expected {expected!r})"
    )


# ---------------------------------------------------------------------------
# sp.gmm: exactly identified, ill-conditioned (control function, section 13.4)
# ---------------------------------------------------------------------------


def _gmm_data() -> pd.DataFrame:
    rng = np.random.default_rng(20261202)
    n = 1500
    age = np.round(65 + 25 * rng.uniform(size=n))
    x1 = rng.normal(size=n)
    z = rng.uniform(size=n)
    v = 0.4 * rng.normal(size=n)
    y2 = 0.3 - 0.2 * z + 0.1 * x1 + 0.004 * age + v
    e = 0.8 * v + 0.5 * rng.normal(size=n)
    y1 = 6.0 - 0.8 * y2 + 0.4 * x1 - 0.01 * age + e
    return pd.DataFrame({"y1": y1, "y2": y2, "z": z, "x1": x1, "age": age})


def _control_function(d: pd.DataFrame):
    """Moments, analytic Jacobian and OLS starting values of the
    three-equation control-function GMM: first stage, outcome equation with
    the first-stage residual, and the residual covariance moment."""
    n = len(d)
    one = np.ones(n)
    Z1 = np.column_stack([d[["z", "x1", "age"]].to_numpy(float), one])
    Z2 = np.column_stack([d[["y2", "x1", "age"]].to_numpy(float), one])
    y1, y2 = d.y1.to_numpy(float), d.y2.to_numpy(float)
    m = Z1.shape[1]

    def moments(th, _data):
        v = y2 - Z1 @ th[:m]
        e = y1 - Z2 @ th[m : 2 * m] - th[2 * m] * v
        return np.column_stack([Z1 * v[:, None], Z2 * e[:, None], v * e])

    def jacobian(th, _data):
        g = th[2 * m]
        v = y2 - Z1 @ th[:m]
        e = y1 - Z2 @ th[m : 2 * m] - g * v
        D = np.zeros((2 * m + 1, 2 * m + 1))
        D[:m, :m] = -Z1.T @ Z1
        D[m : 2 * m, :m] = g * Z2.T @ Z1
        D[m : 2 * m, m : 2 * m] = -Z2.T @ Z2
        D[m : 2 * m, 2 * m] = -Z2.T @ v
        D[2 * m, :m] = -Z1.T @ e + g * Z1.T @ v
        D[2 * m, m : 2 * m] = -Z2.T @ v
        D[2 * m, 2 * m] = -v @ v
        return D / n

    start = np.r_[
        np.linalg.lstsq(Z1, y2, rcond=None)[0],
        np.linalg.lstsq(Z2, y1, rcond=None)[0],
        0.0,
    ]
    return moments, jacobian, start, (Z1, Z2)


# gmm (eq1: y2 - {zpi: z x1 age _cons})
#     (eq2: y1 - {xb: y2 x1 age _cons} - {gamma}*(y2 - {zpi:}))
#     (eq3: (y2 - {zpi:})*(y1 - {xb:} - {gamma}*(y2 - {zpi:}))),
#     instruments(eq1: z x1 age) instruments(eq2: y2 x1 age)
#     instruments(eq3: ) onestep winitial(unadjusted, independent) vce(robust)
# (Stata's Gauss-Newton does not converge from its zero start with
# winitial(identity) on these data; the model is exactly identified, so the
# estimate and its variance are the same for every weight.)
_GMM_STATA_B = [
    -0.15084933768098,
    0.085764485813216,
    0.0046101274666968,
    0.21558879181729,
    -0.99235278521387,
    0.39911741503207,
    -0.0076831111456613,
    5.8883209204591,
    0.9726575985617,
]
_GMM_STATA_SE = [
    0.036742925352123,
    0.010718640882674,
    0.0014561754719155,
    0.11503451694443,
    0.38821221072409,
    0.037374435641704,
    0.0028798845841614,
    0.18883487848775,
    0.3880641477808,
]


@pytest.mark.parametrize("analytic", [False, True])
def test_gmm_exactly_identified_identity_weight_matches_stata(analytic):
    """Identity weight, 9 moments, 9 parameters, cond(D) about 1e7.

    The ``(D'WD)^-1 D'W S W D (D'WD)^-1`` form squares that condition
    number: it gave standard errors 1e-4 (numeric Jacobian) to 2e-4
    (analytic) from Stata's on these data. ``D^-1 S D^-T`` is within 1e-9.
    """
    d = _gmm_data()
    _fingerprint(d, 125925.59470581103)
    moments, jacobian, start, _ = _control_function(d)
    r = sp.gmm(
        moments,
        start,
        method="onestep",
        small=False,
        jacobian=jacobian if analytic else None,
    )
    assert r.model_info["variance_route"] == "exactly_identified"
    assert _rel(r.params, _GMM_STATA_B) < 1e-9
    # Stata differentiates numerically; its own SEs carry about 1e-9
    assert _rel(r.std_errors, _GMM_STATA_SE) < 5e-9


def test_gmm_exactly_identified_variance_does_not_depend_on_weight():
    """An exactly identified estimator solves gbar = 0 for every W, so its
    sandwich variance is the same for every W."""
    from scipy.linalg import block_diag

    d = _gmm_data()
    moments, jacobian, start, (Z1, Z2) = _control_function(d)
    n = len(d)
    W = block_diag(
        np.linalg.inv(Z1.T @ Z1 / n), np.linalg.inv(Z2.T @ Z2 / n), np.eye(1)
    )
    kw = dict(method="onestep", small=False, jacobian=jacobian)
    identity = sp.gmm(moments, start, **kw)
    block = sp.gmm(moments, start, W=W, **kw)
    assert _rel(identity.params, block.params) < 1e-10
    assert _rel(identity.std_errors, block.std_errors) < 1e-9


@pytest.mark.parametrize("method", ["onestep", "twostep"])
def test_gmm_overidentified_variance_equals_the_textbook_formula(method):
    """Over-identified and well conditioned: the QR route must return the
    sandwich ``(D'WD)^-1 D'W S W D (D'WD)^-1 / n`` to rounding."""
    rng = np.random.default_rng(42)
    n = 800
    z = rng.normal(size=(n, 4))
    u = rng.normal(size=n)
    x = z @ np.array([0.6, 0.4, 0.3, 0.2]) + u + rng.normal(size=n)
    y = rng.poisson(np.exp(0.2 + 0.3 * x - 0.3 * u).clip(max=50)).astype(float)
    Z = np.column_stack([np.ones(n), z])
    X = np.column_stack([np.ones(n), x])

    def moments(th, _data):
        return Z * (y - np.exp(X @ th))[:, None]

    def jacobian(th, _data):
        return -(Z * np.exp(X @ th)[:, None]).T @ X / n

    r = sp.gmm(moments, np.array([0.1, 0.1]), method=method, jacobian=jacobian)
    assert r.model_info["variance_route"] == "qr"
    th = r.params.to_numpy()
    M = moments(th, None)
    S = M.T @ M / n
    D = jacobian(th, None)
    W = np.eye(5) if method == "onestep" else np.linalg.inv(S)
    A = np.linalg.inv(D.T @ W @ D) @ D.T @ W
    V = A @ S @ A.T / n
    assert _rel(r.std_errors, np.sqrt(np.diag(V))) < 1e-10
    if method == "onestep":
        # first-order condition of the criterion that was minimised (the
        # two-step weight is S at the first-step estimate, not this W)
        assert np.max(np.abs(D.T @ W @ M.mean(axis=0))) < 1e-10


# ---------------------------------------------------------------------------
# sp.mixed: random slopes, interior and boundary maxima (section 6.6)
# ---------------------------------------------------------------------------


def _mixed_data(seed: int, n_groups: int, rho_one: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, 7, size=n_groups)
    g = np.repeat(np.arange(n_groups), sizes)
    n = len(g)
    x = rng.normal(size=n)
    w = rng.normal(size=n_groups)[g]
    u0 = rng.normal(size=n_groups)
    u1 = 0.9 * u0 if rho_one else 0.3 * u0 + 0.8 * rng.normal(size=n_groups)
    s0 = 0.4 if rho_one else 0.7
    y = 1.0 + 0.5 * w + 0.8 * x + s0 * u0[g] + u1[g] * x + rng.normal(size=n)
    return pd.DataFrame({"y": y, "w": w, "x": x, "g": g + 1})


# mixed y w x || g: x, mle  covariance(unstructured)
# mixed y w x || g: x, reml covariance(unstructured)
# e(b): w x _cons lns1_1_1 (log sd of x) lns1_1_2 (log sd of _cons)
#       atr1_1_1_2 (atanh corr) lnsig_e
_MIXED_INT_STATA = {
    "ml": dict(
        ll=-2037.43782247924696,
        b=dict(w=0.52823689656961, x=0.8361169249802, _cons=1.0383194694533),
        se=dict(w=0.045111448095936, x=0.058058565147884, _cons=0.049519986244066),
        lns_x=-0.267796306953,
        lns_c=-0.46401201802458,
        atr=0.33795008102695,
        lnsig_e=0.01817579939368,
    ),
    "reml": dict(
        ll=-2043.65372652657402,
        b=dict(w=0.52828166257608, x=0.8359849863444, _cons=1.0382402226116),
        se=dict(w=0.045273190606111, x=0.058185970675616, _cons=0.049694159188539),
        lns_x=-0.26474389079529,
        lns_c=-0.45807084423097,
        atr=0.33626654970404,
        lnsig_e=0.018162985951384,
    ),
}


@pytest.mark.parametrize("method", ["ml", "reml"])
def test_mixed_interior_random_slope_matches_stata(method):
    """An ordinary random-slope fit (correlation 0.33): the boundary finish
    must not touch it. Stata's default tolerances leave about 1e-7."""
    d = _mixed_data(6, 300, False)
    _fingerprint(d, 187458.8518138162)
    ref = _MIXED_INT_STATA[method]
    r = sp.mixed(d, y="y", x_fixed=["w", "x"], group="g", x_random=["x"], method=method)
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-7)
    for name in ("w", "x", "_cons"):
        assert r.params[name] == pytest.approx(ref["b"][name], rel=1e-6)
        assert r.std_errors[name] == pytest.approx(ref["se"][name], rel=1e-6)
    vc = r.variance_components
    assert vc["var(x)"] == pytest.approx(np.exp(2 * ref["lns_x"]), rel=2e-6)
    assert vc["var(_cons)"] == pytest.approx(np.exp(2 * ref["lns_c"]), rel=2e-6)
    assert vc["corr(_cons,x)"] == pytest.approx(np.tanh(ref["atr"]), rel=2e-6)
    assert vc["var(Residual)"] == pytest.approx(np.exp(2 * ref["lnsig_e"]), rel=2e-6)
    # interior: the variance components have standard errors
    assert set(r.variance_components_se) == set(vc)


def _ml_criterion(d: pd.DataFrame, y: str, fixed: list, slope: str, group: str):
    """``nll(G, sigma2)`` of the ML criterion, from the library's reduction."""
    from statspai.multilevel._core import _lmm_reduce
    from statspai.multilevel.lmm import _nll_at

    d = d.sort_values(group, kind="stable")
    n = len(d)
    X = np.column_stack([np.ones(n), d[fixed].to_numpy(float)])
    Z = np.column_stack([np.ones(n), d[slope].to_numpy(float)])
    sizes = d.groupby(group, sort=True).size().to_numpy()
    red = _lmm_reduce(d[y].to_numpy(float), X, Z, sizes)
    return lambda G, s2: _nll_at(
        np.asarray(G, float), float(s2), red, X.shape[1], n, False
    )


def _stata_G(lns_x, lns_c, atr):
    """G in (_cons, x) order from Stata's log standard deviations and
    arc-hyperbolic-tangent correlation."""
    sx, sc, rho = np.exp(lns_x), np.exp(lns_c), np.tanh(atr)
    return np.array([[sc**2, rho * sc * sx], [rho * sc * sx, sx**2]])


def _rank_one_gradient(nll, G, s2):
    """Central-difference gradient of the criterion over rank-one G = l l'
    and log sigma2, at the reported optimum."""
    l0 = np.sqrt(np.diag(G)) * np.array([1.0, np.sign(G[0, 1])])
    par = np.r_[l0, np.log(s2)]

    def f(p):
        return nll(np.outer(p[:2], p[:2]), np.exp(p[2]))

    grad = np.zeros(3)
    for j in range(3):
        h = 1e-5
        up, dn = par.copy(), par.copy()
        up[j] += h
        dn[j] -= h
        grad[j] = (f(up) - f(dn)) / (2 * h)
    return grad


def test_mixed_boundary_maximum_is_reached():
    """The slope effect is an exact multiple of the intercept effect in the
    data-generating process and the ML estimate of their correlation is 1.

    ``mixed y w x || g: x, mle covariance(unstructured)`` stops (declaring
    convergence) at atanh(rho) = 8.73 with ``e(ll) = -1271.39960222284``
    and reports no standard errors for the variance components. The
    maximum is on the boundary itself.
    """
    d = _mixed_data(5, 200, True)
    _fingerprint(d, 83237.70948841811)
    r = sp.mixed(d, y="y", x_fixed=["w", "x"], group="g", x_random=["x"], method="ml")
    stata_ll = -1271.39960222284003
    stata = dict(
        lns_x=-0.22084335171344,
        lns_c=-1.0923375748957,
        atr=8.7310900997625,
        lnsig_e=0.0319661378954,
    )
    nll = _ml_criterion(d, "y", ["w", "x"], "x", "g")

    # same likelihood: ours, evaluated at Stata's estimates, is Stata's e(ll)
    at_stata = -nll(
        _stata_G(stata["lns_x"], stata["lns_c"], stata["atr"]),
        np.exp(2 * stata["lnsig_e"]),
    )
    assert at_stata == pytest.approx(stata_ll, abs=1e-8)

    # and the reported maximum is not below it
    assert r.log_likelihood >= stata_ll
    assert r.log_likelihood - stata_ll < 1e-5
    assert r.variance_components["corr(_cons,x)"] == 1.0
    assert r.variance_components_se == {}
    assert r._converged

    # it is a maximum: stationary within the rank-one family ...
    G, s2 = r._G, r._sigma2
    assert -nll(G, s2) == pytest.approx(r.log_likelihood, abs=1e-9)
    assert np.max(np.abs(_rank_one_gradient(nll, G, s2))) < 1e-5
    # ... and moving off the boundary (a full-rank G) lowers the likelihood
    sd = np.sqrt(np.diag(G))
    for eps in (0.02, 0.05):
        Lf = np.array([[sd[0], 0.0], [sd[1], eps]])
        assert -nll(Lf @ Lf.T, s2) < r.log_likelihood
    # the fixed effects agree with Stata's to what its stopping point allows
    for name, b in (
        ("w", 0.43933604038073),
        ("x", 0.74730467858834),
        ("_cons", 1.084008435026),
    ):
        assert r.params[name] == pytest.approx(b, rel=1e-5)


@pytest.mark.skipif(
    not (MUS / "mus206vlss.dta").exists(), reason="book data not cached"
)
def test_mixed_book_random_slope_reaches_the_boundary_maximum():
    """Section 6.6: ``mixed pharvis lnhhexp illness || hh: illness, mle
    covariance(unstructured)``. Stata stops at ``e(ll) = -38818.7177244437``
    with atanh(rho) = 7.25 (and iterates without end, "not concave", when
    its tolerances are tightened); sp.mixed stopped at -38818.717804 with
    rho = 0.99996. The maximum has rho = 1."""
    v = _read_mus("mus206vlss", ["pharvis", "lnhhexp", "illness"])
    v = v[~((v.lnhhexp > 2.579681) & (v.lnhhexp < 2.579683))]
    v = v.dropna(subset=["lnhhexp"]).copy()
    v["hh"] = v.groupby("lnhhexp").ngroup() + 1.0
    r = sp.mixed(
        v,
        y="pharvis",
        x_fixed=["lnhhexp", "illness"],
        group="hh",
        x_random=["illness"],
        method="ml",
    )
    stata_ll = -38818.7177244437
    assert r.log_likelihood >= stata_ll
    assert r.log_likelihood - stata_ll < 1e-5
    assert r.variance_components["corr(_cons,illness)"] == 1.0
    nll = _ml_criterion(v, "pharvis", ["lnhhexp", "illness"], "illness", "hh")
    at_stata = -nll(
        _stata_G(-0.104178283717, -4.51077434287, 7.25487641743),
        np.exp(2 * -0.171782299254),
    )
    assert at_stata == pytest.approx(stata_ll, abs=1e-7)
    assert np.max(np.abs(_rank_one_gradient(nll, r._G, r._sigma2))) < 1e-3


# ---------------------------------------------------------------------------
# sp.nls: exponential mean with age and age squared (section 20.4)
# ---------------------------------------------------------------------------


def _nls_data() -> pd.DataFrame:
    rng = np.random.default_rng(13)
    n = 1200
    age = np.round(65 + 25 * rng.uniform(size=n))
    d = (rng.uniform(size=n) < 0.5).astype(float)
    xb = -6.0 + 0.2 * age - 0.0013 * age**2 + 0.2 * d
    y = rng.poisson(np.exp(xb)).astype(float)
    return pd.DataFrame({"y": y, "d": d, "age": age, "age2": age**2})


def _exp_mean_solution(X: np.ndarray, y: np.ndarray, b: np.ndarray):
    """The least-squares solution and HC1 standard errors of ``exp(X b)``
    from the analytic Jacobian, by Gauss-Newton on unit-length columns."""
    for _ in range(25):
        mu = np.exp(X @ b)
        J = mu[:, None] * X
        length = np.sqrt((J * J).sum(axis=0))
        Q, R = np.linalg.qr(J / length)
        b = b + np.linalg.solve(R, Q.T @ (y - mu)) / length
    mu = np.exp(X @ b)
    J = mu[:, None] * X
    e = y - mu
    n, k = J.shape
    length = np.sqrt((J * J).sum(axis=0))
    Q, R = np.linalg.qr(J / length)
    Ri = np.linalg.inv(R)
    bread = (Ri @ Ri.T) / np.outer(length, length)
    V = bread @ ((J * (e**2)[:, None]).T @ J) @ bread * n / (n - k)
    offset = np.sqrt(
        (np.sum((Q.T @ e) ** 2) / k) / ((e @ e - np.sum((Q.T @ e) ** 2)) / (n - k))
    )
    return b, np.sqrt(np.diag(V)), float(e @ e), J, float(offset)


def test_nls_ill_conditioned_exponential_mean_matches_stata():
    """``nl (y = exp({xb: d age age2} + {b0})), vce(robust) eps(1e-12)
    iterate(300)`` on the synthetic data."""
    d = _nls_data()
    _fingerprint(d, 7367902.0)
    r = sp.nls(
        "y ~ exp({d}*d + {age}*age + {age2}*age2 + {b0})",
        d,
        start={"d": 0, "age": 0, "age2": 0, "b0": 0},
        vce="robust",
    )
    stata_b = [
        0.20514739282034,
        0.16657323703634,
        -0.0010848239192806,
        -4.7231489381362,
    ]
    stata_se = [
        0.025543301036132,
        0.04266123798733,
        0.00027563430798084,
        1.6391418861545,
    ]
    assert r.data_info["rss"] == pytest.approx(7175.401100293657, rel=1e-13)
    # Stata's derivatives are forward differences (delta 4e-7): its own
    # numbers sit 2e-7 (coefficients) and 5e-6 (standard errors) from the
    # analytic solution checked below
    assert _rel(r.params, stata_b) < 1e-6
    assert _rel(r.std_errors, stata_se) < 1e-5

    # against the analytic solution, which neither side's finite
    # differences enter
    X = np.column_stack([d[["d", "age", "age2"]].to_numpy(float), np.ones(len(d))])
    b, se, rss, J, offset = _exp_mean_solution(
        X, d.y.to_numpy(float), r.params.to_numpy()
    )
    assert offset < 1e-10
    assert _rel(r.params, b) < 1e-8
    assert _rel(r.std_errors, se) < 1e-8
    # the reported Jacobian is the analytic one (the default step left the
    # age-squared column 4e-4 off)
    assert np.max(np.abs(r.data_info["X"] - J) / np.abs(J).max(axis=0)) < 1e-8
    assert r.model_info["relative_offset"] < 1e-6


def test_nls_well_scaled_problem_keeps_default_steps():
    """Steps shrink only where a parameter moves the function by more than
    its own size per unit; a linear-in-parameters column keeps the default."""
    from statspai.regression.nls import _default_steps, _difference_steps

    x = np.linspace(0.0, 1.0, 50)
    theta = np.array([2.0, 0.5])
    steps = _difference_steps(lambda t: t[0] + t[1] * x, theta)
    np.testing.assert_array_equal(steps, _default_steps(theta))
    # exp(theta * x) with x up to 8100 (an age squared): a unit change of
    # theta multiplies the function by exp(x), and the step is cut to about
    # eps^(1/3) / max(x)
    big = 8100.0 * x
    cut = _difference_steps(lambda t: np.exp(t[0] * big), np.array([1e-4]))
    assert cut[0] < 1e-2 * _default_steps(np.array([1e-4]))[0]


@pytest.mark.skipif(
    not (MUS / "mus220mepsdocvis.dta").exists(), reason="book data not cached"
)
def test_nls_book_exponential_mean():
    """Section 20.4: ``nl (docvis = exp({xb: private medicaid age age2
    educyr actlim totchr} + {constant})), vce(robust)``. sp.nls stopped at
    RSS 169854.54276 with coefficients 1.3e-4 and standard errors 2.9e-3
    from Stata's. Stata's default tolerances leave its own numbers 5e-7
    (coefficients) and 9e-6 (standard errors) from the analytic solution."""
    xl = ["private", "medicaid", "age", "age2", "educyr", "actlim", "totchr"]
    meps = _read_mus("mus220mepsdocvis", ["docvis"] + xl)
    r = sp.nls(
        lambda c, data: np.exp(sum(c[v] * data[v] for v in xl) + c["constant"]),
        meps,
        y="docvis",
        start={**{v: 0.0 for v in xl}, "constant": 0.0},
        vce="robust",
    )
    stata_b = [
        0.1235144310272748,
        0.0856746681310477,
        0.2951152483696959,
        -0.0019481490970529,
        0.0309923873844660,
        0.1916735268560625,
        0.2191967310458037,
        -10.12437901592850,
    ]
    stata_se = [
        0.0395179361442687,
        0.0649935995142569,
        0.0720508605615872,
        0.0004771188957804,
        0.0051191688087384,
        0.0413705468942487,
        0.0151020723694472,
        2.713158756015389,
    ]
    assert _rel(r.params, stata_b) < 1e-6
    assert _rel(r.std_errors, stata_se) < 2e-5
    X = np.column_stack([meps[xl].to_numpy(float), np.ones(len(meps))])
    b, se, rss, _, _ = _exp_mean_solution(
        X, meps.docvis.to_numpy(float), r.params.to_numpy()
    )
    assert r.data_info["rss"] == pytest.approx(rss, rel=1e-13)
    assert _rel(r.params, b) < 1e-7
    assert _rel(r.std_errors, se) < 1e-7


# ---------------------------------------------------------------------------
# sp.fmm: Poisson mixture with an age-squared regressor (section 20.6)
# ---------------------------------------------------------------------------


def _fmm_data() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 1500
    age = np.round(65 + 25 * rng.uniform(size=n))
    d = (rng.uniform(size=n) < 0.4).astype(float)
    c = rng.uniform(size=n) < 0.35
    idx = 0.25 * age - 0.0016 * age**2
    mu = np.where(c, np.exp(-7.6 + idx + 0.2 * d), np.exp(-9.0 + idx - 0.1 * d))
    return pd.DataFrame(
        {"y": rng.poisson(mu).astype(float), "d": d, "age": age, "age2": age**2}
    )


# fmm 2, startvalues(randomid, draws(10) seed(1)) emopts(iterate(100)):
#     poisson y d age age2
# (the default start reaches the same maximum with the classes swapped)
_FMM_STATA_LL = -3676.126021440668
_FMM_STATA_B = {
    "2.Class:_cons": -0.66248561902725,
    "y:1.Class#d": -0.10900044207706,
    "y:2.Class#d": 0.2256449409333,
    "y:1.Class#age": 0.35178296588694,
    "y:2.Class#age": 0.33664923425084,
    "y:1.Class#age2": -0.002303304225296,
    "y:2.Class#age2": -0.0021768269882101,
    "y:1.Class#_cons": -12.672467480395,
    "y:2.Class#_cons": -10.829519015058,
}
_FMM_STATA_SE = {
    "2.Class:_cons": 0.064968384276841,
    "y:1.Class#d": 0.057579858735309,
    "y:2.Class#d": 0.035420769354786,
    "y:1.Class#age": 0.09656594375451,
    "y:2.Class#age": 0.060459087466632,
    "y:1.Class#age2": 0.00062254440170481,
    "y:2.Class#age2": 0.00039154541033572,
    "y:1.Class#_cons": 3.72225799269,
    "y:2.Class#_cons": 2.3211344987698,
}


@pytest.mark.parametrize("seed", [None, 1, 2, 10101])
def test_fmm_poisson_does_not_depend_on_the_seed(seed):
    """Every seed failed with ConvergenceFailure on these data (Newton
    stopped at g'(-H)^-1 g of 5e-4 after 200 steps): the positive-definite
    test and the eigenvalue floor were applied to an information matrix
    whose diagonal spans the units of a constant and of age squared."""
    d = _fmm_data()
    _fingerprint(d, 9148954.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        r = sp.fmm("y ~ d + age + age2", d, k=2, family="poisson", seed=seed)
    assert r.loglik == pytest.approx(_FMM_STATA_LL, abs=1e-8)
    for name, b in _FMM_STATA_B.items():
        assert r.params[name] == pytest.approx(b, rel=1e-6), name
        assert r.std_errors[name] == pytest.approx(_FMM_STATA_SE[name], rel=1e-6), name
    assert r.diagnostics["failed_starts"] == []
    assert r.diagnostics["nr_criterion"] < 1e-10
    # each start is taken to its own maximum: those in the basin of the
    # best one report its log-likelihood, not a point short of it
    assert r.diagnostics["n_best"] >= 2
    close = [ll for ll in r.start_logliks if abs(ll - r.loglik) < 1.0]
    assert max(abs(ll - r.loglik) for ll in close) < 1e-4


def test_fmm_seed_reproduces_and_units_do_not_matter():
    d = _fmm_data()
    kw = dict(k=2, family="poisson", seed=1)
    a = sp.fmm("y ~ d + age + age2", d, **kw)
    b = sp.fmm("y ~ d + age + age2", d, **kw)
    np.testing.assert_array_equal(a.params.to_numpy(), b.params.to_numpy())
    assert a.start_logliks == b.start_logliks
    # age squared in thousands: the same model, the coefficient times 1000
    scaled = d.assign(age2k=d.age2 / 1000.0)
    c = sp.fmm("y ~ d + age + age2k", scaled, **kw)
    assert c.loglik == pytest.approx(a.loglik, abs=1e-8)
    for cls in (1, 2):
        assert c.params[f"y:{cls}.Class#age2k"] == pytest.approx(
            1000.0 * a.params[f"y:{cls}.Class#age2"], rel=1e-6
        )
        assert c.std_errors[f"y:{cls}.Class#age2k"] == pytest.approx(
            1000.0 * a.std_errors[f"y:{cls}.Class#age2"], rel=1e-6
        )


def test_fmm_falls_back_to_the_next_start_and_fails_only_when_all_do(monkeypatch):
    """Newton-Raphson failing from the best start is not the end of the fit
    while other starts are left; with none left it is a refusal."""
    from statspai.regression import _fmm_core as core

    d = _fmm_data()
    real = core.newton
    calls = {"n": 0}

    def first_fails(model, theta, max_iter, tol):
        calls["n"] += 1
        if calls["n"] == 1:
            out = list(real(model, theta, max_iter, tol))
            out[4] = {"nr": 1.0}  # as if the iteration had stalled
            return tuple(out)
        return real(model, theta, max_iter, tol)

    monkeypatch.setattr(core, "newton", first_fails)
    r = sp.fmm("y ~ d + age + age2", d, k=2, family="poisson", seed=1)
    assert r.loglik == pytest.approx(_FMM_STATA_LL, abs=1e-8)
    failed = r.diagnostics["failed_starts"]
    assert len(failed) == 1 and failed[0]["error_type"] == "ConvergenceFailure"

    def always_fails(model, theta, max_iter, tol):
        out = list(real(model, theta, 1, tol))
        out[4] = {"nr": 1.0}
        return tuple(out)

    monkeypatch.setattr(core, "newton", always_fails)
    with pytest.raises(ConvergenceFailure):
        sp.fmm("y ~ d + age + age2", d, k=2, family="poisson", seed=1, n_starts=3)
