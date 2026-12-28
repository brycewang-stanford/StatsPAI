"""``y ~ x - 1`` in sp.qreg, sp.tobit, sp.truncreg, sp.intreg, sp.survreg.

Until 1.67.0 these formulas were fitted with a constant. The references are
R's quantreg, survival and truncreg (``noconst_R.csv``) and Stata 18 with
``noconstant`` (``noconst_Stata.csv``) on ``noconst_data.csv``; generators
``_generate_noconst*.{py,R,do}`` in ``_fixtures``. Stata's ``qreg`` has no
``noconstant``. Every estimator is deterministic and the gate is 1e-6
relative on coefficients, standard errors and log-likelihoods. The one
exception is the standard errors of Stata's ``truncreg``, which carry an error
of up to 1.4e-5 of their own:
``test_truncreg_standard_errors_are_the_analytic_ones``.
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = pathlib.Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "noconst_data.csv")


def _tobit(d, rhs="x1 + x2 - 1", **kw):
    return sp.tobit(d, formula=f"yc ~ {rhs}", ll=0, ul=3, **kw)


def _truncreg(d, rhs="x1 + x2 - 1", **kw):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "truncreg: dropped")
        return sp.truncreg(d, formula=f"y ~ {rhs}", ll=0, **kw)


def _intreg(d, rhs="x1 + x2 - 1", **kw):
    return sp.intreg(d, formula=f"lo + hi ~ {rhs}", **kw)


def _survreg(d, dist, rhs="x1 + x2 - 1", **kw):
    return sp.survreg(f"t ~ {rhs}", d, event="event", dist=dist, **kw)


FITS = {
    "tobit": _tobit,
    "tobit_factor": lambda d: _tobit(d, "C(g) + x1 - 1"),
    "tobit_robust": lambda d: _tobit(d, vce="robust"),
    "tobit_cluster": lambda d: _tobit(d, cluster="id"),
    "truncreg": _truncreg,
    "truncreg_robust": lambda d: _truncreg(d, robust="robust"),
    "intreg": _intreg,
    "intreg_cluster": lambda d: _intreg(d, cluster="id"),
    "intreg_het": lambda d: _intreg(d, het=["x2"]),
    "survreg_factor": lambda d: _survreg(d, "weibull", "C(g) + x1 - 1"),
    "survreg_weibull_ph": lambda d: _survreg(d, "weibull", metric="ph"),
    "survreg_weibull_cluster": lambda d: _survreg(d, "weibull", cluster="id"),
    **{
        f"survreg_{f}": (lambda d, f=f: _survreg(d, f))
        for f in (
            "weibull",
            "exponential",
            "lognormal",
            "loglogistic",
            "gompertz",
            "ggamma",
        )
    },
    **{
        f"qreg_{kind}_{tau:g}": (
            lambda d, kind=kind, tau=tau: sp.qreg(
                d, "y ~ x1 + x2 - 1", quantile=tau, vce=kind
            )
        )
        for kind in ("nid", "ker")
        for tau in (0.25, 0.5, 0.8)
    },
    "qreg_factor": lambda d: sp.qreg(d, "y ~ C(g) + x1 - 1", vce="nid"),
}


def _loglik(fit) -> float:
    info = {**fit.model_info, **(getattr(fit, "diagnostics", None) or {})}
    for key in ("ll_log_time", "log_likelihood"):
        if key in info:
            return float(info[key])
    raise KeyError("log-likelihood")


def _reference(program: str) -> pd.DataFrame:
    ref = pd.read_csv(FIX / f"noconst_{program}.csv")
    # Stata prints the omitted constant of tobit as a zero
    return ref[~((ref.b == 0) & (ref.se == 0))]


def _ours(fit, terms) -> tuple:
    """Our estimates in the order and on the scale of the reference."""
    b, se = fit.params, fit.std_errors
    slopes = [n for n in b.index if n in ("x1", "x2") or n.startswith("C(g)")]
    out_b, out_se, i = [], [], 0
    for term in terms:
        tail = term.split(":", 1)[-1]
        if term == "/var(e.yc)":
            s = b["sigma"]
            out_b.append(s**2), out_se.append(2 * s * se["sigma"])
        elif term == "/sigma":
            s = np.exp(b["ln_sigma"])
            out_b.append(s), out_se.append(s * se["ln_sigma"])
        elif term == "sigma":  # R truncreg
            s = np.exp(b["ln_sigma"])
            out_b.append(s), out_se.append(s * se["ln_sigma"])
        elif term.startswith("lnsigma:") and "sigma" in b.index:
            out_b.append(np.log(b["sigma"])), out_se.append(se["sigma"] / b["sigma"])
        elif term.startswith("lnsigma:"):
            name = "lnsigma:Intercept" if tail == "_cons" else term
            out_b.append(b[name]), out_se.append(se[name])
        elif term in ("/lnsigma", "/lngamma", "log(sigma)"):
            if "sigma" in b.index:
                out_b.append(np.log(b["sigma"]))
                out_se.append(se["sigma"] / b["sigma"])
            else:
                out_b.append(b["log(sigma)"]), out_se.append(se["log(sigma)"])
        elif term == "/ln_p":
            name, sign = ("ln_p", 1) if "ln_p" in b.index else ("log(sigma)", -1)
            out_b.append(sign * b[name]), out_se.append(se[name])
        elif term in ("/gamma", "/kappa"):
            out_b.append(b[term[1:]]), out_se.append(se[term[1:]])
        else:
            out_b.append(b[slopes[i]]), out_se.append(se[slopes[i]])
            i += 1
    assert i == len(slopes)
    return np.array(out_b), np.array(out_se)


def _compare(program: str, case: str, d: pd.DataFrame, se_tol: float = 1e-6) -> None:
    ref = _reference(program)
    ref = ref[ref.case == case]
    ll = ref[ref.term == "loglik"]
    ref = ref[ref.term != "loglik"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".*lternate solutions")
        fit = FITS[case](d)
    b, se = _ours(fit, list(ref.term))
    np.testing.assert_allclose(b, ref.b.to_numpy(), rtol=1e-6)
    np.testing.assert_allclose(se, ref.se.to_numpy(), rtol=se_tol)
    if len(ll):
        ours = _loglik(fit)
        if program == "R" and case.startswith("survreg"):
            ours = float(fit.model_info["ll"])  # R's is the density of t
        assert ours == pytest.approx(float(ll.b.iloc[0]), rel=1e-6)
    assert not {"Intercept", "_cons"} & set(fit.params.index)


@pytest.mark.parametrize("case", sorted(_reference("R").case.unique()))
def test_matches_R(data, case):
    _compare("R", case, data)


@pytest.mark.parametrize("case", sorted(_reference("Stata").case.unique()))
def test_matches_Stata(data, case):
    _compare("Stata", case, data, se_tol=2e-5 if "truncreg" in case else 1e-6)


def test_truncreg_standard_errors_are_the_analytic_ones(data):
    """Second derivatives by hand: ours agree to 1e-10, Stata's to 1.4e-5."""
    d = data[data.y > 0]
    X, y = d[["x1", "x2"]].to_numpy(), d.y.to_numpy()
    b = _truncreg(data).params.to_numpy(float)
    s, xb = np.exp(b[2]), X @ b[:2]
    z, w = (y - xb) / s, xb / s
    mills = np.exp(-0.5 * w**2 - 0.5 * np.log(2 * np.pi) - special.log_ndtr(w))
    slope = -mills * (mills + w)
    score = np.column_stack([X * ((z - mills) / s)[:, None], z**2 - 1 + mills * w])
    H = np.empty((3, 3))
    H[:2, :2] = (X * ((-1 - slope) / s**2)[:, None]).T @ X
    H[:2, 2] = H[2, :2] = X.T @ ((-2 * z + mills + slope * w) / s)
    H[2, 2] = np.sum(-2 * z**2 - slope * w**2 - mills * w)
    V, n = np.linalg.inv(-H), len(d)
    sandwich = V @ (score.T @ score) @ V * n / (n - 1)
    stata = _reference("Stata")
    for case, exact in (("truncreg", V), ("truncreg_robust", sandwich)):
        exact_se = np.sqrt(np.diag(exact))
        np.testing.assert_allclose(
            FITS[case](data).std_errors.to_numpy(float), exact_se, rtol=1e-10
        )
        theirs = stata[(stata.case == case) & (stata.term != "loglik")].se.to_numpy()
        gap = np.max(np.abs(theirs[:2] / exact_se[:2] - 1))
        assert 1e-6 < gap < 2e-5


@pytest.mark.parametrize(
    "fit",
    [
        lambda d, rhs: sp.qreg(d, f"y ~ {rhs}", vce="nid"),
        lambda d, rhs: _tobit(d, rhs),
        lambda d, rhs: _truncreg(d, rhs),
        lambda d, rhs: _intreg(d, rhs),
        lambda d, rhs: _intreg(d, rhs, het=["x2"]),
        lambda d, rhs: _survreg(d, "weibull", rhs),
        lambda d, rhs: _survreg(d, "loglogistic", rhs, frailty="gamma"),
        lambda d, rhs: _survreg(d, "weibull", rhs, ancillary=["x2"]),
    ],
    ids=["qreg", "tobit", "truncreg", "intreg", "het", "aft", "frailty", "ancillary"],
)
def test_a_column_of_ones_is_the_constant(data, fit):
    """``y ~ ones + x - 1`` and ``y ~ x`` are the same model."""
    d = data.assign(ones=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain, spelled = fit(d, "x1 + x2"), fit(d, "ones + x1 + x2 - 1")
    np.testing.assert_allclose(
        spelled.params.to_numpy(float), plain.params.to_numpy(float), rtol=1e-6
    )
    np.testing.assert_allclose(
        spelled.std_errors.to_numpy(float), plain.std_errors.to_numpy(float), rtol=1e-6
    )


@pytest.mark.parametrize("fit", [_tobit, _intreg])
def test_predict_new_rows_without_a_constant(data, fit):
    res = fit(data)
    new = data[["x1", "x2"]].head(7)
    np.testing.assert_allclose(
        np.asarray(res.predict(new), float),
        new.to_numpy() @ res.params[["x1", "x2"]].to_numpy(float),
        rtol=1e-12,
    )


def test_truncreg_predicts_without_a_constant(data):
    res = _truncreg(data)
    new = data[["x1", "x2"]].head(7)
    np.testing.assert_allclose(
        np.asarray(res.predict(new), float),
        new.to_numpy() @ res.params[["x1", "x2"]].to_numpy(float),
        rtol=1e-12,
    )


def test_what_still_needs_a_constant(data):
    with pytest.raises(MethodIncompatibility, match="scls"):
        sp.tobit(data, formula="yc ~ x1 - 1", ll=0, method="scls")
    with pytest.raises(MethodIncompatibility, match="lognormal-frailty"):
        _survreg(data, "weibull", frailty="lognormal", shared="id")
    fit = _tobit(data)
    with pytest.raises(MethodIncompatibility, match="no constant"):
        sp.fitstat(fit)
    with pytest.raises(MethodIncompatibility, match="no constant"):
        sp.cmtest(fit)
    with pytest.raises(MethodIncompatibility, match="no constant"):
        sp.cmtest(_survreg(data, "weibull"))


@pytest.mark.parametrize("rhs", ["0", "-1"])
def test_nothing_to_estimate_is_refused(data, rhs):
    with pytest.raises(MethodIncompatibility, match="neither a constant"):
        sp.qreg(data, f"y ~ {rhs}")
