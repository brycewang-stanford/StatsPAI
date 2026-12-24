"""Everyday options of the discrete, count, truncated and system estimators.

``sp.ologit`` / ``oprobit`` / ``mlogit`` / ``clogit`` / ``zip_model`` /
``zinb`` / ``hurdle`` / ``truncreg`` / ``betareg`` / ``biprobit`` / ``liml`` /
``sureg`` on ``_fixtures/ldv2_options_data.csv`` (960 rows; written by
``_generate_ldv2_options_data.py``) against

* Stata 18 (``_generate_ldv2_options_Stata.do``): every reported coefficient
  with its standard error, z or t statistic, p-value and confidence limits,
  model-based, ``vce(robust)`` and ``vce(cluster gc)``, and the model-based
  limits again at ``level(90)``;
* R 4.5.2 (``_generate_ldv2_options_R.R``): ordinal 2025.12.29, mlogit 2.0.0,
  survival 3.8.3, pscl 1.5.9, systemfit 1.1.30, sandwich 3.1.1, ivmodel 1.9.1.

Budgets. Estimates, standard errors and test statistics: 1e-6 relative.
Limits: 1e-6 of ``|limit| + SE`` (a limit can be near zero). A p-value is
``2 Phi(-|z|)``, whose relative error is about ``1 + z^2`` times that of
``z``, so it is held to ``1e-6 (1 + z^2)``. Wider budgets, each with its
mechanism, are in ``SE_BUDGET`` and ``R_BUDGET``.
"""

from __future__ import annotations

import pathlib
import warnings
from functools import lru_cache
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility

from ._intervals import coefficients, every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(
    logit=None,
    probit=None,
    poisson=None,
    nbreg=None,
    glm=None,
    ologit=None,
    oprobit=None,
    mlogit=None,
    clogit=None,
    truncreg=None,
    betareg=None,
    biprobit=None,
    heckman=None,
    tobit=None,
    ppmlhdfe=None,
    qreg=coefficients,
)

FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-6
I = "Intercept"  # noqa: E741

#: Stata's truncreg stops with a gradient of 2e-7 that no tolerance removes
#: (two-sided truncation: SEs up to 1.9e-6 from ours); that ours is the
#: maximum is shown by ``test_truncreg_solves_the_likelihood_equations`` and,
#: for every ``vce()``, in ``test_truncreg_vce_parity.py``.
SE_BUDGET = {"trunc_both": 2e-6}


@lru_cache(maxsize=None)
def _data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "ldv2_options_data.csv")
    # groups 6, 12, ... have no positive outcome and are dropped
    d["yone"] = d["choice"] * (d["grp"] % 6 != 0)
    d["dup"] = 2 * d["x1"]
    return d


@lru_cache(maxsize=None)
def _refs(name: str) -> Dict[str, pd.DataFrame]:
    table = pd.read_csv(FIX / f"ldv2_options_{name}.csv")
    for c in table.columns[2:]:  # ".b": Stata's missing p-value of a cutpoint
        table[c] = pd.to_numeric(table[c], errors="coerce")
    return {k: v.set_index("term") for k, v in table.groupby("key")}


# ------------------------------------------------- Stata's labels to ours
def _bare(t: str) -> str:
    return t.split(":", 1)[-1]


def _plain(t: str) -> str:
    return I if _bare(t) == "_cons" else _bare(t)


def _mlogit(t: str) -> str:
    return "[{}]{}".format(*t.split(":"))


def _cmclogit(t: str) -> str:
    eq = t.split(":")[0]
    return _plain(t) if eq == "alt" else f"{eq}:{_plain(t)}"


def _inflated(t: str) -> str:
    if t == "/lnalpha":
        return "ln_alpha"
    return ("inflate:" if t.startswith("inflate:") else "") + _plain(t)


def _count(t: str) -> str:
    special_ = {"/lnalpha": "ln_alpha", "/lndelta": "ln_delta"}
    return special_.get(t) or "count:" + _plain(t)


def _beta(t: str) -> str:
    if t == "scale:_cons":
        return "_cons_phi"
    return f"phi_{_bare(t)}" if t.startswith("scale:") else _plain(t)


def _system(t: str) -> str:
    return f"{t.split(':')[0]}:{_plain(t)}"


def _biprobit(t: str) -> str:
    return f"eq{t[1]}:{_plain(t)}"


Fit = Callable[..., Any]
CNS = ["[2]x1 = [3]x1", "[3]_cons + [2]_cons = 0.5"]


def _liml(z, **fixed) -> Fit:
    fixed.setdefault("x_endog", ["endo"])
    return lambda **k: sp.liml(data=_data(), y="yiv", x_exog=["x1"], z=z, **fixed, **k)


def _cases() -> Dict[str, Any]:
    d = _data()
    z3 = ["z1", "z2", "z3"]
    cl = {"data": d, "group": "grp"}
    hur = "yzn ~ x1 + x2 | z1"
    out: Dict[str, Any] = {
        "ologit": (lambda **k: sp.ologit("yo ~ x1 + x2", d, **k), _bare),
        "oprobit": (lambda **k: sp.oprobit("yo ~ x1 + x2", d, **k), _bare),
        "mlogit_b1": (lambda **k: sp.mlogit("ym ~ x1 + x2", d, **k), _mlogit),
        "mlogit_b3": (
            lambda **k: sp.mlogit("ym ~ x1 + x2", d, base_value=3, **k),
            _mlogit,
        ),
        "mlogit_def": (
            lambda **k: sp.mlogit("ym ~ x1 + x2", d, base="most_frequent", **k),
            _mlogit,
        ),
        "mlogit_rrr": (
            lambda **k: sp.mlogit("ym ~ x1 + x2", d, rrr=True, **k),
            _mlogit,
        ),
        "mlogit_cns": (
            lambda **k: sp.mlogit("ym ~ x1 + x2", d, constraints=CNS, **k),
            _mlogit,
        ),
        "clogit_one": (lambda **k: sp.clogit("choice ~ x1 + x2", **cl, **k), _plain),
        "clogit_multi": (lambda **k: sp.clogit("yk ~ x1 + x2", **cl, **k), _plain),
        "clogit_drop": (lambda **k: sp.clogit("yone ~ x1 + x2", **cl, **k), _plain),
        "cmclogit": (
            lambda **k: sp.clogit(
                "choice ~ x1 + x2", alt="alt", case_vars=["inc"], **cl, **k
            ),
            _cmclogit,
        ),
        "cmclogit_b3": (
            lambda **k: sp.clogit(
                "choice ~ x1 + x2",
                alt="alt",
                case_vars=["inc"],
                base=3,
                **cl,
                **k,
            ),
            _cmclogit,
        ),
        "cmclogit_nocons": (
            lambda **k: sp.clogit(
                "choice ~ x1 + x2", alt="alt", alt_constants=False, **cl, **k
            ),
            _cmclogit,
        ),
        "zip": (
            lambda **k: sp.zip_model("yz ~ x1 + x2", d, inflate=["z1"], **k),
            _inflated,
        ),
        "zip_cons": (
            lambda **k: sp.zip_model("yz ~ x1 + x2", d, inflate=["1"], **k),
            _inflated,
        ),
        "zinb": (
            lambda **k: sp.zinb("yzn ~ x1 + x2", d, inflate=["z1"], **k),
            _inflated,
        ),
        "zinb_cons": (
            lambda **k: sp.zinb("yzn ~ x1 + x2", d, inflate=["1"], **k),
            _inflated,
        ),
        "hurdle_zero": (
            lambda **k: sp.hurdle("yz ~ x1 + x2", d, **k),
            lambda t: "hurdle:" + _plain(t),
        ),
        "hurdle_zeron": (
            lambda **k: sp.hurdle(hur, d, count_model="negbin", **k),
            lambda t: "hurdle:" + _plain(t),
        ),
        "hurdle_pois": (lambda **k: sp.hurdle("yz ~ x1 + x2", d, **k), _count),
        "hurdle_nb2": (
            lambda **k: sp.hurdle(hur, d, count_model="negbin", **k),
            _count,
        ),
        "hurdle_nb1": (lambda **k: sp.hurdle(hur, d, count_model="nb1", **k), _count),
        "trunc_left": (
            lambda **k: sp.truncreg(d, "yt", ["x1", "x2"], ll=0, **k),
            _plain,
        ),
        "trunc_right": (
            lambda **k: sp.truncreg(d, "yt", ["x1", "x2"], ul=2.5, **k),
            _plain,
        ),
        "trunc_both": (
            lambda **k: sp.truncreg(d, "yt", ["x1", "x2"], ll=0, ul=2.5, **k),
            _plain,
        ),
        "bipr": (
            lambda **k: sp.biprobit(d, "b1", "b2", ["x1"], ["x2", "z1"], **k),
            _biprobit,
        ),
        "liml_over": (_liml(z3, small=False), _plain),
        "liml_over_small": (_liml(z3), _plain),
        "liml_just": (_liml(["z1"], small=False), _plain),
        "liml_just_small": (_liml(["z1"]), _plain),
        "liml_two": (_liml(z3, x_endog=["endo", "x2"], small=False), _plain),
        "liml_two_small": (_liml(z3, x_endog=["endo", "x2"]), _plain),
    }
    for link in ("logit", "probit", "cloglog", "loglog"):
        for tag, z in (("", None), ("_z", ["z1"])):
            out[f"beta_{link}{tag}"] = (
                lambda link=link, z=z, **k: sp.betareg(
                    d, "yf", ["x1", "x2"], z=z, link=link, **k
                ),
                _beta,
            )
    for a in (1, 4):
        out[f"fuller{a}"] = (_liml(z3, fuller=a, small=False), _plain)
        out[f"fuller{a}small"] = (_liml(z3, fuller=a), _plain)
    return out


CASES = _cases()
VCE = {
    "oim": {},
    "oim_l90": {"alpha": 0.10},
    "robust": {"vce": "robust"},
    "cluster": {"vce": "cluster gc"},
}
#: rows of Stata's table that are transforms of a coefficient listed above
SKIP = ("_diparm", "/athrho", "/sigma")


@lru_cache(maxsize=None)
def _fit(case: str, vce: str) -> Any:
    kw = VCE[vce] if vce in VCE else {"robust": vce}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CASES[case][0](**kw)


def _limits(fit: Any):
    if hasattr(fit, "conf_int_lower"):
        return fit.conf_int_lower, fit.conf_int_upper
    ci = fit.conf_int()
    return ci.iloc[:, 0], ci.iloc[:, 1]


def _check(
    fit: Any,
    ref: pd.DataFrame,
    name: Callable[[str], str],
    *,
    rtol: float = RTOL,
    interval: bool = True,
) -> None:
    ref = ref[[not t.startswith(SKIP) for t in ref.index]]
    terms = [name(t) for t in ref.index]
    assert len(set(terms)) == len(terms) > 0

    def ours(v: Any) -> np.ndarray:
        return pd.Series(v, index=fit.params.index)[terms].to_numpy(dtype=float)

    b, se = ref["b"].to_numpy(), ref["se"].to_numpy()
    np.testing.assert_allclose(ours(fit.params), b, rtol=RTOL)
    np.testing.assert_allclose(ours(fit.std_errors), se, rtol=rtol)
    if not interval:
        return
    lo, hi = _limits(fit)
    for mine, col in ((lo, "ll"), (hi, "ul")):
        gap = np.abs(ours(mine) - ref[col].to_numpy())
        assert np.all(gap <= rtol * (ref[col].abs().to_numpy() + se)), (col, gap)
    shown = ref["p"].notna().to_numpy()  # Stata prints none for a cutpoint
    z, p = ref["z"].to_numpy()[shown], ref["p"].to_numpy()[shown]
    np.testing.assert_allclose(ours(fit.tvalues)[shown], z, rtol=2 * rtol)
    gap = np.abs(ours(fit.pvalues)[shown] - p)
    assert np.all(gap <= 2 * rtol * (1 + z**2) * p + 1e-300), gap / p


def _rescaled(
    ref: pd.DataFrame, factor: float, df: float = np.inf, ratio: bool = False
) -> pd.DataFrame:
    """Stata's own table under a standard error ``factor`` times its own.

    The half width of the printed interval and the printed statistic scale
    with the standard error (on the log scale for relative risks); the
    p-value follows from the statistic under ``df``, which has to reproduce
    the p-values Stata printed before it is used.
    """
    out = ref[[not t.startswith(SKIP) for t in ref.index]].copy()
    shown = out["p"].notna()
    np.testing.assert_allclose(
        2 * stats.t.sf(out.loc[shown, "z"].abs(), df),
        out.loc[shown, "p"],
        rtol=1e-8,
        atol=1e-300,
    )
    lo, hi, b = out["ll"], out["ul"], out["b"]
    if ratio:
        lo, hi, b = np.log(lo), np.log(hi), np.log(b)
    half = (hi - lo) / 2 * factor
    out["ll"], out["ul"] = b - half, b + half
    if ratio:
        out["ll"], out["ul"] = np.exp(out["ll"]), np.exp(out["ul"])
    out["se"] = out["se"] * factor
    out["z"] = out["z"] / factor
    out.loc[shown, "p"] = 2 * stats.t.sf(out.loc[shown, "z"].abs(), df)
    return out


# --------------------------------------------------------------------- Stata
def _is_hurdle_count(case: str) -> bool:
    return case.startswith("hurdle_") and not case.startswith("hurdle_zero")


def _robust_n_factor(case: str, fit: Any) -> float:
    """Ours / Stata's ``vce(robust)`` factor, both of the form n / (n - 1).

    The count part of a hurdle model is fitted by ``tpoisson`` / ``tnbreg`` on
    the positive outcomes, so Stata's ``n`` there is their number; the joint
    hurdle likelihood has all rows.
    """
    if not _is_hurdle_count(case):
        return 1.0
    n = fit.data_info["nobs"]
    n_pos = n - fit.model_info["n_zeros"]
    return float(np.sqrt((n / (n - 1)) / (n_pos / (n_pos - 1))))


@pytest.mark.parametrize("vce", list(VCE))
@pytest.mark.parametrize("case", list(CASES))
def test_table_matches_stata(case, vce):
    key = f"{case}_{vce}"
    if key not in _refs("Stata"):
        assert case.startswith("fuller") and vce == "oim_l90"
        return
    fit = _fit(case, vce)
    factor = _robust_n_factor(case, fit) if vce == "robust" else 1.0
    ref = _refs("Stata")[key]
    _check(
        fit,
        ref if factor == 1.0 else _rescaled(ref, factor),
        CASES[case][1],
        rtol=SE_BUDGET.get(case, RTOL),
    )


@pytest.mark.parametrize("vce", ["robust", "cluster"])
@pytest.mark.parametrize("case", [c for c in CASES if _is_hurdle_count(c)])
def test_hurdle_ssc_stata_is_tpoisson_on_the_positives(case, vce):
    """``ssc='stata'``: SE, z, p-value and limits of the count part, as
    tpoisson / tnbreg, vce() on the positive outcomes prints them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = CASES[case][0](**VCE[vce], ssc="stata")
    _check(
        fit,
        _refs("Stata")[f"{case}_{vce}"],
        CASES[case][1],
        rtol=SE_BUDGET.get(case, RTOL),
    )
    # the zero part is untouched
    joint = _fit(case, vce)
    hurdle = [c for c in fit.params.index if c.startswith("hurdle_")]
    np.testing.assert_allclose(fit.std_errors[hurdle], joint.std_errors[hurdle])


@pytest.mark.parametrize("vce", ["hc0", "hc1"])
@pytest.mark.parametrize("case", [c for c in CASES if "small" not in c])
def test_hc0_and_hc1_are_statas_robust_with_another_factor(case, vce):
    """Stata's ML ``vce(robust)`` is n / (n - 1) times the plain sandwich;
    hc0 has no factor and hc1 n / (n - k). ``ivregress`` without ``small`` has
    none to begin with. n counts score contributions: groups for clogit."""
    fit = _fit(case, vce)
    n = fit.model_info.get("n_groups") or fit.nobs
    k = fit.data_info.get("n_params") or len(fit.params)
    if case.startswith(("liml", "fuller")):
        factor = 1.0  # small=False: neither spelling carries a factor
    else:
        factor = _robust_n_factor(case, fit) * np.sqrt((n - 1) / n)
        if vce == "hc1":
            factor *= np.sqrt(n / (n - k))
    ref = _refs("Stata")[f"{case}_robust"]
    _check(
        fit,
        _rescaled(ref, float(factor), ratio=case == "mlogit_rrr"),
        CASES[case][1],
        rtol=SE_BUDGET.get(case, RTOL),
    )


@pytest.mark.parametrize(
    "case", ["liml_over", "liml_just", "liml_two", "fuller1", "fuller4"]
)
def test_liml_hc0_under_small_has_no_factor(case):
    """The standard error of ``vce(robust)`` without ``small`` on the t(N - K)
    that ``vce(robust) small`` prints."""
    name = case + ("_small" if case.startswith("liml") else "small")
    small = _refs("Stata")[f"{name}_robust"]
    fit = _fit(name, "hc0")
    ref = _refs("Stata")[f"{case}_robust"]
    factor = (ref["se"] / small["se"]).to_numpy()
    np.testing.assert_allclose(factor, factor[0], rtol=1e-9)
    df = fit.nobs - len(fit.params)
    _check(fit, _rescaled(small, float(factor[0]), df=df), _plain)


@pytest.mark.parametrize("vce", list(VCE))
def test_clogit_when_no_group_has_to_be_dropped(vce):
    """Several positives per group, on the rows Stata's ``e(sample)`` keeps:
    the groups without variation in the outcome add nothing, so the
    reference is Stata's fit on all rows."""
    d = _data()
    share = d.groupby("grp")["yk"].transform("mean")
    kept = d[(share > 0) & (share < 1)]
    fit = sp.clogit("yk ~ x1 + x2", data=kept, group="grp", **VCE[vce])
    assert fit.model_info["n_groups_dropped"] == 0
    assert fit.model_info["n_groups_multiple_positive"] > 0
    _check(fit, _refs("Stata")[f"clogit_multi_{vce}"], _plain)


def test_samples_match_stata():
    ref = _refs("Stata")
    fit = _fit("clogit_multi", "oim")
    dropped = ref["clogit_multi_dropped"].loc["n"]
    assert fit.model_info["n_groups_dropped"] == dropped["b"]
    assert fit.model_info["n_obs_dropped"] == dropped["N"]
    for case in ("clogit_one", "clogit_multi", "clogit_drop", "trunc_both", "zip"):
        assert _fit(case, "oim").nobs == ref[f"{case}_oim"]["N"].iloc[0]


def test_ancillary_parameters_match_nlcom():
    """ln sigma of truncreg and rho of biprobit, with the Wald limits of the
    parameter itself. Stata's biprobit prints limits for rho that are the
    tanh of athrho's; ours are ``rho -+ z se(rho)``, which is ``nlcom``."""
    ref = _refs("Stata")
    _check(_fit("trunc_left", "oim"), ref["trunc_left_lnsigma"], _bare)
    for vce in ("oim", "robust", "cluster"):
        _check(_fit("bipr", vce), ref[f"bipr_rho_{vce}"], _bare)


def test_truncreg_solves_the_likelihood_equations():
    """Analytic score and Hessian, derived here, at the reported estimate."""
    d = _data()
    d = d[(d.yt > 0) & (d.yt < 2.5)]
    fit = _fit("trunc_both", "oim")
    X = np.column_stack([np.ones(len(d)), d.x1, d.x2])
    b, ls = fit.params.to_numpy()[:3], float(fit.params["ln_sigma"])
    s, xb = np.exp(ls), X @ b
    z, u, w = (d.yt.to_numpy() - xb) / s, (2.5 - xb) / s, -xb / s

    def phi(v):
        return np.exp(-v * v / 2) / np.sqrt(2 * np.pi)

    fu, fw = phi(u), phi(w)
    P = special.ndtr(u) - special.ndtr(w)
    # P and its derivatives in (x'b, ln sigma)
    Px, Pl = -(fu - fw) / s, -(u * fu - w * fw)
    Pxx = -(u * fu - w * fw) / s**2
    Pxl = ((fu - fw) - (u**2 * fu - w**2 * fw)) / s
    Pll = (u * fu - w * fw) - (u**3 * fu - w**3 * fw)
    S = np.column_stack([X * (z / s - Px / P)[:, None], z**2 - 1 - Pl / P])
    hxx = -1 / s**2 - Pxx / P + (Px / P) ** 2
    hxl = -2 * z / s - Pxl / P + Px * Pl / P**2
    hll = -2 * z**2 - Pll / P + (Pl / P) ** 2
    H = np.zeros((4, 4))
    H[:3, :3] = (X * hxx[:, None]).T @ X
    H[:3, 3] = H[3, :3] = X.T @ hxl
    H[3, 3] = hll.sum()
    V = np.linalg.inv(-H)
    se = np.sqrt(np.diag(V))
    np.testing.assert_array_less(np.abs(V @ S.sum(axis=0)) / se, 1e-9)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=1e-9)


# --------------------------------------------------------------------- sureg
EQ = {
    "s1": ("s1", ["x1", "z1"]),
    "s2": ("s2", ["x2", "z1"]),
    "s3": ("s3", ["x1", "z2", "z3"]),
}
SUR_CNS = ["[s1]x1 = [s3]x1", "[s2]x2 + [s2]z1 = 0.4"]


@pytest.mark.parametrize("dfk", [False, True])
@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("method", ["fgls", "iterative"])
def test_sureg_matches_stata(method, constrained, small, dfk):
    fit = sp.sureg(
        EQ,
        _data(),
        method=method,
        small=small,
        dfk=dfk,
        constraints=SUR_CNS if constrained else None,
    )
    key = ("i" if method == "iterative" else "") + "sur" + ("c" if constrained else "")
    key += "_" + ("small" if small else "") + ("dfk" if dfk else "")
    _check(fit, _refs("Stata")[key], _system)
    if not (small or dfk):
        i = 1 + (method == "iterative") + 2 * constrained
        chi2 = _refs("Stata")[f"bp{i}"].loc["chi2", "b"]
        assert fit.breusch_pagan["chi2"] == pytest.approx(chi2, rel=RTOL)


def test_sureg_level_and_ols():
    _check(sp.sureg(EQ, _data(), alpha=0.1), _refs("Stata")["sur_l90"], _system)
    fit = sp.sureg(EQ, _data(), method="ols")
    for eq in EQ:  # regress, equation by equation
        ref = _refs("Stata")[f"ols_{eq}"]
        _check(fit, ref, lambda t, eq=eq: f"{eq}:{_plain(t)}", interval=False)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e6])
@pytest.mark.parametrize("constrained", [False, True])
def test_iterated_sureg_does_not_depend_on_the_units(scale, constrained):
    """The stopping rule was an absolute change of the residual covariance:
    outcomes in small units got the two-step estimate."""
    d = _data().copy()
    d[["s1", "s2", "s3"]] *= scale
    cns = [SUR_CNS[0]] if constrained else None
    fit = sp.sureg(EQ, d, method="iterative", constraints=cns)
    base = sp.sureg(EQ, _data(), method="iterative", constraints=cns)
    np.testing.assert_allclose(fit.params / scale, base.params, rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors / scale, base.std_errors, rtol=1e-9)


def test_sureg_says_when_it_did_not_converge_and_refuses_unknown_methods():
    for cns in (None, SUR_CNS):
        with pytest.warns(ConvergenceWarning, match="did not settle"):
            sp.sureg(EQ, _data(), method="iterative", maxiter=2, constraints=cns)
    with pytest.raises(MethodIncompatibility, match="not recognised"):
        sp.sureg(EQ, _data(), method="isure")


# -------------------------------------------------------- repeated regressors
OMIT: Dict[str, Any] = {
    "sureg": (
        lambda d: sp.sureg({"s1": ("s1", ["x1", "dup", "z1"]), "s2": EQ["s2"]}, d),
        _system,
        ["s1:dup"],
    ),
    "biprobit": (
        lambda d: sp.biprobit(d, "b1", "b2", ["x1", "dup"], ["x2"]),
        _biprobit,
        ["eq1:dup"],
    ),
    "truncreg": (
        lambda d: sp.truncreg(d, "yt", ["x1", "dup"], ll=0),
        _plain,
        ["dup"],
    ),
    "betareg": (
        lambda d: sp.betareg(d, "yf", ["x1", "dup"], z=["z1"]),
        _beta,
        ["dup"],
    ),
    # inc is constant within every group
    "clogit": (
        lambda d: sp.clogit("choice ~ x1 + dup + inc", d, group="grp"),
        _plain,
        ["dup", "inc"],
    ),
}


@pytest.mark.parametrize("name", list(OMIT))
def test_a_dependent_regressor_is_omitted_as_in_stata(name):
    """Before 2026-12-23: NaN or arbitrary standard errors, no message; clogit
    split the coefficient (0.161 and 0.323, SE 0.018 for x1, where Stata has
    0.807 and 0.091)."""
    call, names, omitted = OMIT[name]
    with pytest.warns(UserWarning, match="omitted"):
        fit = call(_data())
    assert [o["variable"] for o in fit.model_info["omitted"]] == omitted
    _check(fit, _refs("Stata")[f"omit_{name}"], names)


def test_clogit_omission_reaches_predict_and_the_alternatives_design():
    d = _data()
    kw = dict(group="grp", alt="alt", case_vars=["inc"])
    with pytest.warns(UserWarning, match="omitted"):
        fit = sp.clogit("choice ~ x1 + dup + x2", d, **kw)
    base = sp.clogit("choice ~ x1 + x2", d, **kw)
    np.testing.assert_allclose(fit.params, base.params, rtol=1e-9)
    np.testing.assert_allclose(fit.predict(d.head(40)), base.predict(d.head(40)))
    with pytest.raises(MethodIncompatibility, match="no regressor varies"):
        sp.clogit("choice ~ inc", d, group="grp")


def test_precision_equation_omits_a_repeated_regressor():
    with pytest.warns(UserWarning, match="precision equation"):
        fit = sp.betareg(_data(), "yf", ["x1", "x2"], z=["x1", "dup"])
    assert [o["variable"] for o in fit.model_info["omitted"]] == ["phi_dup"]
    assert np.all(fit.std_errors > 0)


# ------------------------------------------------------------------------- R
def _r_ordered(t: str) -> str:
    return f"/cut{t[0]}" if "|" in t else t


def _r_plain(t: str) -> str:
    return I if t == "(Intercept)" else t


def _r_mlogit(t: str) -> str:
    v, j = t.split(":")
    return f"[{j}]{'_cons' if v == '(Intercept)' else v}"


def _r_counts(zero: str, count: str) -> Callable[[str], str]:
    def name(t: str) -> str:
        eq, v = t.split("_", 1)
        return (zero if eq == "zero" else count) + _r_plain(v)

    return name


def _r_system(t: str) -> str:
    eq, v = t.split("_", 1)
    return f"{eq}:{_r_plain(v)}"


#: pscl reports optim's finite-difference Hessian: SEs up to 7e-7 from ours
R_BUDGET = {"zip": 2e-6, "hurdle_pois": 2e-6, "hurdle_nb2": 2e-6}
R_CASES = {
    "ologit": ("ologit", _r_ordered),
    "oprobit": ("oprobit", _r_ordered),
    "mlogit_b1": ("mlogit_b1", _r_mlogit),
    "clogit_choice": ("clogit_one", _r_plain),
    "clogit_yk": ("clogit_multi", _r_plain),
    "zip": ("zip", _r_counts("inflate:", "")),
    "hurdle_pois": ("hurdle_pois", _r_counts("hurdle:", "count:")),
    "hurdle_nb2": ("hurdle_nb2", _r_counts("hurdle:", "count:")),
    "fuller1small": ("fuller1small", _r_plain),
    "fuller4small": ("fuller4small", _r_plain),
}
R_VCE = {"oim": "oim", "hc0": "hc0", "hc1": "hc1", "cr1": "cluster"}


@pytest.mark.parametrize(
    "key,vce",
    [(k, v) for k in R_CASES for v in R_VCE if f"{k}_{v}" in _refs("R")],
)
def test_estimates_and_standard_errors_match_r(key, vce):
    case, name = R_CASES[key]
    fit, ref = _fit(case, R_VCE[vce]), _refs("R")[f"{key}_{vce}"]
    terms = [name(t) for t in ref.index]
    np.testing.assert_allclose(
        fit.params[terms], ref["b"], rtol=R_BUDGET.get(key, RTOL)
    )
    np.testing.assert_allclose(
        fit.std_errors[terms], ref["se"], rtol=R_BUDGET.get(key, RTOL)
    )


@pytest.mark.parametrize(
    "key,kw",
    [
        ("sur_", {}),
        ("sur_dfk", {"dfk": True}),
        ("isur_", {"method": "iterative"}),
        ("isur_dfk", {"method": "iterative", "dfk": True}),
        ("ols", {"method": "ols"}),
    ],
)
def test_sureg_matches_systemfit(key, kw):
    fit, ref = sp.sureg(EQ, _data(), **kw), _refs("R")[key]
    terms = [_r_system(t) for t in ref.index]
    np.testing.assert_allclose(fit.params[terms], ref["b"], rtol=RTOL)
    np.testing.assert_allclose(fit.std_errors[terms], ref["se"], rtol=RTOL)


# ------------------------------------------------------------ what is recorded
def test_biprobit_records_its_covariance():
    assert _fit("bipr", "oim").model_info["robust"] == "nonrobust"
    fit = _fit("bipr", "cluster")
    assert (fit.model_info["robust"], fit.model_info["cluster"]) == ("cluster", "gc")


def _t_df(fit: Any, term: str) -> Optional[float]:
    return fit.inference_rule()["df"]


def test_clustered_liml_small_uses_g_minus_1_degrees_of_freedom():
    """As ``ivregress liml, small vce(cluster)`` and ``sp.iv``; it was N - K."""
    fit = _fit("liml_over_small", "cluster")
    twin = sp.iv(
        "yiv ~ x1 + (endo ~ z1 + z2 + z3)", _data(), method="liml", cluster="gc"
    )
    assert _t_df(fit, "endo") == _t_df(twin, "endo") == 29
    np.testing.assert_allclose(fit.pvalues["x1"], twin.pvalues["x1"], rtol=1e-9)
