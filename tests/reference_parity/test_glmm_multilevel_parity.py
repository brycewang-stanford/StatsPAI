"""Multi-level GLMMs: nested quadrature, crossed factors, robust covariance
and predictions with random effects, against Stata 18 ``me*`` and R
``glmmTMB`` / ``lme4`` / ``marginaleffects``.

Fixtures (one synthetic CSV, the same bytes on every side):

* ``glmm_multilevel_data.csv``    ``_generate_glmm_multilevel_data.py``
* ``glmm_multilevel_Stata.json``  ``_generate_glmm_multilevel_stata.do``
* ``glmm_multilevel_R.json``      ``_generate_glmm_multilevel_R.R``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(melogit=None, meglm=None, mepoisson=None)

FIX = Path(__file__).parent / "_fixtures"
X = ["x", "grp"]
NESTED = ["cl", "sub"]


_FITS: Dict[str, Any] = {}


def _fit(fit: Callable, data: pd.DataFrame, *args: Any, **kw: Any) -> Any:
    """One fit per specification (several tests read the same ones)."""
    key = f"{fit.__name__}{args}{sorted(kw.items())}"
    if key not in _FITS:
        _FITS[key] = fit(data, *args, **kw)
    return _FITS[key]


def _load(name: str) -> Dict[str, Any]:
    return dict(json.loads((FIX / name).read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "glmm_multilevel_data.csv")
    d["ysum"] = d["ycnt"] * (1 + d["rater"] % 3)  # as in the R script
    d["ycon2"] = d["ycon"] + 0.3 * (d["rater"] % 3)
    return d


@pytest.fixture(scope="module")
def stata() -> Dict[str, Any]:
    return _load("glmm_multilevel_Stata.json")


@pytest.fixture(scope="module")
def r_ref() -> Dict[str, Any]:
    return _load("glmm_multilevel_R.json")


def _stata_vectors(ref: Dict[str, Any], r: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Stata estimates and SEs in the order of :func:`_our_vectors`; the
    ancillary log parameters are moved to the scale StatsPAI reports."""
    b, se = dict(ref["b"]), dict(ref["se"])
    for k in ("/lnalpha", "/logs"):  # alpha = exp(.), phi = exp(.)^2 (a sd)
        if k in b:
            c = 1.0 if k == "/lnalpha" else 2.0
            v = float(np.exp(c * b[k]))
            b[k], se[k] = v, c * v * se[k]
    coef = [k for k in b if not k.startswith("/")]
    fixed = [k for k in coef if k.endswith(":_cons")] + [
        k for k in coef if not k.endswith(":_cons")
    ]
    anc = [k for k in b if k.startswith("/")]
    anc = [k for k in anc if k not in ("/lnalpha", "/logs")] + [
        k for k in anc if k in ("/lnalpha", "/logs")
    ]
    keys = fixed + anc
    return np.array([b[k] for k in keys]), np.array([se[k] for k in keys])


def _our_vectors(r: Any) -> Tuple[np.ndarray, np.ndarray]:
    cut = [] if r.thresholds is None else [r.thresholds]
    cut_se = [] if r.thresholds is None else [r.thresholds_se]
    vc = {k: v for k, v in r.variance_components.items() if "corr" not in k}
    b = np.concatenate([r.params, *cut, list(vc.values())])
    se = np.concatenate(
        [r.std_errors, *cut_se, [r.variance_components_se[k] for k in vc]]
    )
    return b, se


def _check(r: Any, ref: Dict[str, Any], tol_b: float, tol_se: float) -> None:
    assert ref["converged"] == 1 and r._converged
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=2e-9 * abs(ref["ll"]))
    b, se = _our_vectors(r)
    sb, sse = _stata_vectors(ref, r)
    np.testing.assert_allclose(b, sb, rtol=tol_b)
    np.testing.assert_allclose(se, sse, rtol=tol_se)


# ---------------------------------------------------------------------------
# nested levels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec, fit, y",
    [
        ("n3_logit_q25", sp.melogit, "ybin"),
        ("n3_probit_q25", sp.meprobit, "ybin"),
        ("n3_pois_q25", sp.mepoisson, "ycnt"),
    ],
)
def test_nested_quadrature_25_points(
    data: pd.DataFrame, stata: Dict[str, Any], spec: str, fit: Callable, y: str
) -> None:
    # Stata's Newton steps hold the adaptive nodes fixed, so it stops within
    # the quadrature error of the maximum: with 15 points (n3_pois_q15) 1.7e-6
    r = _fit(fit, data, y, X, NESTED, nAGQ=25)
    _check(r, stata[spec], 1e-6, 1e-6)


def test_nested_ordered_model_with_a_tiny_variance(
    data: pd.DataFrame, stata: Dict[str, Any]
) -> None:
    """Subject variance 0.010 (SE 0.157), zero under the Laplace
    approximation: the search must leave the flat region near zero.  15
    points on both sides. The curvature in the log of that variance is 0.016,
    so its standard error is where a rounding error of our differenced
    Hessian showed (4e-6) until the step followed the curvature."""
    r = sp.meologit(data, "yord", X, NESTED, nAGQ=15)
    ref = stata["n3_olog_q15"]
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    sb, sse = _stata_vectors(ref, r)
    b, se = _our_vectors(r)
    np.testing.assert_allclose(b, sb, rtol=1e-7)
    np.testing.assert_allclose(se, sse, rtol=1e-6)
    out = sp.icc(r, "sub")
    np.testing.assert_allclose(
        [out.estimate, out.se], stata["icc_n3_olog_q15"]["sub|cl"], rtol=1e-6
    )


def test_few_points_give_statas_likelihood_at_statas_estimates(
    data: pd.DataFrame, stata: Dict[str, Any]
) -> None:
    """With 3 points the estimates differ by the quadrature error (Stata
    holds the nodes fixed within each step), so the rule itself is compared:
    the likelihood at Stata's parameter values."""
    from statspai.multilevel._glmm_nested import MarginalModel
    from statspai.multilevel._glmm_problem import FamilyKernel, TreeLikelihood
    from statspai.multilevel.glmm import _resolve_family

    ref = stata["n3_logit_q3"]
    one = np.ones((len(data), 1))
    lik = TreeLikelihood(data, NESTED, [one, one], 3)
    d = data.iloc[lik.order]
    fam = _resolve_family("binomial")
    y, w = d["ybin"].to_numpy(float), np.ones(len(d))
    model = MarginalModel(
        lik=lik,
        X=np.column_stack([np.ones(len(d)), d[X]]),
        off=np.zeros(len(d)),
        qs=[1, 1],
        cov_types=["identity", "identity"],  # log variances
        make_kernel=lambda tail: FamilyKernel(fam, y, w),
        n_extra=0,
    )
    b, _ = _stata_vectors(ref, None)
    theta = np.concatenate([b[:3], np.log(b[3:])])
    assert -model.objective(theta) == pytest.approx(ref["ll"], abs=1e-8)


def test_nested_laplace(
    data: pd.DataFrame, stata: Dict[str, Any], r_ref: Dict[str, Any]
) -> None:
    """glmmTMB at a zero gradient and StatsPAI agree to 1e-6 on estimates and
    standard errors. Stata's Newton steps hold the modes fixed, so its
    ``intmethod(laplace)`` estimates stop 4e-6 from that maximum, and its
    standard errors are 0.1-0.8% from both."""
    r = sp.melogit(data, "ybin", X, NESTED)
    ref = stata["n3_logit_lap"]
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    np.testing.assert_allclose(_our_vectors(r)[0], _stata_vectors(ref, r)[0], rtol=5e-6)
    _check_tmb(r, r_ref["tmb_n3_logit"], 1e-6, 1e-6)


def _check_tmb(r: Any, ref: Dict[str, Any], tol_b: float, tol_se: float) -> None:
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=2e-9 * abs(ref["ll"]))
    np.testing.assert_allclose(r.params, list(ref["b"].values()), rtol=tol_b)
    np.testing.assert_allclose(r.std_errors, list(ref["se"].values()), rtol=tol_se)
    v, sv = r.variance_components, r.variance_components_se
    np.testing.assert_allclose(list(v.values()), ref["var"], rtol=tol_b)
    np.testing.assert_allclose(list(sv.values()), ref["se_var"], rtol=tol_se)


@pytest.mark.parametrize(
    "spec, fit, f",
    [
        ("tmb_cr_logit", sp.melogit, "ycr ~ x + grp + (1 | rater) + (1 | cl)"),
        ("tmb_cr_pois", sp.mepoisson, "ysum ~ x + grp + (1 | rater) + (1 | cl)"),
    ],
)
def test_crossed_laplace(
    data: pd.DataFrame, r_ref: Dict[str, Any], spec: str, fit: Callable, f: str
) -> None:
    # the reference finishes nlminb's fit with Newton steps to a zero gradient
    _check_tmb(fit(data, f), r_ref[spec], 1e-6, 1e-6)


def test_crossed_laplace_stata(data: pd.DataFrame, stata: Dict[str, Any]) -> None:
    r = sp.melogit(data, "ycr", X, ["rater", "cl"], crossed=True)
    ref = stata["cr_logit"]
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    # 4.6e-6: Stata stops there; test_crossed_laplace has the same model
    # against glmmTMB at a zero gradient, to 1e-6
    np.testing.assert_allclose(_our_vectors(r)[0], _stata_vectors(ref, r)[0], rtol=5e-6)


def test_level_iccs(data: pd.DataFrame, stata: Dict[str, Any]) -> None:
    """Stata ``estat icc`` after nested and probit / cloglog fits."""
    specs: List[Tuple[str, Callable, str, Any]] = [
        ("icc_n3_logit_q15", sp.melogit, "ybin", NESTED),
        ("icc_n3_probit_q15", sp.meprobit, "ybin", NESTED),
    ]
    for spec, fit, y, group in specs:
        r = _fit(fit, data, y, X, group, nAGQ=15)
        for level, label in (("cl", "cl"), ("sub", "sub|cl")):
            out = sp.icc(r, level)
            np.testing.assert_allclose(
                [out.estimate, out.se], stata[spec][label], rtol=1e-6
            )
    r = sp.mecloglog(data, "ybin", X, "cl", nAGQ=30)
    out = sp.icc(r)
    np.testing.assert_allclose(
        [out.estimate, out.se], stata["icc_clog_oim"]["cl"], rtol=1e-6
    )


# ---------------------------------------------------------------------------
# vce(robust) and vce(cluster)
# ---------------------------------------------------------------------------

FAMILIES: Dict[str, Tuple[Callable, str]] = {
    "logit": (sp.melogit, "ybin"),
    "pois": (sp.mepoisson, "ycnt"),
    "nb": (sp.menbreg, "ynb"),
    "gam": (sp.megamma, "ygam"),
    "olog": (sp.meologit, "yord"),
    "oprob": (sp.meoprobit, "yop"),
    "probit": (sp.meprobit, "ybin"),
    "clog": (sp.mecloglog, "ybin"),
}


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_robust_and_cluster_covariance(
    data: pd.DataFrame, stata: Dict[str, Any], fam: str
) -> None:
    fit, y = FAMILIES[fam]
    for tag, kw, n in (
        ("rob", {"vce": "robust"}, 30),
        ("clu", {"cluster": "reg"}, 10),
    ):
        r = fit(data, y, X, "cl", nAGQ=30, **kw)
        assert stata[f"{fam}_{tag}"]["n_clust"] == r._n_clusters == n
        _check(r, stata[f"{fam}_{tag}"], 1e-6, 1e-6)


@pytest.mark.parametrize(
    "spec, fit, y, kw",
    [
        ("gauss_rob", sp.meglm, "ycon", dict(group="cl", vce="robust")),
        (
            "slope_rob",
            sp.melogit,
            "ybin",
            dict(group="cl", x_random=["x"], nAGQ=30, vce="robust"),
        ),
        ("n3_logit_rob", sp.melogit, "ybin", dict(group=NESTED, vce="robust")),
        ("n3_pois_clu", sp.mepoisson, "ycnt", dict(group=NESTED, cluster="reg")),
    ],
)
def test_robust_covariance_other_layouts(
    data: pd.DataFrame,
    stata: Dict[str, Any],
    spec: str,
    fit: Callable,
    y: str,
    kw: Dict[str, Any],
) -> None:
    if kw["group"] == NESTED:
        kw = {**kw, "nAGQ": 25}
    r = fit(data, y, X, **kw)
    ref = stata[spec]
    sb, sse = _stata_vectors(ref, r)
    b, se = _our_vectors(r)
    if spec == "slope_rob":  # Stata: var(x), var(_cons), cov; ours _cons first
        o = [0, 1, 2, 4, 3, 5]
        sb, sse = sb[o], sse[o]
    tol = 1e-6
    np.testing.assert_allclose(b, sb, rtol=tol)
    np.testing.assert_allclose(se, sse, rtol=tol)


# ---------------------------------------------------------------------------
# predictions with the random effects (lme4, marginaleffects)
# ---------------------------------------------------------------------------

MODELS: Dict[str, Tuple[Callable, str]] = {
    "lm1": (sp.mixed, "ycon ~ x + C(f) + (1 + x | cl)"),
    "lm2": (sp.mixed, "ycon2 ~ x * grp + (1 | cl) + (1 | rater)"),
    "gl1": (sp.melogit, "ybin ~ x + C(f) + (1 + x | cl)"),
    "gl2": (sp.mepoisson, "ycnt ~ x + grp + (1 | cl)"),
}


def _near(a: Any, b: Any, tol: float) -> None:
    np.testing.assert_allclose(a, b, atol=tol * np.abs(b).max())


@pytest.mark.parametrize("name", ["gl1", "gl2"])
def test_lme4_stops_short_of_the_maximum_glmmtmb_reaches(
    data: pd.DataFrame, r_ref: Dict[str, Any], name: str
) -> None:
    """The gaps to lme4 in the next two tests are its optimiser's and its
    finite-difference ``vcov()``: glmmTMB at a zero gradient has our estimates
    and standard errors to 1e-8, and lme4 is up to 1.5e-6 from both."""
    fit, f = MODELS[name]
    r, tmb, lme4 = _fit(fit, data, f), r_ref[f"tmb_{name}"], r_ref[f"lme4_{name}"]
    want = np.array(list(tmb["b"].values()))
    assert r.log_likelihood == pytest.approx(tmb["ll"], abs=1e-9)
    np.testing.assert_allclose(r.params, want, rtol=1e-8)
    np.testing.assert_allclose(r.std_errors, list(tmb["se"].values()), rtol=1e-7)
    gap = np.abs(np.array(list(lme4["b"].values())) / want - 1).max()
    assert 1e-7 < gap < 2e-6


def test_track_a_laplace_logit_gap_is_lme4s() -> None:
    """Track A module 26: lme4 is 1.7e-4 (estimates) and 2.6e-3 (standard
    errors) away and has the lower log likelihood; Stata agrees with us."""
    tests = FIX.parents[1]

    def rows(path: str) -> Dict[str, Any]:
        text = (tests / path).read_text(encoding="utf-8")
        return {r["statistic"]: r for r in json.loads(text)["rows"]}

    py = rows("r_parity/results/26_glmm_logit_py.json")
    lme4 = rows("r_parity/results/26_glmm_logit_R.json")
    stata = rows("stata_parity/results/26_glmm_logit_Stata.json")
    ll = "logLik"
    assert lme4[ll]["estimate"] < py[ll]["estimate"] - 1e-4
    assert stata[ll]["estimate"] == pytest.approx(py[ll]["estimate"], rel=1e-9)
    for name in ("beta_intercept", "beta_x1"):
        for field in ("estimate", "se"):
            assert stata[name][field] == pytest.approx(py[name][field], rel=1e-6)


@pytest.mark.parametrize("name", list(MODELS))
def test_predictions_with_random_effects(
    data: pd.DataFrame, r_ref: Dict[str, Any], name: str
) -> None:
    fit, f = MODELS[name]
    ref = r_ref[f"lme4_{name}"]
    r = _fit(fit, data, f)
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=5e-7)
    new = data.iloc[[0, 1, 2, 3, 4, 5, 199, 200, 201, 202]].copy()
    new.iloc[8:, new.columns.get_loc("cl")] = 999  # not in the sample
    scales = {"link": {} if fit is sp.mixed else {"type": "linear"}}
    if fit is not sp.mixed:
        scales["response"] = {"type": "response"}
    # lme4's optimiser stops 6e-7 (relative) from the GLMM maximum, and its
    # vcov() is a finite-difference Hessian, good to 2e-5 here
    tol = 5e-8 if fit is sp.mixed else 2e-6  # relative to the largest entry
    tol_vcov = 2e-7 if fit is sp.mixed else 5e-5
    for scale, kw in scales.items():
        want = ref[scale]
        p = r.predict(new, se=True, **kw)
        _near(p["fit"], want["fit"], tol)
        if name != "lm2":
            # lme4 2.0.1 with two random factors gives a row a standard error
            # that changes with the other rows of newdata (lm2, row 1: 0.383
            # with all rows, 0.275 with ten); ours is checked against the
            # dense formula in test_mixed_formula_predict.py instead
            np.testing.assert_allclose(p["se"][:8], want["se"][:8], rtol=tol)
        m = r.predict(new, include_random=False, se=True, **kw)
        _near(m["fit"], want["fit_fixed"], tol)
        np.testing.assert_allclose(m["se"][:6], want["me_se_marginal"], rtol=tol_vcov)
        # marginaleffects: random effects taken as known
        q = r.predict(new[:6], se=True, se_type="fixed", **kw)
        _near(q["fit"], want["me_fit"], tol)
        np.testing.assert_allclose(q["se"], want["me_se"], rtol=tol_vcov)


@pytest.mark.parametrize("name", ["lm1", "gl1", "gl2"])
def test_conditional_modes_and_variances(
    data: pd.DataFrame, r_ref: Dict[str, Any], name: str
) -> None:
    fit, f = MODELS[name]
    ref = r_ref[f"lme4_{name}"]["modes"]
    b, sd = _fit(fit, data, f).ranef(conditional_se=True, se_type="conditional")
    tol = 5e-8 if fit is sp.mixed else 5e-6
    want_b = np.asarray(ref["b"], dtype=float)
    want_sd = np.asarray(ref["sd"], dtype=float)
    if want_sd.shape != want_b.shape:
        want_sd = want_sd.T
    _near(b.sort_index(), want_b, tol)
    np.testing.assert_allclose(sd.sort_index(), want_sd, rtol=tol)
