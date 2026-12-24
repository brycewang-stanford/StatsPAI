"""p-values and confidence limits of the treatment-effect family.

``sp.aipw``, ``ipw``, ``match`` (propensity and nearest-neighbour matching)
against Stata ``teffects`` (``_fixtures/_generate_intervals_te.do``), and
``sp.tmle``, ``ebalance``, ``ipw`` and ``aipw`` against R ``tmle``,
``WeightIt``, ``propensity`` and ``AIPW`` (``_generate_intervals_te.R``):
estimate, standard error, p-value and the 95% and 90% limits. Every one of
these programs is normal, with and without weights and clusters.

R ``AIPW`` writes its limits as ``estimate +/- 1.96 se`` with 1.96 rounded
(1.959964); the test checks that factor and then our limits with the exact
one. ``psmatch2`` and ``atts`` print a t statistic and
neither a p-value nor limits, so ``se_method='psmatch2'`` and
``method='stratify'`` have nothing to be compared with; ours are normal.
"""

from __future__ import annotations

import json
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression

import statspai as sp
from statspai.core._sklearn_compat import logistic_regression

from ._intervals import FIXTURES, check_headline, follows, load, summary_prints

STATA = load("intervals_te_Stata.csv")
R = load("intervals_te_R.csv")
Z95 = float(stats.norm.ppf(0.975))
DESIGN: Dict[str, Dict[str, Any]] = {
    "plain": {},
    "weights": {"weights": "w"},
    "cluster": {"cluster": "g"},
    "weights_cluster": {"weights": "w", "cluster": "g"},
}
X3 = ["x1", "x2", "x3"]
X4 = ["x1", "x2", "x3", "x4"]


def _quiet(fn: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name)


def _effect(spec: str) -> Dict[str, float]:
    """The contrast row of a teffects table (its other rows are PO means)."""
    rows = [v for k, v in STATA[spec].items() if "r1vs0" in k]
    assert len(rows) == 1, list(STATA[spec])
    return rows[0]


def _exact_normal(row: Dict[str, float]) -> Dict[str, float]:
    """A row whose limits use the rounded 1.96, with the exact quantile."""
    out = dict(row)
    for key, sign in (("lo95", -1), ("hi95", 1)):
        assert (row[key] - row["b"]) * sign / row["se"] == pytest.approx(1.96, abs=1e-9)
        out[key] = row["b"] + sign * Z95 * row["se"]
    return out


# --------------------------------------------------------------------------- #
#  aipw, ipw
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", sorted(DESIGN))
def test_aipw_matches_teffects(case):
    fit = _quiet(
        sp.aipw,
        _csv("teffects_design_data.csv"),
        y="y",
        treat="d",
        covariates=X3,
        cross_fit=False,
        se_method="sandwich",
        **DESIGN[case],
    )
    row = _effect(f"aipw_{case}")
    check_headline(fit, row)
    summary_prints(fit, [row["lo95"], row["hi95"]])
    summary_prints(fit, [row["lo90"], row["hi90"]], alpha=0.10)


@pytest.mark.parametrize("case", ["plain", "weights", "cluster"])
@pytest.mark.parametrize("model", ["logit", "probit", "poisson"])
def test_aipw_outcome_models_match_teffects(model, case):
    fit = _quiet(
        sp.aipw,
        _csv("aipw_outcome_models_data.csv"),
        y="yc" if model == "poisson" else "yb",
        treat="d",
        covariates=X3,
        cross_fit=False,
        se_method="sandwich",
        outcome_model=model,
        **DESIGN[case],
    )
    check_headline(fit, _effect(f"aipw_{model}_{case}"))


def test_aipw_influence_function_matches_r_aipw():
    fit = _quiet(
        sp.aipw,
        _csv("teffects_cs.csv"),
        y="y",
        treat="d",
        covariates=X3,
        cross_fit=False,
        n_folds=2,
        seed=0,
    )
    check_headline(fit, _exact_normal(R["aipw_influence"]["d"]))


@pytest.mark.parametrize("case", [*sorted(DESIGN), "probit"])
@pytest.mark.parametrize("estimand", ["ATE", "ATT"])
def test_ipw_matches_teffects(estimand, case):
    kw = {"ps_model": "probit"} if case == "probit" else DESIGN[case]
    fit = _quiet(
        sp.ipw,
        _csv("teffects_design_data.csv"),
        y="y",
        treat="d",
        covariates=X3,
        estimand=estimand,
        se_method="sandwich",
        **kw,
    )
    stat = "ate" if estimand == "ATE" else "atet"
    check_headline(fit, _effect(f"ipw_{stat}_{case}"))


@pytest.mark.parametrize("estimand", ["ATE", "ATT", "ATM", "ATO"])
def test_ipw_matches_propensity_ipw(estimand):
    """propensity's variance carries n / (n - 1) (documented in the Barrett
    module); its limits are normal around that standard error. It computes
    the p-value as 1 - pnorm, which is 0 here."""
    d = _csv("barrett_ps_workflow.csv")
    fit = _quiet(
        sp.ipw, d, "y", "t", ["x1", "x2", "b"], estimand=estimand, se_method="sandwich"
    )
    ref = R[f"ipw_{estimand}"]["t"]
    factor = np.sqrt(len(d) / (len(d) - 1))
    assert fit.se * factor == pytest.approx(ref["se"], rel=1e-6)
    for alpha, lo, hi in ((0.05, "lo95", "hi95"), (0.10, "lo90", "hi90")):
        ours = fit.conf_int(alpha=alpha).iloc[0]
        assert (ours.iloc[1] - fit.estimate) * factor == pytest.approx(
            ref[hi] - ref["b"], rel=1e-6
        )
        assert (fit.estimate - ours.iloc[0]) * factor == pytest.approx(
            ref["b"] - ref[lo], rel=1e-6
        )


# --------------------------------------------------------------------------- #
#  matching
# --------------------------------------------------------------------------- #

PSMATCH = {
    "nn1": {"n_matches": 1},
    "nn3": {"n_matches": 3},
    "nn10": {"n_matches": 10},
    "cal": {"caliper": 0.2},
}
NNMATCH: Dict[str, Dict[str, Any]] = {
    "": {},
    "_biasadj": {"bias_adjust": True},
    "_ivariance_nn3": {"metric": "ivariance", "n_matches": 3},
    "_euclidean": {"metric": "euclidean"},
    "_iid": {"vce": "iid"},
    "_vnn3": {"vce_nn": 3},
    "_vnn4": {"vce_nn": 4},
    "_nn4_vnn3": {"n_matches": 4, "vce_nn": 3},
    "_nn5": {"n_matches": 5},
    "_exact": {"exact": ["pos"], "bias_adjust": ["x1", "x2"]},
    "_nn2_biasadj": {"n_matches": 2, "bias_adjust": ["x1", "x2"]},
}


@pytest.fixture(scope="module")
def match_data() -> pd.DataFrame:
    d = _csv("psm_options_data.csv")
    return d.assign(pos=(d["x4"] > 0).astype(int))


@pytest.mark.parametrize("case", sorted(PSMATCH))
@pytest.mark.parametrize("estimand", ["ATT", "ATE"])
def test_psm_matches_teffects_psmatch(match_data, estimand, case):
    fit = _quiet(
        sp.match,
        match_data,
        y="y",
        treat="d",
        covariates=X4,
        estimand=estimand,
        se_method="abadie_imbens_2016",
        **PSMATCH[case],
    )
    stat = "ate" if estimand == "ATE" else "atet"
    check_headline(fit, _effect(f"psmatch_{stat}_{case}"))


@pytest.mark.parametrize("case", sorted(NNMATCH))
@pytest.mark.parametrize("estimand", ["ATT", "ATE"])
def test_nnmatch_matches_teffects_nnmatch(match_data, estimand, case):
    fit = _quiet(
        sp.match,
        match_data,
        y="y",
        treat="d",
        covariates=X4,
        method="nnmatch",
        estimand=estimand,
        **NNMATCH[case],
    )
    stat = "ate" if estimand == "ATE" else "atet"
    check_headline(fit, _effect(f"nnmatch_{stat}{case}"))


@pytest.mark.parametrize(
    "spec,kw",
    [
        ("nnmatch_atet_nn4_cal", {"estimand": "ATT", "n_matches": 4}),
        ("nnmatch_ate_cal", {"estimand": "ATE"}),
    ],
)
def test_nnmatch_caliper_matches_teffects_nnmatch(match_data, spec, kw):
    fit = _quiet(
        sp.match,
        match_data,
        y="y",
        treat="d",
        covariates=X4,
        method="nnmatch",
        caliper=3.0,
        **kw,
    )
    check_headline(fit, _effect(spec))


@pytest.mark.parametrize("bias_correction", [False, True])
def test_psm_p_value_matches_matching(match_data, bias_correction):
    """``summary()`` of ``Matching::Match`` prints a normal p-value, no limits."""
    d = match_data.assign(y=match_data["y"] - 1.5 * match_data["d"])
    fit = _quiet(
        sp.match,
        d,
        y="y",
        treat="d",
        covariates=X4,
        bias_correction=bias_correction,
    )
    ref = R["match_biasadj" if bias_correction else "match"]["d"]
    for ours, key in ((fit.estimate, "b"), (fit.se, "se"), (fit.pvalue, "p")):
        assert ours == pytest.approx(ref[key], rel=1e-9)
    follows(fit)


@pytest.mark.parametrize("se_method", ["abadie_imbens", "psmatch2"])
def test_other_matching_variances_are_normal_too(match_data, se_method):
    """teffects' distribution for the two variances whose own programs print
    none (Abadie-Imbens 2006 through psmatch2, ai(); psmatch2's own)."""
    fit = _quiet(
        sp.match, match_data, y="y", treat="d", covariates=X4, se_method=se_method
    )
    z = fit.estimate / fit.se
    assert fit.pvalue == pytest.approx(2 * stats.norm.sf(abs(z)), rel=1e-12)
    lo, hi = fit.conf_int(alpha=0.10).iloc[0]
    assert (hi - lo) / (2 * fit.se) == pytest.approx(stats.norm.ppf(0.95), rel=1e-12)


# --------------------------------------------------------------------------- #
#  tmle, ebalance
# --------------------------------------------------------------------------- #


def _logit() -> Any:
    return logistic_regression(C=np.inf, tol=1e-12, max_iter=100000)


@pytest.mark.parametrize("case", sorted(DESIGN))
@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_tmle_matches_r(family, case):
    fit = _quiet(
        sp.tmle,
        _csv("tmle_design_data.csv"),
        y="y" if family == "gaussian" else "yb",
        treat="d",
        covariates=X3,
        outcome_library=[LinearRegression() if family == "gaussian" else _logit()],
        propensity_library=[_logit()],
        fluctuation="per_arm",
        q_bound=5e-4,
        **DESIGN[case],
    )
    check_headline(fit, R[f"tmle_{family}_{case}"]["ATE"])


EBAL = json.loads((FIXTURES / "ebalance_weightit_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("key", sorted(k for k in EBAL if k[0] != "_"))
def test_ebalance_matches_weightit(key):
    spec = EBAL[key]
    fit = _quiet(
        sp.ebalance,
        _csv(spec["data"]),
        y="y",
        treat="d",
        covariates=spec["covariates"],
        moments=spec["moments"],
    )
    check_headline(fit, R[f"ebalance_{key}"]["d"])
