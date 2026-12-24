"""Reference parity: ``sp.etwfe(family=...)`` vs R ``etwfe`` 0.6.2.

Wooldridge (2023) nonlinear ETWFE. The estimator fits the saturated
Wooldridge/Mundlak design

    h(E[Y]) = a + sum_g gamma_g 1{G=g} + sum_t delta_t 1{T=t}
              + sum_{g, t>=g} beta_gt 1{G=g, T=t}

by maximum likelihood, then reports the **average marginal effect on the
response scale** over treated post-treatment observations — the same estimand
R ``etwfe::emfx(type='simple')`` returns. A Poisson fit therefore reports an
effect in counts, not log points; a logit fit reports a probability
difference, not a log-odds coefficient.

Fixtures
--------
Both panels were simulated in R and are committed alongside this module so the
reference numbers below stay reproducible without re-running R:

* ``_fixtures/etwfe_poisson_panel.csv`` — 300 units x 6 periods, cohorts
  {0, 3, 4, 5}, log-link DGP ``log(mu) = 1 + 0.05*t + u_i + 0.30*post``.
* ``_fixtures/etwfe_logit_panel.csv`` — 400 units x 6 periods, same cohort
  structure, ``logit(p) = -0.4 + 0.08*t + u_i + 0.70*post``.

Reference generation (R 4.5.2, etwfe 0.6.2, fixest 0.14.0)::

    m <- etwfe(fml = y ~ 1, tvar = year, gvar = g, data = d,
               vcov = ~id, family = "poisson")   # or "binomial"
    emfx(m, type = "simple")
    emfx(m, type = "event")

Point estimates agree with these defaults to 1e-11. The standard errors differ
from the default call by up to 4e-5: IRLS stops at ``glm.tol = 1e-8``, the
bread uses the weights of the step before, and the Jacobian is a forward
difference. The reference used below converges all three
(``_fixtures/_generate_etwfe_glm_tight_R.R``) and the agreement is 1.3e-7.

References
----------
- Wooldridge, J.M. (2021). "Two-Way Fixed Effects, the Two-Way Mundlak
  Regression, and Difference-in-Differences Estimators." [@wooldridge2021two]
"""

from __future__ import annotations

import json
import pathlib
import warnings

import pandas as pd
import pytest

import statspai as sp

_FIXTURES = pathlib.Path(__file__).parent / "_fixtures"

# etwfe_glm_tight_R.json: "tight" is the same etwfe / emfx call with IRLS and
# the Jacobian converged, "shipped" the call with R's defaults.
_R = json.loads((_FIXTURES / "etwfe_glm_tight_R.json").read_text(encoding="utf-8"))
ATT_RTOL = 1e-10  # observed 7e-12
SE_RTOL = 5e-7  # observed 1.3e-7 (logit), 8e-9 (Poisson)


def _ref(family, agg, run="tight"):
    block = _R[family][run][agg]
    return {
        int(k): (b, se)
        for k, b, se in zip(block["key"], block["estimate"], block["se"])
    }


R_POISSON_SIMPLE = _ref("poisson", "simple")[0]
R_POISSON_EVENT = _ref("poisson", "event")
R_POISSON_CALENDAR = _ref("poisson", "calendar")
R_POISSON_GROUP = _ref("poisson", "group")
R_LOGIT_SIMPLE = _ref("logit", "simple")[0]
R_LOGIT_EVENT = _ref("logit", "event")
# Same panel, family=NULL (linear ETWFE) — pins that family='gaussian' and the
# default are the historical path and did not move.
R_GAUSSIAN_SIMPLE = 1.2834720619


def _load(name: str) -> pd.DataFrame:
    path = _FIXTURES / name
    if not path.exists():  # pragma: no cover - fixture shipped with the repo
        pytest.skip(f"missing fixture: {path}")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def poisson_panel() -> pd.DataFrame:
    return _load("etwfe_poisson_panel.csv")


@pytest.fixture(scope="module")
def logit_panel() -> pd.DataFrame:
    return _load("etwfe_logit_panel.csv")


def _fit(df: pd.DataFrame, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.etwfe(df, y="y", group="id", time="year", first_treat="g", **kw)


# ===========================================================================
# Poisson
# ===========================================================================


def test_poisson_simple_ame_matches_r(poisson_panel):
    res = _fit(poisson_panel, family="poisson")
    att_r, se_r = R_POISSON_SIMPLE
    assert res.estimate == pytest.approx(att_r, rel=ATT_RTOL)
    assert res.se == pytest.approx(se_r, rel=SE_RTOL)


@pytest.mark.parametrize("event_time", sorted(R_POISSON_EVENT))
def test_poisson_event_ame_matches_r(poisson_panel, event_time):
    res = _fit(poisson_panel, family="poisson")
    es = res.model_info["event_study"].set_index("relative_time")
    att_r, se_r = R_POISSON_EVENT[event_time]
    assert es.loc[event_time, "att"] == pytest.approx(att_r, rel=ATT_RTOL)
    assert es.loc[event_time, "se"] == pytest.approx(se_r, rel=SE_RTOL)


def test_poisson_estimand_is_response_scale(poisson_panel):
    """The AME must be in counts, not log points.

    The DGP has a 0.30 log-point effect on a mean of roughly 4-5 counts, so a
    response-scale AME near 1.27 is right and a value near 0.30 would mean the
    link-scale coefficient leaked out as the headline.
    """
    res = _fit(poisson_panel, family="poisson")
    assert "response scale" in res.estimand
    assert res.estimate > 1.0


# ===========================================================================
# Logit
# ===========================================================================


def test_logit_simple_ame_matches_r(logit_panel):
    res = _fit(logit_panel, family="logit")
    att_r, se_r = R_LOGIT_SIMPLE
    assert res.estimate == pytest.approx(att_r, rel=ATT_RTOL)
    assert res.se == pytest.approx(se_r, rel=SE_RTOL)


@pytest.mark.parametrize("event_time", sorted(R_LOGIT_EVENT))
def test_logit_event_ame_matches_r(logit_panel, event_time):
    res = _fit(logit_panel, family="logit")
    es = res.model_info["event_study"].set_index("relative_time")
    att_r, se_r = R_LOGIT_EVENT[event_time]
    assert es.loc[event_time, "att"] == pytest.approx(att_r, rel=ATT_RTOL)
    assert es.loc[event_time, "se"] == pytest.approx(se_r, rel=SE_RTOL)


def test_logit_ame_is_a_probability_difference(logit_panel):
    res = _fit(logit_panel, family="logit")
    assert -1.0 < res.estimate < 1.0


# ===========================================================================
# The linear path must be untouched, and unsupported options must be loud
# ===========================================================================


def test_gaussian_and_default_are_the_historical_linear_path(poisson_panel):
    default = _fit(poisson_panel)
    gaussian = _fit(poisson_panel, family="gaussian")
    assert default.estimate == pytest.approx(R_GAUSSIAN_SIMPLE, abs=1e-8)
    assert gaussian.estimate == pytest.approx(default.estimate, rel=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"family": "poisson", "hettype": "calendar_cohort"},
        {"family": "poisson", "fe": "unit", "separated": "sometimes"},
        {"family": "poisson", "separated": "drop"},  # needs fe='unit'
        {"hettype": "event", "fe": "cohort"},  # linear hettype: unit FE only
        {"hettype": "event", "weights": "y"},  # linear hettype: no weights
        {"family": "poisson", "panel": False},
        {"family": "poisson", "weights": "y"},
        {"family": "logit", "fe": "unit"},
        {"family": "poisson", "scale": "odds"},
        {"family": "probit"},
    ],
)
def test_unsupported_nonlinear_options_raise(poisson_panel, kwargs):
    """Options the nonlinear branch cannot honour must raise, never be dropped.

    Silently ignoring ``cgroup`` / ``hettype`` / ``separated`` would change
    the estimand without telling the caller.
    """
    from statspai.exceptions import MethodIncompatibility

    with pytest.raises(MethodIncompatibility):
        _fit(poisson_panel, **kwargs)


def test_poisson_rejects_negative_outcomes(poisson_panel):
    from statspai.exceptions import MethodIncompatibility

    df = poisson_panel.copy()
    df.loc[df.index[0], "y"] = -1.0
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        _fit(df, family="poisson")


def test_logit_rejects_non_binary_outcomes(poisson_panel):
    from statspai.exceptions import MethodIncompatibility

    with pytest.raises(MethodIncompatibility, match="0/1"):
        _fit(poisson_panel, family="logit")


# ===========================================================================
# etwfe_emfx must serve the nonlinear fit rather than reject it
# ===========================================================================


def test_emfx_simple_returns_the_fitted_ame(poisson_panel):
    res = _fit(poisson_panel, family="poisson")
    out = sp.etwfe_emfx(res, type="simple")
    assert out.estimate == pytest.approx(R_POISSON_SIMPLE[0], abs=1e-9)


@pytest.mark.parametrize(
    "agg_type,label", [("event", "relative_time"), ("group", "cohort")]
)
def test_emfx_event_and_group_expose_the_cell_tables(poisson_panel, agg_type, label):
    res = _fit(poisson_panel, family="poisson")
    out = sp.etwfe_emfx(res, type=agg_type)
    assert label in out.detail.columns
    assert len(out.detail) > 0
    assert out.se > 0


def test_emfx_calendar_is_now_supported(poisson_panel):
    """calendar used to raise for GLM fits; it is now the same response-scale
    AME grouped by period, and matches R emfx(type='calendar')."""
    res = _fit(poisson_panel, family="poisson")
    out = sp.etwfe_emfx(res, type="calendar")
    assert "period" in out.detail.columns
    assert set(out.detail["period"]) == set(R_POISSON_CALENDAR)


def test_emfx_still_works_for_the_linear_path(poisson_panel):
    res = _fit(poisson_panel)
    out = sp.etwfe_emfx(res, type="event")
    assert out.detail is not None and len(out.detail) > 0


# ===========================================================================
# emfx group / calendar aggregations
# ===========================================================================


@pytest.mark.parametrize("period", sorted(R_POISSON_CALENDAR))
def test_calendar_ame_matches_r(poisson_panel, period):
    """emfx(type='calendar') used to raise for GLM fits; now it must match R."""
    res = _fit(poisson_panel, family="poisson")
    cal = sp.etwfe_emfx(res, type="calendar").detail.set_index("period")
    att_r, se_r = R_POISSON_CALENDAR[period]
    assert cal.loc[period, "att"] == pytest.approx(att_r, rel=ATT_RTOL)
    assert cal.loc[period, "se"] == pytest.approx(se_r, rel=SE_RTOL)


@pytest.mark.parametrize("cohort", sorted(R_POISSON_GROUP))
def test_group_ame_matches_r(poisson_panel, cohort):
    res = _fit(poisson_panel, family="poisson")
    grp = res.detail.set_index("cohort")
    att_r, se_r = R_POISSON_GROUP[cohort]
    assert grp.loc[cohort, "att"] == pytest.approx(att_r, rel=ATT_RTOL)
    assert grp.loc[cohort, "se"] == pytest.approx(se_r, rel=SE_RTOL)


def test_all_four_emfx_types_available_for_glm(poisson_panel):
    """simple / event / group / calendar — the full R emfx menu."""
    res = _fit(poisson_panel, family="poisson")
    for agg in ("simple", "event", "group", "calendar"):
        out = sp.etwfe_emfx(res, type=agg)
        assert out.detail is not None and len(out.detail) > 0


@pytest.mark.parametrize("family", ["poisson", "logit"])
def test_r_defaults_stop_short_of_their_own_converged_standard_error(family):
    """The gap to a default R call (up to 4e-5) is R's own: the estimates of the
    two runs coincide, the standard errors do not."""
    worst = 0.0
    for agg in ("simple", "group", "calendar", "event"):
        shipped, tight = _ref(family, agg, "shipped"), _ref(family, agg)
        for key, (att, se) in tight.items():
            assert shipped[key][0] == pytest.approx(att, rel=1e-10)
            worst = max(worst, abs(shipped[key][1] / se - 1))
    assert worst > 5e-6
