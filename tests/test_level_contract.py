"""The confidence level reaches the interval, and the label names it.

Every function that takes ``alpha=``, ``level=`` or ``conf_level=`` is run at
90%, 95% and 99% on the example of its card, or on the call that
``tests/_level_calls.py`` has for it (see ``tests/_level_scan.py``). Three
things must hold:

* at least one number of the result moves with the level, unless
  ``NO_INTERVAL`` says why the example has none;
* every number that moves is ``centre + q(alpha) se`` with the normal or one t
  quantile at the three levels and a centre the result reports, on the plain
  scale or on that of a usual transformation, or it is a percentile or a
  bootstrap critical value; and every number named like a limit moves.
  ``EXCEPTIONS`` of ``tests/_level_exceptions.py`` is the closed list of the
  others, each with what it is;
* no printed form of a 97.5% result names another level.

In December 2026 eight estimators returned 95% intervals at any level, about a
hundred results printed "95% CI" above an interval of another level, and about
sixty printed 97.5% as 97% or 98%.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect
import io
import re
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from tests._frame_scan import _call
from tests._level_calls import CALLS
from tests._level_exceptions import EXCEPTIONS
from tests._level_scan import (
    TAILS,
    UNEXPLAINED,
    arguments_of,
    level_argument,
    level_value,
    scan,
)
from tests._units_scan import examples

# ---------------------------------------------------------------- reasons
TEST = "the level decides a test, and the example rejects or not at every level"
SEARCH = "the level of the tests of a graph search; the example's graph is stable"
SWITCH = "the interval has to be asked for, which the example does not do"
PLOT = "the level draws a band of the figure; the returned figure holds no table"
TAIL = "the tail probability of VaR and expected shortfall, not a confidence level"
UNUSED = "documented as accepted and not used: the result has no interval"
COUNT = "the level counts or flags significant rows; none changes in the example"
SMALL = "the calibration sample is too small at 99%: the limits are infinite"

#: name -> why nothing in the example's result moves with the level
NO_INTERVAL: Dict[str, str] = {
    "bacon_decomposition": UNUSED,
    "balke_pearl": UNUSED,
    "binscatter": PLOT,
    "c_statistic": TEST,
    "chow_test": TEST,
    "cite": SWITCH,
    "clark_west": TEST,
    "cumby_huizinga": TEST,
    "diagnose_result": TEST,
    "dm_test": TEST,
    "dwtest": TEST,
    "estat": TEST,
    "esttab": SWITCH,
    "evalue": SWITCH,
    "gqtest": TEST,
    "gw_test": TEST,
    "hausman": TEST,
    "hausman_test": TEST,
    "iv_redundancy": TEST,
    "llm_dag": SEARCH,
    "mmhc": SEARCH,
    "mmpc": SEARCH,
    "mr_radial": COUNT,
    "ndiffs": TEST,
    "oster_bounds": UNUSED,
    "pagan_hall": TEST,
    "pc_algorithm": SEARCH,
    "portfolio_frontier": TAIL,
    "portfolio_optimize": TAIL,
    "portfolio_risk": TAIL,
    "pretrends_test": TEST,
    "rd_external_validity": COUNT,
    "rdbalance": TEST,
    "rdmcplot": PLOT,
    "rdplot": PLOT,
    "rdplotdensity": PLOT,
    "rdwinselect": TEST,
    "regtable": SWITCH,
    "romano_wolf": UNUSED,
    "synth_loo": UNUSED,
    "synth_mde": TEST,
    "synth_sensitivity": COUNT,
    "synth_time_placebo": UNUSED,
    "varsoc": TEST,
    "weighted_conformal_prediction": SMALL,
    "xtoverid": TEST,
    "xtserial": TEST,
}

#: name -> why "95%" may stand in the text of a 97.5% result
FIXED_TEXT: Dict[str, str] = {
    "dml": "the learner note quotes the simulated coverage of 95% intervals",
    "scpi": "covers 1 - u_alpha - e_alpha, two bounds at the level alpha: 95% at 0.025",
    "iv_diag": "says that the tF critical values are tabulated for 95% and 99% intervals",
}

#: critical values tabulated at 10%, 5% and 1% (or two of them): no 97.5% fit
TABULATED = frozenset({"engle_granger", "johansen", "phillips_ouliaris"})

#: The only functions that may be skipped although their packages are there: a
#: class whose interval comes from ``fit()``, an example that needs data or a
#: model it does not build, or a level that cannot be varied.
NOT_REPEATED = frozenset(
    {
        "BayesianCausalForest",
        "CausalForest",
        "DoubleML",
        "DoubleMLIIVM",
        "DoubleMLIRM",
        "DoubleMLPLIV",
        "DoubleMLPLR",
        "MCPanel",
        "PCAlgorithm",
        "SyntheticControl",
        "TMLE",
        "causal_bert",
        "deepiv",
        "evidence_without_injustice",
        "johansen",
        "poststratify",
        "refute",
        "tF_adjustment",
        "tF_critical_value",
    }
)

#: Longer than a minute on the example of the card.
SLOW: frozenset = frozenset(
    {
        "bayes_nhlogit",
        "bcf_factor_exposure",
        "bcf_longitudinal",
        "bcf_ordinal",
        "did_misclassified",
        "did_workflow",
        "ml_bounds",
        "mswitch_lrtest",
        "parallel_trends_robustness",
        "rd_boost",
        "rwd_rct_concordance",
    }
)

FORMS = ("summary", "to_latex", "to_markdown", "to_html", "_repr_html_")
#: another level than 97.5%, or that one rounded, next to the word for it
WRONG_LEVEL = re.compile(
    r"\b95 ?\\?%|\b9[078](\.0)? ?\\?% ?"
    r"(conf|cred|ci\b|cs\b|pi\b|hpd|set|band|int|unif|pt)",
    re.I,
)


@functools.lru_cache(maxsize=1)
def _examples() -> Dict[str, str]:
    known = {**dict.fromkeys(CALLS, ""), **examples()}
    return {n: e for n, e in known.items() if level_argument(n)}


def _texts(result: Any) -> Dict[str, str]:
    """Every printed form of a result."""
    out = {}
    for name in FORMS:
        form = getattr(result, name, None)
        if callable(form):
            printed = io.StringIO()
            with contextlib.suppress(Exception), contextlib.redirect_stdout(printed):
                text = form()
                out[name] = (text if isinstance(text, str) else "") + printed.getvalue()
    if type(result).__str__ is not object.__str__ and not isinstance(
        result, (dict, tuple, list)
    ):
        with contextlib.suppress(Exception):
            out["str"] = str(result)
    return out


def _skip(name: str, why: str) -> None:
    assert name in NOT_REPEATED, f"sp.{name} is not checked: {why}"
    pytest.skip(why[:120])


def _fit(name: str, alpha: float) -> Any:
    key = level_argument(name)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        args = arguments_of(name, _examples()[name])
        if args is None:
            _skip(name, "the example cannot be repeated with another level")
        args = copy.deepcopy(args)
        args[key] = level_value(name, alpha)
        try:
            return _call(name, args)
        except ImportError as exc:
            pytest.skip(f"a package is missing: {exc}"[:120])
        except sp.exceptions.StatsPAIError as exc:
            _skip(name, f"the example does not run by itself: {exc}")


def _tidy_defaults_to_the_level_of_the_fit(fit: Any) -> None:
    """``tidy()`` of a 97.5% fit has the limits of ``tidy(conf_level=0.975)``.

    Rows without stored limits, and rows whose limits are not symmetric about
    the estimate (draws, another scale), have no such identity and are left
    out.
    """
    try:
        known = inspect.signature(fit.tidy).parameters
        plain, asked = fit.tidy(), fit.tidy(conf_level=0.975)
    except (AttributeError, TypeError, ValueError, NotImplementedError):
        return
    if "conf_level" not in known or "conf_low" not in plain:
        return
    columns = ["estimate", "std_error", "conf_low", "conf_high"]
    a, b = (t[columns].astype(float).to_numpy() for t in (plain, asked))
    off_centre = np.abs((a[:, 2] + a[:, 3]) / 2 - a[:, 0])
    use = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (off_centre < 1e-6 * a[:, 1])
    np.testing.assert_allclose(
        a[use], b[use], rtol=1e-6, err_msg="tidy() is not at the level of the fit"
    )
    # and at 95% it has other limits: a result that does not record its level
    # would hand out the stored ones
    with contextlib.suppress(sp.exceptions.MethodIncompatibility):
        c = fit.tidy(conf_level=0.95)[columns].astype(float).to_numpy()
        inner = use & (a[:, 1] > 0)
        assert (c[inner, 3] < a[inner, 3]).all(), "tidy(conf_level=) is ignored"


@pytest.mark.parametrize("name", sorted(set(_examples()) - SLOW))
def test_the_level_reaches_the_result_and_its_label(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # some examples write a table or a figure
    if name not in TABULATED:
        _a_975_result_says_so(name)
    if name in NO_INTERVAL:
        return
    moved = scan(name, _examples()[name])
    if moved is None:  # e.g. critical values tabulated at two levels only
        _skip(name, "the example cannot be repeated at 90%, 95% and 99%")
    _every_limit_is_explained(name, moved)
    if not moved:
        key, other = level_argument(name), 0.10 if name in TABULATED else 0.025
        texts = _texts(_fit(name, other)), _texts(_fit(name, 0.05))
        assert texts[0] != texts[1], f"nothing in sp.{name} depends on {key}="


def _a_975_result_says_so(name: str) -> None:
    fit = _fit(name, 0.025)
    texts = _texts(fit)
    _tidy_defaults_to_the_level_of_the_fit(fit)
    if name not in FIXED_TEXT:
        wrong = [
            f"{form}: {line.strip()[:100]}"
            for form, text in texts.items()
            for line in text.splitlines()
            if WRONG_LEVEL.search(line)
        ]
        assert not wrong, f"sp.{name} at 97.5% prints\n" + "\n".join(wrong[:5])


def _every_limit_is_explained(name: str, moved: list) -> None:
    odd = [
        f"{x.kind} {x.entry}"
        for x in moved
        if x.kind in UNEXPLAINED or x.kind.partition(" ")[0] in TAILS
    ]
    listed = [pattern for pattern, _ in EXCEPTIONS.get(name, [])]
    left = [x for x in odd if not any(re.fullmatch(p, x) for p in listed)]
    assert not left, (
        f"sp.{name}: these numbers move with the level and are not centre + q se, "
        f"or are named like a limit and do not move: {left[:6]}"
    )
    stale = [p for p in listed if not any(re.fullmatch(p, x) for x in odd)]
    assert not stale, f"entries of _level_exceptions.py not needed any more: {stale}"


def test_exemptions_name_functions_and_a_reason():
    exempt = set(NO_INTERVAL) | set(FIXED_TEXT) | set(EXCEPTIONS)
    assert exempt | SLOW | TABULATED | NOT_REPEATED <= set(_examples())
    assert not set(NO_INTERVAL) & set(EXCEPTIONS)
    reasons = [why for entries in EXCEPTIONS.values() for _, why in entries]
    for why in (*NO_INTERVAL.values(), *FIXED_TEXT.values(), *reasons):
        assert len(why) > 20


def test_no_label_rounds_the_level():
    """``{100 * (1 - alpha):.0f}`` prints 97.5% as 98%, ``int()`` as 97%, and a
    decision "at 0%" when ``alpha`` is 0.001."""
    share = r"(1(\.0)? - [\w.\[\]'\"]*alpha\b[^}]*|[\w.]*(alpha|level)\b[^}]*)"
    rounded = re.compile(
        rf"\{{[^{{}}]*{share}:\.0[f%]\}}"
        r"|\bint\((round\()?[^\n]*(1(\.0)? - [\w.]*alpha|level\b)[^\n]*100"
        r"|\bint\((round\()?\(*100(\.0)? \* \(?(1 - \w[^)]*alpha|[\w.]*level\b)"
        r"|\bformat\([^)]*alpha, ['\"]\.0[f%]['\"]\)"
    )
    source = Path(sp.__file__).parent
    found = [
        f"{path.relative_to(source)}:{i}: {line.strip()[:90]}"
        for path in sorted(source.rglob("*.py"))
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if rounded.search(line) and "Winsorize" not in line
    ]
    assert not found, "\n".join(found)


@pytest.mark.parametrize("alpha, label", [(0.05, "95% CI"), (0.10, "90% CI")])
def test_panel_dml_summaries_name_the_level(alpha, label):
    """The examples of these two cannot be refitted by :func:`_fit`."""
    rng = np.random.default_rng(0)
    n, periods = 60, 3
    unit = np.repeat(np.arange(n), periods)
    x = rng.normal(size=n * periods)
    d = 0.5 * x + rng.normal(size=n * periods)
    y = d + x + rng.normal(size=n)[unit] + rng.normal(size=n * periods)
    time = np.tile(np.arange(periods), n)
    df = pd.DataFrame({"y": y, "d": d, "x": x, "id": unit, "t": time})
    fits = [
        sp.dml_panel(
            df, y="y", treat="d", covariates=["x"], unit="id", time="t", alpha=alpha
        ),
        sp.dynamic_dml(
            df, y="y", treat="d", covariates=["x"], id="id", time="t", alpha=alpha
        ),
    ]
    z = stats.norm.ppf(1 - alpha / 2)
    for fit in fits:
        text = fit.summary()
        assert label in text
        assert ("95% CI" in text) == (alpha == 0.05)
        assert fit.ci_upper - fit.estimate == pytest.approx(z * fit.se, rel=1e-10)


def test_summary_at_another_level_names_the_limits_it_prints():
    """``summary(alpha=)`` of a 95% fit: limits that cannot be rescaled (the
    percentiles of ``cic``, a stored event-time table) keep the 95% label."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": np.tile([0, 1], 200), "t": np.repeat([0, 1], 200)})
    df["y"] = rng.normal(size=400) + df["g"] * df["t"]
    fit = sp.cic(df, "y", "g", "t", n_boot=50, seed=0)
    text = fit.summary(alpha=0.10)
    assert f"95% CI:      [{fit.ci[0]:.4f}, {fit.ci[1]:.4f}]" in text
    assert "90%" not in text and "refit with alpha=" in text

    panel = sp.dgp_did(seed=0, staggered=True)
    fit = sp.callaway_santanna(panel, y="y", g="first_treat", t="time", i="unit")
    dynamic = sp.aggte(fit, type="dynamic", bstrap=False)
    note = "intervals of this table: 95%"
    assert "[90% CI]" in dynamic.summary(alpha=0.10)
    assert note in dynamic.summary(alpha=0.10) and note not in dynamic.summary()
