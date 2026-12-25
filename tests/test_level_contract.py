"""The confidence level reaches the interval, and the label names it.

The example on the card of every function that takes ``alpha=``, ``level=`` or
``conf_level=`` is run at 90%, 95% and 99% (see ``tests/_level_scan.py``). Two
things must hold:

* at least one number of the result moves with the level, unless
  ``NO_INTERVAL`` says why the example has none;
* no printed form of the 90% result says "95%".

In December 2026 eight estimators returned 95% intervals at any level, and
about a hundred results printed "95% CI" above an interval of another level.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect
import io
import re
import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from tests._frame_scan import _call
from tests._level_scan import _value, level_argument, scan
from tests._units_scan import _first_call, examples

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
    "cate_gain_curve": SWITCH,
    "causal_gap": SWITCH,
    "chow_test": TEST,
    "cite": SWITCH,
    "clark_west": TEST,
    "cumby_huizinga": TEST,
    "diagnose_result": TEST,
    "dm_test": TEST,
    "dwtest": TEST,
    "engle_granger": TEST,
    "estat": TEST,
    "esttab": SWITCH,
    "evalue": SWITCH,
    "fect": SWITCH,
    "ffl_decompose": SWITCH,
    "gqtest": TEST,
    "gw_test": TEST,
    "hausman": TEST,
    "hausman_test": TEST,
    "irf": SWITCH,
    "iv_redundancy": TEST,
    "llm_dag": SEARCH,
    "machado_mata": SWITCH,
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
    "sobol_indices": SWITCH,
    "synth_loo": UNUSED,
    "synth_mde": TEST,
    "synth_sensitivity": COUNT,
    "synth_time_placebo": UNUSED,
    "varsoc": TEST,
    "vec": UNUSED,
    "weighted_conformal_prediction": SMALL,
    "xtoverid": TEST,
    "xtserial": TEST,
}

#: name -> why "95%" may stand in the text of a 90% result
FIXED_TEXT: Dict[str, str] = {
    "bayes_mixture": "alpha= is the Dirichlet parameter; the interval has level=",
    "bayes_mvn_mixture": "alpha= is the Dirichlet parameter; the interval has level=",
}

#: ``tidy()`` does not follow the level of the fit, and why.
FIXED_TIDY: Dict[str, str] = {
    "vec": "alpha= is documented as not used; the result holds 95% intervals",
}

#: Longer than a minute on the example of the card.
SLOW: frozenset = frozenset(
    {
        "bayes_nhlogit",
        "bcf_factor_exposure",
        "bcf_longitudinal",
        "bcf_ordinal",
        "cohort_anchored_event_study",
        "ddd_heterogeneous",
        "did_misclassified",
        "did_workflow",
        "dose_response",
        "lcsf",
        "ml_bounds",
        "mswitch_lrtest",
        "parallel_trends_robustness",
        "rd_boost",
        "rwd_rct_concordance",
        "synthesise_evidence",
    }
)

FORMS = ("summary", "to_latex", "to_markdown", "to_html", "_repr_html_")
NINETY_FIVE = re.compile(r"\b95 ?\\?%")


@functools.lru_cache(maxsize=1)
def _examples() -> Dict[str, str]:
    return {n: e for n, e in examples().items() if level_argument(n)}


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


def _fit(name: str, alpha: float) -> Any:
    key = level_argument(name)
    default = inspect.signature(getattr(sp, name)).parameters[key].default
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        args = _first_call(name, _examples()[name])
        if args is None:
            pytest.skip("the example cannot be repeated with another level")
        args = copy.deepcopy(args)
        args[key] = _value(default, alpha)
        try:
            return _call(name, args)
        except (ImportError, sp.exceptions.StatsPAIError) as exc:
            pytest.skip(f"the example does not run by itself: {exc}"[:120])


def _tidy_defaults_to_the_level_of_the_fit(fit: Any) -> None:
    """``tidy()`` of a 90% fit has the limits of ``tidy(conf_level=0.90)``.

    Rows without stored limits, and rows whose limits are not symmetric about
    the estimate (draws, another scale), have no such identity and are left
    out.
    """
    try:
        known = inspect.signature(fit.tidy).parameters
        plain, asked = fit.tidy(), fit.tidy(conf_level=0.90)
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


@pytest.mark.parametrize("name", sorted(set(_examples()) - SLOW))
def test_the_level_reaches_the_result_and_its_label(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # some examples write a table or a figure
    fit = _fit(name, 0.10)
    ninety = _texts(fit)
    if name not in FIXED_TIDY:
        _tidy_defaults_to_the_level_of_the_fit(fit)
    if name not in FIXED_TEXT:
        wrong = [
            f"{form}: {line.strip()[:100]}"
            for form, text in ninety.items()
            for line in text.splitlines()
            if NINETY_FIVE.search(line)
        ]
        assert not wrong, f"sp.{name} at 90% prints\n" + "\n".join(wrong[:5])
    if name in NO_INTERVAL:
        return
    moved = scan(name, _examples()[name])
    if moved is None or moved:
        return
    assert ninety != _texts(
        _fit(name, 0.05)
    ), f"no number and no text of sp.{name} depends on {level_argument(name)}="


def test_exemptions_name_functions_and_a_reason():
    exempt = set(NO_INTERVAL) | set(FIXED_TEXT) | set(FIXED_TIDY)
    assert exempt | SLOW <= set(_examples())
    for why in (*NO_INTERVAL.values(), *FIXED_TEXT.values(), *FIXED_TIDY.values()):
        assert len(why) > 20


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
