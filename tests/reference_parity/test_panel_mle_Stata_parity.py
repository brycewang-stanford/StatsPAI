"""``sp.panel(method="mle")`` against Stata 18 ``xtreg, mle``.

Fixture: ``_fixtures/_generate_panel_mle_stata.do`` (Stata run to convergence)
on ``_fixtures/panel_ec_data.csv``.

Until 1.64.0 the variance ratio was the point where comparing values of the
likelihood stopped: about 1e-6 (relative) from the maximum, by an amount that
differed between macOS and Linux. A coefficient close to zero showed it in the
fifth digit.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.panel._re_mle import _concentrated_fit, re_scores

FIX = Path(__file__).with_name("_fixtures")
SAMPLES = ["balanced", "unbalanced", "holes"]
TERMS = ["x1", "x2", "w", "zs"]


def _sample(name):
    d = pd.read_csv(FIX / "panel_ec_data.csv")
    d["zs"] = ((d.id * 7 + d.t * 5) % 11) / 10
    if name == "unbalanced":
        return d[d.keep == 1]
    if name == "holes":
        return d[d.holes == 1]
    return d


def _stata(name):
    out = {}
    text = (FIX / "panel_mle_stata.txt").read_text(encoding="utf-8")
    for line in text.splitlines()[1:]:
        sample, term, b, se = line.split()
        if sample == name:
            out[term] = (float(b), np.nan if se == "." else float(se))
    return out


@pytest.mark.parametrize("name", SAMPLES)
def test_matches_stata_xtreg_mle(name):
    ref = _stata(name)
    fit = sp.panel(
        _sample(name), "y ~ x1 + x2 + w + zs", entity="id", time="t", method="mle"
    )
    info = fit.model_info
    for term in TERMS:
        assert fit.params[term] == pytest.approx(ref[term][0], rel=1e-7)
        assert fit.std_errors[term] == pytest.approx(ref[term][1], rel=1e-6)
    assert info["sigma_u"] == pytest.approx(ref["sigma_u"][0], rel=1e-8)
    assert info["sigma_e"] == pytest.approx(ref["sigma_e"][0], rel=1e-8)
    assert info["sigma_u_se"] == pytest.approx(ref["sigma_u"][1], rel=1e-6)
    assert info["ll"] == pytest.approx(ref["ll"][0], rel=1e-12)


@pytest.mark.parametrize("name", SAMPLES)
def test_the_score_is_zero_at_the_estimate(name):
    """First-order condition, in units of the sampling error of the score."""
    d = _sample(name)
    X = np.column_stack([np.ones(len(d)), d[TERMS].to_numpy(float)])
    codes = pd.factorize(d.id, sort=True)[0]
    y = d.y.to_numpy(float)
    scores = re_scores(y, X, codes, *_concentrated_fit(y, X, codes))
    scaled = scores.sum(axis=0) / np.sqrt((scores**2).sum(axis=0))
    assert np.max(np.abs(scaled)) < 1e-10


def test_no_random_effect_stays_on_the_boundary():
    """Panels that differ less than chance allows: sigma_u is exactly zero."""
    rng = np.random.default_rng(3)
    e = rng.normal(size=(40, 5))
    e -= e.mean(axis=1, keepdims=True)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(40), 5),
            "t": np.tile(np.arange(5), 40),
            "x": rng.normal(size=200),
        }
    )
    d["y"] = 1.0 + 0.5 * d.x + e.ravel()
    fit = sp.panel(d, "y ~ x", entity="id", time="t", method="mle")
    assert fit.model_info["sigma_u"] == 0.0
    ols = sp.regress("y ~ x", data=d)
    assert fit.params["x"] == pytest.approx(ols.params["x"], rel=1e-10)
