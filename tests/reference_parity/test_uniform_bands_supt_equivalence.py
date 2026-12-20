"""``sp.uniform_bands`` against ``mvtnorm`` and ``multcomp`` (grade T3).

The sup-t critical value ``c`` is the 1 - alpha quantile of
``max_j |Z_j|``, ``Z ~ N(0, R)``. ``sp.uniform_bands`` takes it from 100,000
Gaussian draws, R can integrate it (``mvtnorm::pmvnorm``, solved for ``c``),
so one side is random and the other is not. Both sides use the same four
event-study covariances (Callaway-Sant'Anna, Sun-Abraham, dynamic TWFE,
did2s), which ``test_event_study_vcov_R_parity.py`` pins at 1e-9.

**Plan, written before the reference was computed.**

* Cells: four estimators times four bands (all event times at 5% and 10%,
  the post-treatment block and the pre-treatment block at 5%).
* 40 seeds ``1000 + 100000 k`` at the default number of draws.
* Margins: 0.005 for the seed mean of ``c``, so that each end of the band is
  within 0.005 standard errors of the coefficient, twenty times stricter
  than the usual 0.1 of a sampling standard error; 0.002 for the seed mean
  of the sup-t p-value.
* Two one-sided tests at 5% with ``t(39)``; every cell has to pass.

Given ``c`` nothing is random: the band equals
``confint(glht(parm(b, V)), calpha = c)`` of ``multcomp``, and the largest
absolute t statistic equals R's, both at 1e-9.

The seeds are run live (100,000 normal draws take milliseconds), so the
statement is tested on every platform.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import statspai as sp

from .test_event_study_vcov_R_parity import fits  # noqa: F401  (fixture)

_FIX = Path(__file__).parent / "_fixtures"
FILES = {"R": "uniform_bands_supt_R.json"}
REF = json.loads((_FIX / FILES["R"]).read_text(encoding="utf-8"))
KEYS = ("cs", "sunab", "twfe", "did2s")
CELLS = ("all_05", "all_10", "post_05", "pre_05")
SEEDS = [1000 + 100_000 * k for k in range(1, 41)]
MARGIN_CRIT, MARGIN_P = 0.005, 0.002


def _upper(draws, truth):
    draws = np.asarray(draws, dtype=float)
    half = stats.t.ppf(0.95, draws.size - 1) * draws.std(ddof=1) / np.sqrt(draws.size)
    return abs(draws.mean() - truth) + half


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("key", KEYS)
def test_critical_value_and_p_value_are_equivalent(fits, key, cell):  # noqa: F811
    ref = REF[key][cell]
    which = cell.split("_")[0]
    crit, p = [], []
    for seed in SEEDS:
        band = sp.uniform_bands(fits[key], which=which, alpha=ref["alpha"], seed=seed)
        crit.append(band.attrs["crit_uniform"])
        p.append(band.attrs["supt_pvalue"])
    assert _upper(crit, ref["crit"]) < MARGIN_CRIT
    assert _upper(p, ref["p"]) < MARGIN_P


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("key", KEYS)
def test_band_given_the_critical_value_equals_multcomp(fits, key, cell):  # noqa: F811
    ref = REF[key][cell]
    band = sp.uniform_bands(
        fits[key], which=cell.split("_")[0], alpha=ref["alpha"], seed=1
    )
    assert band["relative_time"].tolist() == ref["times"]
    assert band.attrs["max_t"] == pytest.approx(ref["max_t"], rel=1e-9)
    # the same band, its half-width rescaled from the drawn critical value
    # to R's
    ratio = ref["crit"] / band.attrs["crit_uniform"]
    centre = band["att"].to_numpy()
    scale = float(np.max(np.abs(np.asarray(ref["upper"]) - np.asarray(ref["lower"]))))
    for side, name in (("cband_lower", "lower"), ("cband_upper", "upper")):
        ours = centre + (band[side].to_numpy() - centre) * ratio
        # an end of the band can sit near zero: 1e-9 of the widest band
        np.testing.assert_allclose(ours, ref[name], rtol=0, atol=1e-9 * scale)
