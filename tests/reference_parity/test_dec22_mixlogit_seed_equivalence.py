"""Seed-replicated equivalence of ``sp.bayes_mixlogit`` with
``bayesm::rhierMnlRwMixture`` (parity round 2026-12-22). Evidence grade T3:
equivalence of the posterior sampled, not parity, no digit is pinned.

Protocol (``_fixtures/_generate_dec22_mixlogit_py.py``, written before the
study was run): one normal component, mu | Sigma ~ N(0, Sigma / 0.01),
Sigma ~ IW(5, 5 I) on both sides (bayesm's defaults, passed explicitly);
150 decision makers x 12 occasions x 3 alternatives
(``dec22_mixlogit.csv``); 20 runs per side, seeds 1000 + 100000 k,
k = 101..120, 20,000 kept draws after 5,000 of burn-in (from a pilot on
k = 201..204: smallest effective sample size at least 400 per run on each
side); posterior means within 0.1 posterior standard deviations and log
ratios of posterior standard deviations within 0.1, every quantity, by two
one-sided tests at 5 percent with Welch degrees of freedom.

Quantities: the mean, standard deviations and correlation of the normal of
the coefficients, and the first decision maker's two coefficients.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FIX = Path(__file__).parent / "_fixtures"
DELTA_MEAN = 0.1  # posterior standard deviations
DELTA_LOG_SD = 0.1
SEEDS = [1000 + 100000 * k for k in range(101, 121)]


def _runs(name):
    d = json.loads((FIX / name).read_text(encoding="utf-8"))
    return d, tuple(
        pd.DataFrame(np.array(d[c], dtype=float), columns=d["names"], index=d["seeds"])
        for c in ("mean", "sd")
    )


def _upper(a, b):
    """Upper 95 percent bound of ``|mean(a) - mean(b)|`` (Welch)."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


def test_protocol_is_the_one_written_down():
    for name in ("dec22_mixlogit_py.json", "dec22_mixlogit_R.json"):
        d, (mean, _) = _runs(name)
        assert d["seeds"] == SEEDS and (d["draws"], d["burnin"]) == (20000, 5000)
        assert list(mean.columns) == [
            "mean_price",
            "mean_feat",
            "sd_price",
            "sd_feat",
            "corr(price,feat)",
            "unit0:price",
            "unit0:feat",
        ]


def test_posterior_means_and_sds_are_equivalent_to_bayesm():
    _, (our_mean, our_sd) = _runs("dec22_mixlogit_py.json")
    _, (ref_mean, ref_sd) = _runs("dec22_mixlogit_R.json")
    upper = _upper(our_mean, ref_mean) / ref_sd.mean()
    assert upper.max() < DELTA_MEAN, upper.round(4).to_dict()
    upper_sd = _upper(np.log(our_sd), np.log(ref_sd))
    assert upper_sd.max() < DELTA_LOG_SD, upper_sd.round(4).to_dict()
