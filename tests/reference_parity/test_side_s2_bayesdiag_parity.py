"""MCMC diagnostics against Stata ``bayesstats`` (their other reference is R
coda). Generator: ``_fixtures/_generate_side_s2_bayesdiag_Stata.do``. The draws
are part of the fixture, so both programs summarise the same numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s2_bayesdiag_Stata.csv", index_col="key", skipinitialspace=True
)["value"].astype(float)
NAMES = ["x1", "x2", "cons"]
CHAINS = {
    str(k): g[NAMES]
    for k, g in pd.read_csv(FIX / "side_s2_bayesdiag_chains.csv").groupby("chain")
}
CHAINS["all"] = pd.concat([CHAINS[k] for k in "123"], ignore_index=True)
LEVELS = {"80": 0.80, "87.3": 0.873, "95": 0.95}


def ref(key):
    """One Stata matrix, three rows (parameters)."""
    return S[S.index.str.startswith(key + "[")].to_numpy().reshape(3, -1)


@pytest.mark.parametrize("chain", ["1", "2", "3"])
def test_mcmc_ess_bayesstats(chain):
    ours = sp.mcmc_ess(CHAINS[chain], convention="stata")
    np.testing.assert_allclose(ours, ref(f"ess_{chain}")[:, 0], rtol=1e-12)


def test_mcmc_ess_of_several_chains_adds_up():
    total = sum(sp.mcmc_ess(CHAINS[k], convention="stata") for k in "123")
    np.testing.assert_allclose(total, ref("ess_all")[:, 0], rtol=1e-12)


@pytest.mark.parametrize("lev", LEVELS)
@pytest.mark.parametrize("chain", ["1", "2", "3", "all"])
def test_mcmc_summary_bayesstats(chain, lev):
    """Mean, sd, MCSE, median, limits. (1 - .8) / 2 falls short of .1 in
    binary, so Stata reads n q = 70 as fractional for that lower limit and
    reports the 70th draw instead of the mean of the 70th and the 71st."""
    a = LEVELS[lev]
    low = (1 - a) / 2 - (1e-6 if lev == "80" else 0.0)
    out = sp.mcmc_summary(
        CHAINS[chain], quantiles=(low, 0.5, (1 + a) / 2), convention="stata"
    )
    r = ref(f"eq{lev}_{chain}")
    np.testing.assert_allclose(out["mean"], r[:, 0], rtol=1e-12)
    np.testing.assert_allclose(out.filter(like="q"), r[:, [4, 3, 5]], rtol=1e-12)
    if chain != "all":
        np.testing.assert_allclose(out["sd"], r[:, 1], rtol=1e-12)
        np.testing.assert_allclose(out["ts_se"], r[:, 2], rtol=1e-12)
    else:
        # the pooled chain has one sd in our table; Stata reports the root of
        # (n - 1) / n W + B / n and adds up the sizes of the chains
        per = [sp.mcmc_summary(CHAINS[k]) for k in "123"]
        n = len(CHAINS["1"])
        within = np.mean([p["sd"] ** 2 for p in per], axis=0)
        between = np.var([p["mean"] for p in per], axis=0, ddof=1)
        sd = np.sqrt((n - 1) / n * within + between)
        np.testing.assert_allclose(sd, r[:, 1], rtol=1e-12)
        size = sum(sp.mcmc_ess(CHAINS[k], convention="stata") for k in "123")
        np.testing.assert_allclose(sd / np.sqrt(size), r[:, 2], rtol=1e-12)


@pytest.mark.parametrize("lev", LEVELS)
@pytest.mark.parametrize("chain", ["1", "2", "3", "all"])
def test_hpd_interval_bayesstats(chain, lev):
    out = sp.hpd_interval(CHAINS[chain], prob=LEVELS[lev])
    np.testing.assert_allclose(out, ref(f"hpd{lev}_{chain}")[:, 4:], rtol=1e-12)


def test_gelman_rubin_bayesstats():
    out = sp.gelman_rubin([CHAINS[k] for k in "123"])
    rc = S[S.index.str.startswith("grubin_Rc[")].to_numpy()
    np.testing.assert_allclose(out.table["psrf"], rc, rtol=1e-12)
    assert rc.max() == pytest.approx(float(out.table["psrf"].max()), rel=1e-12)


def test_the_default_stays_coda():
    x = CHAINS["1"]
    pd.testing.assert_series_equal(sp.mcmc_ess(x), sp.mcmc_ess(x, convention="coda"))
    with pytest.raises(Exception, match="convention"):
        sp.mcmc_ess(x, convention="r")
    with pytest.raises(Exception, match="convention"):
        sp.mcmc_summary(x, convention="r")
