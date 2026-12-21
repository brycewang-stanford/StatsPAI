"""``sp.power_rd`` vs rdpower 3.0 (Cattaneo, Titiunik and Vazquez-Bare) at
full precision.

* Stata ``rdpow`` (the r-class program behind ``rdpower``) without data
  stores ``r(se_rbc)`` / ``r(power_rbc)`` in double precision
  (``_fixtures/power_rd_Stata.csv`` from ``_generate_power_rd_Stata.do``).
  ``map_*`` rows pin the conventional power of ``sp.power_rd`` (its default)
  at ``V = sigma^2 C_K / f``, n = 2 m observations, ``nsamples(m m m m)``
  ``sampsi(m m)``; ``rbc_*`` rows pin the robust bias-corrected mode
  (``variance=``, ``nsamples=``, ``sampsi=``) with asymmetric inputs.
* R ``rdpower`` with data (``_fixtures/power_rd_R.json`` from
  ``_generate_power_rd_R.R``) returns the variances, bandwidths and sample
  sizes it used together with ``se.rbc`` / ``power.rbc``: the same map on a
  second implementation. R without data stops with
  "object 'Vl.cl' not found", so data are needed there.

Tolerance 1e-12 relative (observed below 1e-14); the kernel constants C_K
themselves are checked by quadrature in ``test_design2_power_parity.py``.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility

_FIX = pathlib.Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(_FIX / "power_rd_Stata.csv").set_index("id")
R_REF = json.loads((_FIX / "power_rd_R.json").read_text(encoding="utf-8"))
R_CASES = sorted(k for k in R_REF if not k.startswith("_"))

#: kernel, sigma, density of each map_* row: V = sigma^2 C_K / f.
MAP = {
    "map_tri": ("triangular", 1.0, 1.0),
    "map_uni": ("uniform", 1.0, 1.0),
    "map_epa": ("epanechnikov", 1.0, 1.0),
    "map_tri_s2": ("triangular", 2.0, 1.0),
    "map_tri_f2": ("triangular", 1.0, 2.0),
    "map_uni_s15": ("uniform", 1.5, 0.5),
    "map_epa_s05": ("epanechnikov", 0.5, 1.25),
    "map_tri_h1": ("triangular", 1.0, 1.0),
    "map_tri_zero": ("triangular", 1.0, 1.0),
    "map_tri_neg": ("triangular", 1.0, 1.0),
}
RBC = [k for k in STATA.index if k.startswith("rbc_")]
RTOL = 1e-12


def test_fixture_rows_are_complete():
    assert set(MAP) | set(RBC) == set(STATA.index)
    assert len(RBC) == 6 and len(R_CASES) == 5


@pytest.mark.parametrize("key", sorted(MAP))
def test_conventional_power_is_rdpow_power_map(key):
    row = STATA.loc[key]
    kernel, sigma, f = MAP[key]
    from statspai.power.power import _BOUNDARY_LL_CONSTANT

    # the variance constant handed to rdpow is sigma^2 C_K / f
    assert row["Vl_rb"] == pytest.approx(
        sigma**2 * _BOUNDARY_LL_CONSTANT[kernel] / f, rel=1e-15
    )
    got = sp.power_rd(
        n=row["N_l"] + row["N_r"],
        effect_size=row["tau"],
        bandwidth=row["samph_l"],
        kernel=kernel,
        density_at_cutoff=f,
        alpha=row["alpha"],
        sigma=sigma,
    )
    assert float(got.power) == pytest.approx(row["power_rbc"], rel=RTOL)


@pytest.mark.parametrize("key", RBC)
def test_rbc_mode_is_rdpow_without_data(key):
    row = STATA.loc[key]
    got = sp.power_rd(
        None,
        row["tau"],
        bandwidth=(row["samph_l"], row["samph_r"]),
        alpha=row["alpha"],
        variance=(row["Vl_rb"], row["Vr_rb"]),
        nsamples=(row["N_l"], row["N_h_l"], row["N_r"], row["N_h_r"]),
        sampsi=(row["sampsi_l"], row["sampsi_r"]),
    )
    assert got.params["se"] == pytest.approx(row["se_rbc"], rel=RTOL)
    assert float(got.power) == pytest.approx(row["power_rbc"], rel=RTOL)
    assert got.params["inference"] == "robust_bias_corrected"


def test_rbc_power_ignores_bias_as_rdpow_does():
    a, b = STATA.loc["rbc_asym"], STATA.loc["rbc_bias"]
    assert (a["bias_l"], b["bias_l"]) == (0.0, 0.01)
    assert a["power_rbc"] == b["power_rbc"]


def test_rbc_size_is_alpha():
    row = STATA.loc["rbc_size"]
    assert row["power_rbc"] == pytest.approx(row["alpha"], rel=1e-15)


@pytest.mark.parametrize("case", R_CASES)
@pytest.mark.parametrize("which", ["default", "sampsi"])
def test_rbc_mode_is_r_rdpower_on_data(case, which):
    """R reports the in-bandwidth counts of the default run as sampsi; a run
    with sampsi= given rescales from them (rdpower's nsamples)."""
    ref = R_REF[case][which]
    base = R_REF[case]["default"]
    got = sp.power_rd(
        None,
        ref["tau"],
        bandwidth=(ref["samph.l"], ref["samph.r"]),
        alpha=ref["alpha"],
        variance=(ref["Vl.rb"], ref["Vr.rb"]),
        nsamples=(ref["N.l"], base["sampsi.l"], ref["N.r"], base["sampsi.r"]),
        sampsi=(ref["sampsi.l"], ref["sampsi.r"]),
    )
    assert got.params["se"] == pytest.approx(ref["se.rbc"], rel=RTOL)
    assert float(got.power) == pytest.approx(ref["power.rbc"], rel=RTOL)


def test_rbc_default_sampsi_and_total_n_agree():
    """Without sampsi the power is at the pilot's own in-bandwidth counts,
    i.e. at N~ = N_l + N_r; without nsamples N~ is n."""
    row = STATA.loc["rbc_asym"]
    kw = dict(
        bandwidth=(row["samph_l"], row["samph_r"]),
        variance=(row["Vl_rb"], row["Vr_rb"]),
    )
    a = sp.power_rd(
        None, 0.2, nsamples=(row["N_l"], row["N_h_l"], row["N_r"], row["N_h_r"]), **kw
    )
    b = sp.power_rd(row["N_l"] + row["N_r"], 0.2, **kw)
    assert a.n == b.n == row["N_l"] + row["N_r"]
    assert float(a.power) == pytest.approx(float(b.power), rel=1e-15)


def test_rbc_power_curve_over_effect_and_n():
    kw = dict(bandwidth=0.3, variance=(5.0, 6.0))
    curve = sp.power_rd([500, 1000, 4000], 0.2, **kw).power
    assert np.all(np.diff(curve) > 0)
    se = np.sqrt((5.0 + 6.0) / (np.array([500, 1000, 4000]) * 0.3))
    z = stats.norm.ppf(0.975)
    want = stats.norm.cdf(0.2 / se - z) + stats.norm.cdf(-0.2 / se - z)
    np.testing.assert_allclose(curve, want, rtol=1e-13)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(variance=(4.8, 3.0)), "bandwidth"),
        (dict(variance=(4.8, -1.0), bandwidth=0.5), "positive"),
        (dict(variance=(4.8, 3.0), bandwidth=0.5, sigma=2.0), "do not enter"),
        (dict(variance=(4.8, 3.0), bandwidth=0.5, sampsi=(10, 10)), "nsamples"),
        (dict(nsamples=(10, 5, 10, 5)), "variance"),
        (dict(bandwidth=(0.4, 0.5)), "pair of bandwidths"),
    ],
)
def test_invalid_combinations_raise(kwargs, match):
    with pytest.raises(MethodIncompatibility, match=match):
        sp.power_rd(1000, 0.2, **kwargs)


def test_nsamples_with_n_or_inconsistent_counts_raise():
    kw = dict(variance=(4.8, 3.0), bandwidth=0.5)
    with pytest.raises(MethodIncompatibility, match="n=None"):
        sp.power_rd(1000, 0.2, nsamples=(100, 50, 100, 50), **kw)
    with pytest.raises(MethodIncompatibility, match="exceed"):
        sp.power_rd(None, 0.2, nsamples=(100, 150, 100, 50), **kw)
