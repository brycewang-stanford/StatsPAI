"""rmst, balke_pearl, dea, dea_boot and gformula_mc against Stata.

Their other reference is R. Generator:
``_fixtures/_generate_side_s2_misc_Stata.do`` -- ``strmst2`` (SSC),
``bpbounds`` (st0232), ``teradial`` / ``teradialbc`` (st0444) and
``gformula`` (SSC). All are deterministic but the bootstrap of
``teradialbc``, which is held to Monte Carlo error.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s2_misc_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=["."],
)["value"].astype(float)


def ref(key):
    if key in S.index:
        return float(S[key])
    k = [i for i in S.index if i.startswith(f"{key}[")]
    assert k, key
    return S[k].to_numpy()


def close(ours, want, rtol=1e-9, atol=0.0):
    ours = np.asarray(ours, float).ravel()
    np.testing.assert_allclose(ours, np.ravel(want), rtol=rtol, atol=atol)


@pytest.mark.parametrize("tau", [4, 8])
def test_rmst_strmst2(tau):
    """strmst2 sums in single precision (gaps of 8e-9 in the
    estimates, 3e-7 in the contrast p-values), hence 1e-7 and 1e-6."""
    df = pd.read_csv(FIX / "survival_weighted_data.csv")
    r = sp.rmst(df, "time", "event", group="a", tau=tau)
    arms = r.table.set_index("group")
    for g in (0, 1):
        want = ref(f"rmst.{tau}.arm{g}")  # RMST then RMTL: est, se, limits
        close(
            arms.loc[str(g), ["rmst", "se", "ci_lower", "ci_upper"]],
            want[:4],
            rtol=1e-7,
        )
        close(arms.loc[str(g), "rmtl"], want[4], rtol=1e-7)
    cols = ["estimate", "ci_lower", "ci_upper", "p_value"]
    close(r.contrasts[cols], ref(f"rmst.{tau}.contrast"), rtol=1e-6)


BP = pd.read_csv(FIX / "nonpar1_bp_cells.csv")


@pytest.mark.parametrize("case", sorted(BP["case"].unique()))
def test_balke_pearl_bpbounds(case):
    cells = BP[BP["case"] == case]
    rows = cells.loc[cells.index.repeat(cells["n"]), ["z", "d", "y"]]
    r = sp.balke_pearl(rows, y="y", treat="d", instrument="z")
    ours = [r.lower, r.upper]
    close(ours, [ref(f"bp.{case}.bplb"), ref(f"bp.{case}.bpub")], atol=1e-15)
    if ref(f"bp.{case}.monoinequality") == 1:
        mono = [r.lower_monotone, r.upper_monotone]
        want = [ref(f"bp.{case}.monobplb"), ref(f"bp.{case}.monobpub")]
        close(mono, want, atol=1e-15)


def test_balke_pearl_bpbounds_counts_an_empty_cell_as_one():
    """``bpbounds y (d = z) [fw=n]`` against ``bpboundsi`` on the same counts."""
    cells = BP[BP["case"] == "vitamin_a"].assign(n=lambda d: d["n"].clip(lower=1))
    rows = cells.loc[cells.index.repeat(cells["n"]), ["z", "d", "y"]]
    r = sp.balke_pearl(rows, y="y", treat="d", instrument="z")
    want = [ref("bp.vitamin_a.fw_lower"), ref("bp.vitamin_a.fw_upper")]
    close([r.lower, r.upper], want)
    assert abs(ref("bp.vitamin_a.bpub") - want[1]) > 1e-4


UNITS = pd.read_csv(FIX / "dea_units.csv")
IN, OUT = ["x1", "x2"], ["y1", "y2"]


@pytest.mark.parametrize("orientation, base", [("in", "input"), ("out", "output")])
@pytest.mark.parametrize(
    "rts, stata", [("crs", "crs"), ("drs", "nirs"), ("vrs", "vrs")]
)
def test_dea_teradial(rts, stata, orientation, base):
    r = sp.dea(UNITS, IN, OUT, rts=rts, orientation=orientation)
    close(r.efficiency, ref(f"dea.{stata}.{base}"))


def test_dea_boot_teradialbc():
    """Same resampling law, 24 biases, standard errors and intervals at once.

    teradialbc does not report its bandwidth; 0.0258 makes the *sum* of the 24
    biases agree, and the unit-by-unit agreement is the test. The input-based
    run is not used: teradialbc bootstraps the input score itself, sp.dea_boot
    (as Benchmarking::dea.boot) its reciprocal, a different correction. Under
    rts(vrs) teradialbc aborts Stata on these data.
    """
    reps = 2000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.dea_boot(
            UNITS,
            IN,
            OUT,
            rts="crs",
            orientation="out",
            reps=reps,
            seed=0,
            bandwidth=0.0258,
        )
    t = r.table
    assert np.all(ref("deab.output.realreps") == 3000)
    close(t["efficiency"], ref("dea.crs.output"))
    # tebc = te - bias, on both sides
    close(t["efficiency"] - ref("deab.output.biasboot"), ref("deab.output.tebc"))
    se = np.sqrt(ref("deab.output.varboot"))
    noise = se * np.sqrt(1 / reps + 1 / 3000)
    z = (t["bias_corrected"] - ref("deab.output.tebc")) / noise
    assert np.abs(z).max() < 4.5
    np.testing.assert_allclose(t["se"], se, rtol=0.10)
    # sp.dea_boot reports the basic interval 2 d - q of Benchmarking::dea.boot,
    # teradialbc the ratio form d^2 / q, rebuilt here from the replicates.
    # Standard error of a 2.5 % quantile: about 2.7 standard errors of a mean.
    d = t["efficiency"].to_numpy()
    for p, key in ((0.975, "telow"), (0.025, "teupp")):
        limit = d**2 / np.quantile(r.replicates, p, axis=0)
        gap = np.abs(limit - ref(f"deab.output.{key}"))
        assert np.all(gap < 4.5 * 2.7 * noise + 1e-3)


WIDE = pd.read_csv(FIX / "teffects_wide.csv")


@pytest.mark.parametrize("m", [0, 1])
def test_gformula_mc_gformula(m):
    """E[Y(1, m)] - E[Y(0, m)]: gformula's controlled direct effect.

    gformula simulates both arms on the same random numbers, as
    ``common_random_numbers=True`` does, so with linear models the contrast is
    the closed-form limit in every seed. It stores the simulated data in
    single precision, hence 1e-8.
    """
    cl, cy = ref("gf.cl"), ref("gf.cy")  # [L0, A0, _cons], [L0, A0, L1, A1, _cons]
    limit = cy[1] + cy[2] * cl[1]
    fit = sp.gformula_mc(
        WIDE,
        treatment_cols=["A0", "A1"],
        confounder_cols=[["L0"], ["L1"]],
        outcome_col="Y",
        strategy=(1, m),
        control_strategy=(0, m),
        n_simulations=1000,
        bootstrap=0,
        seed=1,
        common_random_numbers=True,
    )
    assert fit.contrast_value == pytest.approx(limit, rel=1e-10)
    theirs = ref(f"gf.cde{m}")
    assert len(theirs) == 3
    close(np.full(3, fit.contrast_value), theirs, rtol=1e-8)
