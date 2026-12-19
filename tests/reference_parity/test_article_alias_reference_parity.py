"""Article-facing aliases against the R / Stata fixtures of their back-ends.

``sp.causal_discovery``, ``sp.matrix_completion``, ``sp.partial_identification``
and ``sp.conformal_ite`` rename arguments and dispatch; the numbers come from
estimators that already have frozen cross-language fixtures. A dispatcher
can still be wrong (a dropped keyword, a wrong back-end, a swapped column),
so each alias is called here on the same bytes and held to the same
reference numbers as its back-end:

* ``sp.causal_discovery(method="pc" | "fci" | "ges")``: ``pcalg::pc`` and
  ``pcalg::fci`` on ``ness_gaussian.csv`` / ``ness_latent.csv``
  (``ness_causal_ai_R.json``), ``pcalg::ges`` on the first eight graphs of
  ``ges_pcalg_R.json``. Graphs are compared edge for edge, mark for mark.
* ``sp.matrix_completion``: ``MCPanel::mcnnm_fit`` at two penalties with
  two-way and no fixed effects (``did_synth_mc_R.json``); ATT and the whole
  completed matrix to 1e-9, the band of that fixture (two iterative solvers
  with different update orders).
* ``sp.partial_identification``: Stata ``tebounds`` (worst-case bounds) and
  ``leebounds`` (upper bound, its analytic variance, trimming share) from
  ``teffects_Stata.json``; 1e-10, the band of that fixture.
* ``sp.conformal_ite``: ``cfcausal`` split-conformal bands in a randomized
  design (``conformal_cfcausal_R.json``); 1e-12.

Not covered: ``causal_discovery(method="notears" | "lingam")`` (their
references are Python packages) and ``partial_identification(method="iv")``
(no cross-language fixture).
"""

from __future__ import annotations

import importlib.util
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import statspai as sp

HERE = Path(__file__).parent
FX = HERE / "_fixtures"


def _json(name: str):
    return json.loads((FX / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# causal_discovery
# ---------------------------------------------------------------------------

NESS = _json("ness_causal_ai_R.json")


def test_causal_discovery_pc_is_pcalgs_cpdag():
    df = pd.read_csv(FX / "ness_gaussian.csv")
    out = sp.causal_discovery(df, method="pc", alpha=0.05)
    want = NESS["pc_gaussian"]
    assert sorted(out["edges"]) == sorted(tuple(e) for e in want["directed"])
    assert sorted(tuple(sorted(e)) for e in out["undirected_edges"]) == sorted(
        tuple(sorted(e)) for e in want["undirected"]
    )
    ours = {tuple(sorted(k)): sorted(v) for k, v in out["separating_sets"].items()}
    assert len(ours) == len(want["sepsets"])
    for row in want["sepsets"]:
        assert ours[tuple(sorted((row["x"], row["y"])))] == sorted(row["s"])


@pytest.mark.parametrize(
    "csv,key,alpha",
    [
        ("ness_gaussian.csv", "fci_gaussian", 0.05),
        ("ness_latent.csv", "fci_latent", 0.01),
    ],
)
def test_causal_discovery_fci_is_pcalgs_pag(csv, key, alpha):
    out = sp.causal_discovery(pd.read_csv(FX / csv), method="fci", alpha=alpha)
    assert sorted(out.edges) == sorted(tuple(e) for e in NESS[key])


def test_causal_discovery_variables_restricts_the_search():
    """``variables=`` selects the columns before the back-end runs: with an
    extra column in the frame, the PAG of the named columns is pcalg's."""
    df = pd.read_csv(FX / "ness_latent.csv")
    cols = list(df.columns)
    wide = df.assign(extra=df[cols[0]] + df[cols[-1]])
    out = sp.causal_discovery(wide, method="fci", variables=cols, alpha=0.01)
    assert sorted(out.edges) == sorted(tuple(e) for e in NESS["fci_latent"])


def _ges_datasets():
    spec = importlib.util.spec_from_file_location(
        "_ges_fixture_data", HERE / "test_ges_pcalg_parity.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_datasets()


def test_causal_discovery_ges_is_pcalgs_cpdag():
    reference = _json("ges_pcalg_R.json")
    datasets = _ges_datasets()
    names = sorted(datasets)[:8]
    for name in names:
        df = pd.read_csv(io.StringIO(datasets[name]))
        got = sp.causal_discovery(df, method="ges").adjacency
        want = np.asarray(reference[name]["amat"], dtype=int)
        np.testing.assert_array_equal(got, want, err_msg=name)


# ---------------------------------------------------------------------------
# matrix_completion
# ---------------------------------------------------------------------------

MC = _json("did_synth_mc_R.json")
PANEL = pd.read_csv(FX / "did_synth_mc_panel.csv")


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("theta", [8, 20])
@pytest.mark.parametrize("fe,key", [("two-way", "twoway"), ("none", "none")])
def test_matrix_completion_equals_mcpanel(theta, fe, key):
    ref = MC["panel"][f"theta_{theta}"][key]
    res = sp.matrix_completion(
        PANEL,
        y="y",
        d="d",
        unit="unit",
        time="time",
        lambda_reg=float(theta),
        fixed_effects=fe,
        tol=1e-14,
        max_iter=20000,
        n_bootstrap=2,
    )
    assert res.model_info["converged"]
    assert _rel(res.estimate, ref["att"]) < 1e-9
    assert _rel(res.model_info["completed_matrix"], ref["fit"]) < 1e-9
    assert res.model_info["n_control_cells"] == ref["n_obs"]


# ---------------------------------------------------------------------------
# partial_identification
# ---------------------------------------------------------------------------

ST = _json("teffects_Stata.json")
CS = pd.read_csv(FX / "teffects_cs.csv")


@pytest.mark.parametrize(
    "assumption,key", [("none", "worst"), ("mts", "mts"), ("mts_mtr", "mts_mtr")]
)
def test_partial_identification_manski_equals_tebounds(assumption, key):
    r = sp.partial_identification(
        CS,
        "yb",
        "d",
        method="manski",
        y_lower=0,
        y_upper=1,
        assumption=assumption,
        n_bootstrap=5,
    )
    np.testing.assert_allclose(
        [r.model_info["lower_bound"], r.model_info["upper_bound"]],
        ST["tebounds"][key],
        rtol=1e-12,
        atol=1e-15,
    )


def test_partial_identification_horowitz_manski_equals_tebounds():
    r = sp.partial_identification(
        CS, "yb", "d", X=["x1", "x3"], method="horowitz_manski",
        y_lower=0, y_upper=1, n_boot=5,
    )  # fmt: skip
    np.testing.assert_allclose(
        [r.lower, r.upper], ST["tebounds"]["worst"], rtol=1e-12, atol=1e-15
    )


def test_partial_identification_lee_equals_leebounds():
    r = sp.partial_identification(
        CS, "ys", "d", method="lee", selection="s", se_method="analytic"
    )
    ref = ST["leebounds_d"]
    np.testing.assert_allclose(r.model_info["upper_bound"], ref["upper"], rtol=1e-10)
    np.testing.assert_allclose(
        r.model_info["se_upper"] ** 2, ref["V_upper"], rtol=1e-10
    )
    np.testing.assert_allclose(
        r.model_info["trimming_fraction"], ref["trim"], rtol=1e-12
    )
    # the lower bound: leebounds trims the control arm when the treatment is
    # flipped, and there its shipped number is Lee's quantile rule
    flip = CS.assign(dflip=1 - CS.d)
    r2 = sp.partial_identification(
        flip, "ys", "dflip", method="lee", selection="s", se_method="analytic"
    )
    ref2 = ST["leebounds_dflip"]
    np.testing.assert_allclose(r2.model_info["lower_bound"], ref2["lower"], rtol=1e-10)
    np.testing.assert_allclose(
        r2.model_info["se_lower"] ** 2, ref2["V_lower"], rtol=1e-10
    )


# ---------------------------------------------------------------------------
# conformal_ite
# ---------------------------------------------------------------------------

CF = _json("conformal_cfcausal_R.json")
CF_SPEC = _json("conformal_cfcausal_spec.json")
CF_DATA = pd.read_csv(FX / "conformal_cfcausal_data.csv")
RCT = CF_DATA[CF_DATA.block == "rct"].copy()
RCT["t"] = RCT["t"].astype(int)


def _same(got, ref) -> None:
    got = np.asarray(got, dtype=float)
    ref = np.array([float(v) for v in ref])
    assert got.shape == ref.shape
    np.testing.assert_array_equal(np.isposinf(got), np.isposinf(ref))
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(ref))
    fin = np.isfinite(ref)
    np.testing.assert_allclose(got[fin], ref[fin], rtol=1e-12, atol=1e-12)


# two of the four fixture cases (each takes seconds); one has the conformal
# rank below the calibration size
@pytest.mark.parametrize("key", ["42_0.25_0.05", "7_0.4_0.2"])
def test_conformal_ite_bands_equal_cfcausal(key):
    seed, frac, alpha = key.split("_")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.conformal_ite(
            RCT,
            y="y",
            d="t",
            X=["x1", "x2"],
            model=LinearRegression(),
            alpha=float(alpha),
            calib_fraction=float(frac),
            random_state=int(seed),
        )
    ref = CF["cate"][key]
    _same(res.model_info["cate"], ref["cate"])
    _same(res.model_info["cate_lower"], ref["lower"])
    _same(res.model_info["cate_upper"], ref["upper"])
