"""Reference parity for the v0.10 DiD frontier:

- ``sp.did_imputation``     ↔  R didimputation::did_imputation (BJS 2024)
- ``sp.gardner_did``        ↔  R did2s::did2s (Gardner 2021)
- ``sp.wooldridge_did``     ↔  R etwfe::etwfe + emfx (Wooldridge 2021)

All three estimators target the same heterogeneous-effects-robust
ATT under staggered adoption.  We re-use the staggered DGP from
``cs_data.csv`` (true simple ATT ≈ 2.75) so all three references
share fixtures.

Tolerance: 1e-7 relative on the BJS and Gardner ATTs (observed 1.1e-8) and
1e-9 on the etwfe one under ``cohort_weighting='treated'``.

Each test skips gracefully when the corresponding R reference is
unavailable (R package missing or API mismatch).

References
----------
- Borusyak, K., Jaravel, X. and Spiess, J. (2024).
  "Revisiting Event Study Designs: Robust and Efficient Estimation."
  *Review of Economic Studies*. [@borusyak2024revisiting]
- Gardner, J. (2022). "Two-stage differences in differences."
  arXiv:2207.05943. [@gardner2022twostage]
- Wooldridge, J.M. (2021). "Two-way fixed effects, the two-way
  Mundlak regression, and difference-in-differences estimators."
  SSRN. [@wooldridge2021two]
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

import statspai as sp

_FIXTURE_DIR = pathlib.Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def cs_data():
    return pd.read_csv(_FIXTURE_DIR / "cs_data.csv")


@pytest.fixture(scope="module")
def r_reference():
    with open(_FIXTURE_DIR / "did_variants_R.json") as f:
        return json.load(f)


# ─── BJS did_imputation ─────────────────────────────────────────────────


def test_bjs_did_imputation_matches_R(cs_data, r_reference):
    bjs_meta = r_reference["bjs"]["meta"]
    if not bjs_meta.get("available", False):
        pytest.skip(f"R didimputation unavailable: {bjs_meta.get('error', '?')}")
    res = sp.did_imputation(
        data=cs_data,
        y="y",
        group="id",
        time="year",
        first_treat="first_treat",
    )
    py_att = float(res.estimate)
    r_att = r_reference["bjs"]["estimate"]
    rel = abs(py_att - r_att) / abs(r_att)
    assert rel < 1e-7, (  # observed 1.1e-8
        f"sp.did_imputation drifted from R didimputation by {rel:.1%} "
        f"(Python={py_att:.4f}, R={r_att:.4f})"
    )


def test_bjs_did_imputation_close_to_truth(cs_data, r_reference):
    if not r_reference["bjs"]["meta"].get("available", False):
        pytest.skip("BJS R reference unavailable")
    res = sp.did_imputation(
        data=cs_data,
        y="y",
        group="id",
        time="year",
        first_treat="first_treat",
    )
    assert abs(float(res.estimate) - 2.75) < 0.5


# ─── Gardner two-stage ─────────────────────────────────────────────────


def test_gardner_did_matches_R(cs_data, r_reference):
    g_meta = r_reference["gardner"]["meta"]
    if not g_meta.get("available", False):
        pytest.skip(f"R did2s unavailable: {g_meta.get('error', '?')}")
    res = sp.gardner_did(
        data=cs_data,
        y="y",
        group="id",
        time="year",
        first_treat="first_treat",
    )
    py_att = float(res.estimate)
    r_att = r_reference["gardner"]["estimate"]
    rel = abs(py_att - r_att) / abs(r_att)
    assert rel < 1e-7, (  # observed 1.1e-8, fixest's demeaning tolerance
        f"sp.gardner_did drifted from R did2s by {rel:.1%} "
        f"(Python={py_att:.4f}, R={r_att:.4f})"
    )


# ─── Wooldridge etwfe ──────────────────────────────────────────────────


def test_wooldridge_did_matches_R(cs_data, r_reference):
    """sp.wooldridge_did against R etwfe on the shared staggered fixture.

    This assertion was an ``xfail(strict=False)`` from v1.11 to v1.26,
    recording that sp.wooldridge_did returned 2.15 against R's 2.75 -- a
    ~22% downward bias -- with the note "likely a cohort-weighting
    difference in the Mundlak transform". The note was wrong (reweighting
    the reported cohort ATTs only reaches 2.21) and the non-strict xfail
    meant the defect could neither fail nor announce a fix.

    The cause was that the headline and ``detail`` were read off a
    *separate* cohort x post regression carrying one post dummy per
    cohort. That design is not saturated in cohort x period, so under
    dynamic effects the already-treated cohorts enter the period fixed
    effects and contaminate every coefficient. Fixed in 1.27.0; the test
    is strict from here on.
    """
    e_meta = r_reference["etwfe"]["meta"]
    if not e_meta.get("available", False):
        pytest.skip(f"R etwfe unavailable: {e_meta.get('error', '?')}")
    res = sp.wooldridge_did(
        data=cs_data,
        y="y",
        group="id",
        time="year",
        first_treat="first_treat",
    )
    py_att = float(res.estimate)
    r_att = r_reference["etwfe"]["estimate"]
    rel = abs(py_att - r_att) / abs(r_att)
    # The default weights the cohort ATTs by cohort size, emfx by treated
    # observations: 1.1% apart here, and equal under cohort_weighting='treated'.
    assert 0.01 < rel < 0.0125
    treated = sp.wooldridge_did(
        data=cs_data,
        y="y",
        group="id",
        time="year",
        first_treat="first_treat",
        cohort_weighting="treated",
    )
    assert float(treated.estimate) == pytest.approx(r_att, rel=1e-9)
    pd.testing.assert_frame_equal(treated.detail, res.detail)
    # The fixture has no clustered SE for emfx. sp.etwfe's is pinned to Stata
    # jwdid under ssc='stata' (test_convention_switches_parity.py).
    jwdid = sp.etwfe(
        data=cs_data,
        y="y",
        group="id",
        time="year",
        first_treat="first_treat",
        cgroup="nevertreated",
        ssc="stata",
    )
    assert float(treated.se) == pytest.approx(float(jwdid.se), rel=1e-9)


def test_wooldridge_did_refuses_an_unknown_weighting(cs_data):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="cohort_weighting"):
        sp.wooldridge_did(
            data=cs_data,
            y="y",
            group="id",
            time="year",
            first_treat="first_treat",
            cohort_weighting="size",
        )
