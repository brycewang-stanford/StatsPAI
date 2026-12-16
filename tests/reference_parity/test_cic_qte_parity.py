"""Reference parity: ``sp.cic`` vs R ``qte::cic`` and Stata ``cic``.

Changes-in-Changes (Athey & Imbens 2006) had no cross-language reference in
the parity index -- ``sp.cic`` was carried as analytical-only. R's ``qte``
package ships ``cic`` (``CiC`` before 2.1.0), a direct implementation of
the same estimator, so it can serve as the reference for both the ATT and
the quantile treatment effects.

Reference generation (R 4.5.2, qte 2.1.0):
``_fixtures/_generate_cic_qte_panel_R.R`` -> ``cic_qte_panel_R.json``.

Fixture: ``_fixtures/cic_qte_panel.csv`` -- 600 units x 2 periods, half
treated, additive effect 2.0 on the treated-post cell.

Stata ``cic`` (Kranker's port of the Athey-Imbens Matlab, run as a black
box: ``_fixtures/_generate_cic_qte_panel_Stata.do`` ->
``cic_qte_panel_Stata.csv``) is the second reference. StatsPAI equals both
on every row. qte 2.0.0's ``CiC`` differed on two (ATT 1.9075673 and
tau = 0.4 at 1.9832703): its counterfactual ranks went through the float
``k / 284 * 284`` and ``0.4 * 300 = 120.00000000000001``, which round up
to the next order statistic. qte 2.1.0 fixed both; see
``test_cic_exact_rank_parity.py``.

.. note::
   ``sp.cic`` requires the period column coded 0/1 (it splits the four cells
   on ``t == 0`` / ``t == 1``), while ``qte::cic`` takes the period column
   and a first-treated-period group. The fixture carries the raw 1/2
   coding and the test derives ``post``, so the sides see the same cells.

References
----------
Athey, S. and Imbens, G. W. (2006). "Identification and Inference in
Nonlinear Difference-in-Differences Models." *Econometrica*, 74(2), 431-497.
[@athey2006identification]
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIXTURE = pathlib.Path(__file__).parent / "_fixtures" / "cic_qte_panel.csv"

_R = json.loads(
    (pathlib.Path(__file__).parent / "_fixtures" / "cic_qte_panel_R.json").read_text(
        encoding="utf-8"
    )
)
R_ATT = _R["att"]
R_QTE = dict(zip(_R["probs"], _R["qtt"]))


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    if not _FIXTURE.exists():  # pragma: no cover - fixture ships with the repo
        pytest.skip(f"missing fixture: {_FIXTURE}")
    df = pd.read_csv(_FIXTURE)
    df["post"] = (df["t"] == 2).astype(int)
    return df


@pytest.fixture(scope="module")
def fit(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.cic(
            panel,
            y="y",
            group="treat",
            time="post",
            quantiles=sorted(R_QTE),
            n_boot=1,
            seed=0,
        )


_STATA = pathlib.Path(__file__).parent / "_fixtures" / "cic_qte_panel_Stata.csv"
STATA = dict(pd.read_csv(_STATA).itertuples(index=False, name=None))


def test_cic_matches_stata_on_every_row(fit):
    """ATT and all nine QTEs, Stata ``cic`` ``discrete_ci``: 1e-12."""
    assert fit.estimate == pytest.approx(STATA["discrete_ci:mean"], rel=1e-12)
    detail = fit.detail.set_index("quantile")
    for tau in sorted(R_QTE):
        key = f"discrete_ci:q{int(round(tau * 100))}"
        assert float(detail.loc[tau, "qte"]) == pytest.approx(STATA[key], rel=1e-12)


def test_cic_matches_qte_package_on_every_row(fit):
    """ATT and all nine QTEs, qte 2.1.0 (JSON keeps 15 digits): 1e-13."""
    assert _R["qte_version"] == "2.1.0"
    assert fit.estimate == pytest.approx(R_ATT, rel=1e-13)
    detail = fit.detail.set_index("quantile")
    for tau, want in R_QTE.items():
        assert float(detail.loc[tau, "qte"]) == pytest.approx(want, rel=1e-13)


def test_cic_recovers_the_design_effect(fit):
    """The DGP is additive with effect 2.0, so CIC should land near it."""
    assert abs(fit.estimate - 2.0) < 0.15


def test_zero_bootstrap_fails_loudly(panel):
    """CIC has no analytic variance; n_boot=0 used to raise a raw IndexError
    from numpy taking a quantile of an empty array."""
    from statspai.exceptions import MethodIncompatibility

    with pytest.raises(MethodIncompatibility, match="bootstrap"):
        sp.cic(panel, y="y", group="treat", time="post", n_boot=0)


def test_bootstrap_still_produces_standard_errors(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.cic(panel, y="y", group="treat", time="post", n_boot=50, seed=0)
    assert np.isfinite(res.se) and res.se > 0
    assert res.estimate == pytest.approx(STATA["discrete_ci:mean"], rel=1e-12)
