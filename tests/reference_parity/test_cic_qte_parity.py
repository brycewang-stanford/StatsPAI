"""Reference parity: ``sp.cic`` vs R ``qte::CiC``.

Changes-in-Changes (Athey & Imbens 2006) had no cross-language reference in
the parity index -- ``sp.cic`` was carried as analytical-only. R's ``qte``
package ships ``CiC``, which is a direct implementation of the same estimator,
so it can serve as the reference for both the ATT and the quantile treatment
effects.

Reference generation (R 4.5.2, qte 2.0.0)::

    r <- CiC(y ~ treat, t = 2, tmin1 = 1, tname = "t", data = d,
             panel = TRUE, idname = "id", se = FALSE,
             probs = seq(0.1, 0.9, 0.1))
    r$ate ; r$qte

Fixture: ``_fixtures/cic_qte_panel.csv`` -- 600 units x 2 periods, half
treated, additive effect 2.0 on the treated-post cell.

Stata ``cic`` (Kranker's port of the Athey-Imbens Matlab, run as a black
box: ``_fixtures/_generate_cic_qte_panel_Stata.do`` ->
``cic_qte_panel_Stata.csv``) is the second reference. StatsPAI equals it
on every row. ``qte::CiC`` differs on two: the ATT (its counterfactual
ranks go through the float ``k / 284 * 284``, which rounds up for some
units) and tau = 0.4 (``0.4 * 300 = 120.00000000000001``, so it takes the
121st order statistic; the generalised inverse is the 120th). Both are
float rounding; see ``test_cic_exact_rank_parity.py``.

.. note::
   ``sp.cic`` requires the period column coded 0/1 (it splits the four cells
   on ``t == 0`` / ``t == 1``), while ``qte::CiC`` takes explicit ``t`` and
   ``tmin1`` values. The fixture carries the raw 1/2 coding and the test
   derives ``post``, so the two sides see the same cells.

References
----------
Athey, S. and Imbens, G. W. (2006). "Identification and Inference in
Nonlinear Difference-in-Differences Models." *Econometrica*, 74(2), 431-497.
[@athey2006identification]
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIXTURE = pathlib.Path(__file__).parent / "_fixtures" / "cic_qte_panel.csv"

R_ATT = 1.9075672552  # rounded ranks; Stata and StatsPAI: 1.90888938...
R_QTE = {
    0.1: 1.64523063,
    0.2: 1.99402020,
    0.3: 2.07802174,
    0.4: 1.98327028,  # 121st order statistic; exact: the 120th
    0.5: 2.00294580,
    0.6: 2.04605636,
    0.7: 2.03245592,
    0.8: 1.97001610,
    0.9: 1.61056928,
}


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
ROUNDED_IN_R = {0.4}


def test_cic_matches_stata_on_every_row(fit):
    """ATT and all nine QTEs, Stata ``cic`` ``discrete_ci``: 1e-12."""
    assert fit.estimate == pytest.approx(STATA["discrete_ci:mean"], rel=1e-12)
    detail = fit.detail.set_index("quantile")
    for tau in sorted(R_QTE):
        key = f"discrete_ci:q{int(round(tau * 100))}"
        assert float(detail.loc[tau, "qte"]) == pytest.approx(STATA[key], rel=1e-12)


def test_qte_package_att_is_the_rounded_rank_version(panel):
    """qte::CiC's ATT is what the float rank ``ceil(k / n00 * n01)`` gives."""
    cell = lambda g, t: panel.loc[  # noqa: E731
        (panel.treat == g) & (panel.post == t), "y"
    ].to_numpy()
    s00, s01 = np.sort(cell(0, 0)), np.sort(cell(0, 1))
    k = np.searchsorted(s00, cell(1, 0), side="right")
    j = np.clip(np.ceil(k / len(s00) * len(s01)).astype(int), 1, len(s01))
    rounded = float(cell(1, 1).mean() - s01[j - 1].mean())
    assert rounded == pytest.approx(R_ATT, abs=1e-9)


@pytest.mark.parametrize("tau", sorted(set(R_QTE) - ROUNDED_IN_R))
def test_cic_qte_matches_qte_package(fit, tau):
    detail = fit.detail.set_index("quantile")
    got = float(detail.loc[tau, "qte"])
    assert got == pytest.approx(
        R_QTE[tau], abs=1e-7
    ), f"tau={tau}: StatsPAI {got:.8f} vs qte::CiC {R_QTE[tau]:.8f}"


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
