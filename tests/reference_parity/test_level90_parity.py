"""90% and 99% intervals of ``sp.panel``, ``sp.iv`` and ``sp.ivreg``.

``alpha=`` sets the level. The references are ``confint(level=)`` of R's
fixest, plm, ivreg and ``lm`` and ``r(table)`` of Stata 18 with ``level()``,
on ``_fixtures/level90_panel.csv``. Generators: ``_generate_level90_R.R`` and
``_generate_level90_Stata.do``. Everything is deterministic, so the gate is
1e-9 relative.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
REL = 1e-9
IV = "y ~ (x ~ z1 + z2) + w"

PANEL = {
    "panel_fe": {"method": "fe"},
    "panel_twoway": {"method": "twoway"},
    "panel_re": {"method": "re"},
    "panel_be": {"method": "be"},
    "panel_fe_cluster": {"method": "fe", "cluster": "i"},
    "panel_pooled": {"method": "pooled"},
    "panel_fd": {"method": "fd"},
}
IVS = {
    "iv_2sls": {"method": "2sls"},
    "iv_2sls_fixest": {"method": "2sls"},
    "iv_2sls_normal": {"method": "2sls", "small": False, "crit_dist": "normal"},
    "iv_2sls_hc1": {"method": "2sls", "robust": "hc1"},
    "iv_liml": {"method": "liml"},
    "iv_gmm": {"method": "gmm", "small": False, "crit_dist": "normal"},
}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "level90_panel.csv")


def _reference(program: str) -> pd.DataFrame:
    return pd.read_csv(FIX / f"level90_{program}.csv", index_col="case")


def _limits(fit) -> np.ndarray:
    table = fit.conf_int()
    return np.asarray(table.loc["x"], dtype=float)


def _check(fit_at, reference: pd.Series) -> None:
    ours = np.concatenate([_limits(fit_at(0.1)), _limits(fit_at(0.01))])
    np.testing.assert_allclose(ours, reference.to_numpy(dtype=float), rtol=REL)


def _cases(program: str, options: dict) -> list:
    return [c for c in _reference(program).index if c in options]


@pytest.mark.parametrize("case", _cases("R", PANEL))
def test_panel_levels_match_R(data, case):
    _check(
        lambda a: sp.panel(data, "y ~ x", entity="i", time="t", alpha=a, **PANEL[case]),
        _reference("R").loc[case],
    )


@pytest.mark.parametrize("case", _cases("Stata", PANEL))
def test_panel_levels_match_Stata(data, case):
    _check(
        lambda a: sp.panel(data, "y ~ x", entity="i", time="t", alpha=a, **PANEL[case]),
        _reference("Stata").loc[case],
    )


@pytest.mark.parametrize("case", _cases("R", IVS))
def test_iv_levels_match_R(data, case):
    _check(lambda a: sp.iv(IV, data, alpha=a, **IVS[case]), _reference("R").loc[case])


@pytest.mark.parametrize("case", _cases("Stata", IVS))
def test_iv_levels_match_Stata(data, case):
    _check(
        lambda a: sp.iv(IV, data, alpha=a, **IVS[case]), _reference("Stata").loc[case]
    )


def test_ivreg_levels_match_R(data):
    _check(lambda a: sp.ivreg(IV, data, alpha=a), _reference("R").loc["iv_2sls"])


def test_ivreg_levels_match_Stata(data):
    _check(lambda a: sp.ivreg(IV, data, alpha=a), _reference("Stata").loc["iv_2sls"])
