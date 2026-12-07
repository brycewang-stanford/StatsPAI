"""Reference parity of ``sp.panel_var`` against R ``panelvar`` 0.5.

Data: 80 units, 9 periods, a bivariate VAR(1) with unit effects (seed 42),
written to CSV with ``%.17g``. Every R call is

    pvargmm(dependent_vars = c("y1", "y2"), data = d,
            panel_identifier = c("id", "year"), system_instruments = FALSE,
            min_instr_dependent_vars = 2L, ...)

with the options named in each test; coefficients from ``first_step`` /
``second_step``, standard errors from ``standard_error_first_step`` /
``standard_error_second_step``, J from ``hansen_j_test``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    N, T = 80, 9
    A = np.array([[0.5, 0.2], [0.1, 0.4]])
    rows = []
    for i in range(N):
        mu = rng.normal(size=2)
        y = mu / (1 - 0.6) + rng.normal(size=2)
        for t in range(T + 5):
            y = mu + A @ y + rng.normal(size=2)
            if t >= 5:
                rows.append((i + 1, t - 4, y[0], y[1]))
    return pd.DataFrame(rows, columns=["id", "year", "y1", "y2"])


def test_panel_var_fod_onestep_matches_panelvar():
    # R: lags = 1, transformation = "fod", steps = "onestep",
    #    max_instr_dependent_vars = 99, collapse = FALSE
    #    first_step  y1: 0.282116797669910 0.216125551749343
    #                y2: 0.119721135717804 0.424069945142739
    #    se          y1: 0.0916522470252851 0.0698517622263595
    #                y2: 0.0988934085469409 0.0917479452832921
    #    nof_observations 560, 56 instruments
    f = sp.panel_var(_data(), ["y1", "y2"], "id", "year", steps="onestep")
    np.testing.assert_allclose(
        f.coefs.T.to_numpy(),
        [
            [0.282116797669910, 0.216125551749343],
            [0.119721135717804, 0.424069945142739],
        ],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        f.std_errors.T.to_numpy(),
        [
            [0.0916522470252851, 0.0698517622263595],
            [0.0988934085469409, 0.0917479452832921],
        ],
        rtol=1e-11,
    )
    assert (f.n_obs, f.n_groups, f.n_instruments) == (560, 80, 56)


def test_panel_var_fod_twostep_matches_panelvar():
    # R: steps = "twostep" -> second_step y1: 0.2476445599198520 0.168588738837974
    #    y2: 0.0919023398633295 0.352811129334439; Windmeijer se
    #    y1: 0.112953547573053 0.110263714382308, y2: 0.133196816599576
    #    0.129360456437411; Hansen J 76.808096456228014, df 108
    f = sp.panel_var(_data(), ["y1", "y2"], "id", "year")
    np.testing.assert_allclose(
        f.coefs.T.to_numpy(),
        [
            [0.2476445599198520, 0.168588738837974],
            [0.0919023398633295, 0.352811129334439],
        ],
        rtol=1e-11,
    )
    np.testing.assert_allclose(
        f.std_errors.T.to_numpy(),
        [
            [0.112953547573053, 0.110263714382308],
            [0.133196816599576, 0.129360456437411],
        ],
        rtol=1e-10,
    )
    assert f.hansen["statistic"] == pytest.approx(76.808096456228014, rel=1e-10)
    assert f.hansen["df"] == 108


def test_panel_var_fd_twostep_matches_panelvar():
    # R: transformation = "fd", steps = "twostep" -> y1: 0.2700474665231670
    #    0.169763295913366, y2: 0.0770989473341326 0.355147206886325;
    #    se y1: 0.110485456929716 0.109484320085339, y2: 0.136778201926094
    #    0.131333382804674; J 76.37433983708708
    f = sp.panel_var(_data(), ["y1", "y2"], "id", "year", transformation="fd")
    np.testing.assert_allclose(
        f.coefs.T.to_numpy(),
        [
            [0.2700474665231670, 0.169763295913366],
            [0.0770989473341326, 0.355147206886325],
        ],
        rtol=1e-11,
    )
    np.testing.assert_allclose(
        f.std_errors.T.to_numpy(),
        [
            [0.110485456929716, 0.109484320085339],
            [0.136778201926094, 0.131333382804674],
        ],
        rtol=1e-10,
    )
    assert f.hansen["statistic"] == pytest.approx(76.37433983708708, rel=1e-10)


def test_panel_var_lags2_limited_collapsed_instruments_match_panelvar():
    # R: lags = 2, steps = "twostep", max_instr_dependent_vars = 3,
    #    collapse = TRUE -> y1: 0.368606368633232 0.230362224988058
    #    -0.0237982635221397 -0.0342705234213830; se y2: 0.239007585441606
    #    0.187673097232965 0.105882688858152 0.0975839430467386; 480 obs
    f = sp.panel_var(
        _data(), ["y1", "y2"], "id", "year", lags=2, max_instr_lags=2, collapse=True
    )
    np.testing.assert_allclose(
        f.coefs["y1"].to_numpy(),
        [
            0.368606368633232,
            0.230362224988058,
            -0.0237982635221397,
            -0.0342705234213830,
        ],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        f.std_errors["y2"].to_numpy(),
        [0.239007585441606, 0.187673097232965, 0.105882688858152, 0.0975839430467386],
        rtol=1e-9,
    )
    assert f.n_obs == 480
    assert f.hansen is None  # exactly identified


def test_panel_var_onestep_fd_equals_fod():
    # with all instruments the one-step FD (H-weighted) and FOD estimators
    # coincide (panelvar prints identical numbers for both)
    d = _data()
    a = sp.panel_var(d, ["y1", "y2"], "id", "year", steps="onestep")
    b = sp.panel_var(
        d, ["y1", "y2"], "id", "year", steps="onestep", transformation="fd"
    )
    np.testing.assert_allclose(a.coefs.to_numpy(), b.coefs.to_numpy(), rtol=1e-10)
