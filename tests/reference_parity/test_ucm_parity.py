"""sp.ucm against Stata 18 ``ucm`` (exact diffuse ML, OIM standard errors).

Stata 18:
    import delimited ucm2.csv, clear asdouble; tsset t
    ucm y, model(strend) seasonal(4)
    ucm y2 x, model(llevel) seasonal(4)
    ucm y, model(rwdrift) seasonal(4)
Data rebuilt by tests/_book_dec05r2_ts_arima_data.ucm_frame.
"""

import pytest

import statspai as sp

from .._book_dec05r2_ts_arima_data import ucm_frame


@pytest.fixture(scope="module")
def d():
    return ucm_frame()


# Stata's ml stops at its default tolerance: variances agree to ~1e-5
# relative, the log-likelihood to 1e-10.
def test_smooth_trend_seasonal(d):
    res = sp.ucm(d["y"], model="strend", seasonal=4)
    assert res.log_likelihood == pytest.approx(-225.949945867035, rel=1e-10)
    ref = {
        "sigma2.slope": (0.00889439453404578, 0.00404321532367377),
        "sigma2.seasonal": (0.0325780017780548, 0.0118458667718288),
        "sigma2.irregular": (0.397857807115437, 0.0643933110705699),
    }
    for name, (b, se) in ref.items():
        assert res.params[name] == pytest.approx(b, rel=2e-5), name
        assert res.se[name] == pytest.approx(se, rel=5e-4), name


def test_local_level_with_regressor(d):
    res = sp.ucm("y2", model="llevel", seasonal=4, exog=["x"], data=d)
    assert res.log_likelihood == pytest.approx(-225.083539791342, rel=1e-10)
    assert res.params["x"] == pytest.approx(0.665034783612819, rel=2e-5)
    assert res.se["x"] == pytest.approx(0.0606688703992089, rel=5e-4)
    assert res.params["sigma2.level"] == pytest.approx(0.398982361330751, rel=2e-5)
    assert res.params["sigma2.irregular"] == pytest.approx(0.128593711410046, rel=5e-5)


def test_random_walk_with_drift(d):
    res = sp.ucm(d["y"], model="rwdrift", seasonal=4)
    assert res.log_likelihood == pytest.approx(-225.041560453746, rel=1e-10)
    assert res.params["sigma2.level"] == pytest.approx(0.407795210655254, rel=2e-5)
    assert res.params["sigma2.seasonal"] == pytest.approx(0.0830155764693879, rel=2e-5)
    assert res.se["sigma2.level"] == pytest.approx(0.0961137058238271, rel=5e-4)
