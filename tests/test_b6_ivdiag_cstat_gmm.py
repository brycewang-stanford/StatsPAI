"""sp.c_statistic / sp.iv_redundancy after two-step GMM (report
baum-modern-econometrics-stata 1.48.0, item C4), after the spec_tests.py
patch of batch 6 (ivdiag). Reference: Stata 18 MP, ivreg2 4.1.12, on the CSV
bytes of _synthetic() in test_b6_ivdiag_hac_residual_tests.py."""

import warnings

import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from tests.test_b6_ivdiag_hac_residual_tests import (  # noqa: F401
    F1,
    FL,
    _close,
    _synthetic,
    lut,
)

CSTAT_Z4 = 0.838203297087217
CSTAT_Z34 = 4.17188920827223
CSTAT_Z4_IID = 0.203666584479686
RED_Z4 = 4.60713204602529


def _q(*a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.iv(*a, **k)


@pytest.fixture(scope="module")
def syn():
    return _synthetic()


def test_c_statistic_after_gmm_matches_ivreg2_orthog(syn):
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), gmm2s robust orthog(z4) / orthog(z3 z4)
    gmm = _q(F1, data=syn, method="gmm", robust="hc1", small=False)
    _close(sp.c_statistic(gmm, "z4")["statistic"], CSTAT_Z4)
    _close(sp.c_statistic(gmm, ["z3", "z4"])["statistic"], CSTAT_Z34)
    # the default weight matrix (robust) gives the same statistic
    _close(sp.c_statistic(_q(F1, data=syn, method="gmm"), "z4")["statistic"], CSTAT_Z4)
    # ivreg2 ..., gmm2s orthog(z4): homoskedastic weight matrix -> Sargan C
    gu = _q(F1, data=syn, method="gmm", wmatrix="unadjusted", small=False)
    _close(sp.c_statistic(gu, "z4")["statistic"], CSTAT_Z4_IID)
    # ivreg2 ..., gmm2s robust redundant(z4)
    _close(sp.iv_redundancy(gmm, "z4")["statistic"], RED_Z4)


def test_c_statistic_refuses_hac_gmm(lut):  # noqa: F811
    gmm = _q(FL, data=lut, method="gmm", wmatrix="hac", hac_lags=2)
    with pytest.raises(MethodIncompatibility):
        sp.c_statistic(gmm, "L2_income")
