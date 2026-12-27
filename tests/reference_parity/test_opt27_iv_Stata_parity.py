"""Weak-instrument tests and sets against Stata ``weakiv`` (SSC).

Generator: ``_fixtures/_generate_opt27_iv.do``. No R package has the
cluster-robust CLR and K sets, or the minimum-distance AR and K statistics
for i.i.d. errors.
"""

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FX / "opt27_iv_Stata.csv", index_col="key", skipinitialspace=True)[
    "value"
]


@pytest.fixture(scope="module")
def full():
    return pd.read_csv(FX / "opt27_iv_data.csv").dropna()


@pytest.mark.parametrize("key, absorb", [("raw", None), ("fe", "firm")])
def test_iv_diag_clustered_clr_and_k_sets(full, key, absorb):
    """Stata's ends come from 42 bisections of the p-value ``weakiv`` reports
    (width 4e-13); the tail of that p-value limits both sides to about 1e-9.

    Through 1.66.0 these two sets ignored ``cluster=`` while the
    Anderson-Rubin set next to them used it."""
    out = sp.iv.iv_diag(
        full,
        "y",
        "d",
        ["z1", "z2"],
        ["x1", "x2"],
        cluster="firm",
        absorb=absorb,
        n_boot=0,
        include_clr_ci=True,
        include_k_ci=True,
    )
    assert out.clr_ci == pytest.approx(
        (S[f"{key}.clr.lo"], S[f"{key}.clr.hi"]), rel=1e-8
    )
    # the K set has a second piece far from the estimate, where the
    # score of the AR statistic has its other zero
    first = out.k_set[0]
    assert first == pytest.approx((S[f"{key}.k.lo"], S[f"{key}.k.hi"]), rel=1e-8)


@pytest.mark.parametrize("null", [0.4, 1.3])
@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("estimator", ["2sls", "md2s"])
def test_twostep_weakiv_iid_statistics(full, null, small, estimator):
    """``weakiv, md`` without ``robust``. With i.i.d. errors the 2SLS weight
    is the efficient one, so both estimators have the same K statistic.

    1e-8: ``weakiv`` is 3e-9 away from the value computed from the same file
    in exact rational arithmetic, which is ours to 1e-15."""
    out = sp.twostep_weakiv(
        full,
        "y",
        "d",
        ["z1", "z2", "z3"],
        ["x1", "x2"],
        vce="iid",
        h0=null,
        small=small,
        estimator=estimator,
    )
    key = f"md{'small' if small else ''}.{null}"
    assert out.joint["ar"] == pytest.approx(S[f"{key}.ar"], rel=1e-8)
    assert out.joint["k"] == pytest.approx(S[f"{key}.k"], rel=1e-8)


@pytest.mark.parametrize(
    "vce, stub", [("iid", "iid"), ("robust", "rob"), ("cluster", "cl")]
)
@pytest.mark.parametrize("fitted", [{}, {"robust": "hc1"}, {"cluster": "g"}])
def test_iv_redundancy_vce_overrides_the_fit(vce, stub, fitted):
    """``ivreg2, redundant()`` without, with ``robust`` and with ``cluster()``
    (fixture of ``test_ivdiag_stata_parity.py``, where the variance comes from
    the fit). Here ``vce=`` asks for it, whatever the fit used."""
    d = pd.read_csv(FX / "ivdiag_syn.csv")
    ref = pd.read_csv(FX / "ivdiag_Stata.csv", index_col="key")["value"]
    fit = sp.iv("y ~ x1 + x2 + (d1 ~ z1 + z2 + z3 + z4)", data=d, **fitted)
    kw = {"cluster": "g", "data": d} if vce == "cluster" else {}
    out = sp.iv_redundancy(fit, "z3", vce=vce, **kw)
    assert out["statistic"] == pytest.approx(
        float(ref[f"red_f1_{stub}_z3_stat"]), rel=1e-9
    )
    assert out["pvalue"] == pytest.approx(float(ref[f"red_f1_{stub}_z3_p"]), rel=1e-9)
