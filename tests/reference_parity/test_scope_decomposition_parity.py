"""Option grid of ``sp.oaxaca`` and ``sp.rifreg`` against Stata and R.

One file (``scope_dec_data.csv``), every combination of ``reference``,
``means`` and ``vce`` that Stata's ``oaxaca`` can express, and every
``statistic`` of ``sp.rifreg`` that a reference computes.

References, all run as black boxes:

* Stata 18 MP, ``oaxaca`` 4.1.1 and ``rifhdreg`` 2.55
  (``_generate_scope_dec_Stata.do`` -> ``scope_dec_Stata.csv``);
* R 4.5.2, ``dineq`` 0.1.0, ``rifreg`` 1.1.0, ``oaxaca`` 0.1.5
  (``_generate_scope_dec_R.R`` -> ``scope_dec_R.json``).

Everything is closed form, so the tolerance is 1e-9 relative (observed
below 1e-11).

``quantile_convention='rifhdreg'`` is Stata's quantile rule, read off
``rifvar`` output on data that separate the candidates
(``_generate_rif_quantile_Stata.do``).
``quantile_convention='statspai'``, the default of ``sp.rifreg``, is not a
reference's rule: it interpolates the empirical distribution function and
uses the 1.06 sd n^(-1/5) bandwidth. Stata and the two R packages use their
own quantile and bandwidth. The last test records the distance and claims no
more than that.
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
# (rifhdreg: t(N - K), test_intervals_misc_parity.py)
_limits = every_fit(rifreg=lambda fit, formula, data, **k: len(data) - len(fit.params))

FIX = pathlib.Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "scope_dec_data.csv")
_S = pd.read_csv(FIX / "scope_dec_Stata.csv", skipinitialspace=True)
STATA = {k: v.set_index("name").drop(columns="case") for k, v in _S.groupby("case")}
R = json.loads((FIX / "scope_dec_R.json").read_text(encoding="utf-8"))
X = ["educ", "exper", "urban"]
REFS = {"ref0": 0, "ref1": 1, "reimers": "reimers", "cotton": "cotton"}
RTOL = 1e-9


def _oaxaca(reference, means, vce, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sp.oaxaca(
            DATA, y="y", group="g", x=X, reference=reference, means=means, vce=vce, **kw
        )


def close(ours, ref, rtol=RTOL):
    np.testing.assert_allclose(
        np.asarray(ours, dtype=float), np.asarray(ref, dtype=float), rtol=rtol
    )


@pytest.mark.parametrize("vce", ["robust", "analytic"])
@pytest.mark.parametrize("means", ["fixed", "stochastic"])
@pytest.mark.parametrize("tag", list(REFS))
def test_oaxaca_twofold(tag, means, vce):
    s = STATA[f"oaxaca.{tag}.{means}.{vce}"]
    m = _oaxaca(REFS[tag], means, vce)
    for part in ("explained", "unexplained"):
        close(m.overall[part], s.b[f"overall:{part}"])
        close(m.overall[f"{part}_se"], s.se[f"overall:{part}"])
    det = m.detailed.set_index("variable").loc[X]
    ref = s.loc[[f"explained:{v}" for v in X]]
    close(det["contribution"], ref.b)
    close(det["se"], ref.se)
    close(det["pvalue"], ref.p, rtol=1e-7)
    gm = m.group_means
    ref = s.loc[["overall:group_1", "overall:group_2", "overall:difference"]]
    close(gm["estimate"], ref.b)
    close(gm["se"], ref.se)
    close(gm["ci_lower"], ref.lo)
    close(gm["ci_upper"], ref.hi)
    close(gm["pvalue"].iloc[2], ref.p.iloc[2], rtol=1e-7)


@pytest.mark.parametrize("vce", ["robust", "analytic"])
@pytest.mark.parametrize("means", ["fixed", "stochastic"])
def test_oaxaca_threefold(means, vce):
    s = STATA[f"oaxaca.threefold.{means}.{vce}"]
    o = _oaxaca(0, means, vce).overall
    for part in ("endowments", "coefficients", "interaction"):
        close(o[part], s.b[f"overall:{part}"])
        close(o[f"{part}_se"], s.se[f"overall:{part}"])


def test_oaxaca_interval_level():
    s = STATA["oaxaca90.ref0.fixed.robust"]
    gm = _oaxaca(0, "fixed", "robust", alpha=0.10).group_means
    ref = s.loc[["overall:group_1", "overall:group_2", "overall:difference"]]
    close(gm["ci_lower"], ref.lo)
    close(gm["ci_upper"], ref.hi)


def test_oaxaca_pooled_point_estimates():
    """Stata ``omega`` and R's weight -1. Standard errors are not compared:
    Stata takes the three regressions through ``suest`` with one N/(N - 1),
    ours carry their own HC1 factors (docs/dev/modules/decomposition.md)."""
    o = _oaxaca("pooled", "fixed", "robust")
    s = STATA["oaxaca.pooled.fixed.robust"]
    j = R["oaxaca"]["weight"].index(-1)
    for part in ("explained", "unexplained"):
        close(o.overall[part], s.b[f"overall:{part}"])
        close(o.overall[part], R["oaxaca"][part][j])
    close(
        o.detailed.set_index("variable").loc[X, "contribution"],
        s.b[[f"explained:{v}" for v in X]],
    )


@pytest.mark.parametrize("reference, weight", [(0, 1), (1, 0), ("reimers", 0.5)])
def test_oaxaca_point_estimates_equal_r(reference, weight):
    o = _oaxaca(reference, "fixed", "robust").overall
    j = R["oaxaca"]["weight"].index(weight)
    close(o["explained"], R["oaxaca"]["explained"][j])
    close(o["unexplained"], R["oaxaca"]["unexplained"][j])


def _rif(y, statistic, **kw):
    return sp.rifreg(f"{y} ~ educ + exper + urban", DATA, statistic=statistic, **kw)


@pytest.mark.parametrize(
    "y, statistic",
    [
        ("y", "mean"),
        ("y", "variance"),
        ("y", "std"),
        ("wage", "log_var"),
        ("wage", "gini"),
        ("wage", "theil_t"),
        ("wage", "theil_l"),
        ("wage", "atkinson"),
    ],
)
def test_rifreg_statistics_equal_stata(y, statistic):
    s = STATA[f"rif.{statistic}"].loc[["_cons"] + X]
    m = _rif(y, statistic)
    close(m.params, s.b)
    close(m.std_errors, s.se)


@pytest.mark.parametrize("y, statistic", [("y", "variance"), ("wage", "gini")])
def test_rifreg_statistics_equal_dineq(y, statistic):
    m = _rif(y, statistic)
    close(m.params, R[f"dineq.{statistic}"]["b"])
    close(m.std_errors, R[f"dineq.{statistic}"]["se"])


@pytest.mark.parametrize("q", [10, 25, 50, 90])
@pytest.mark.parametrize("convention", ["dineq", "rifreg"])
def test_rifreg_quantiles_equal_r(convention, q):
    m = _rif("y", "quantile", tau=q / 100, quantile_convention=convention)
    close(m.params, R[f"{convention}.q{q}"]["b"])
    close(m.std_errors, R[f"{convention}.q{q}"]["se"])


def test_rifreg_interquartile_range_equals_dineq():
    m = _rif("y", "iqr", quantile_convention="dineq")
    close(m.params, R["dineq.iqr"]["b"])
    close(m.std_errors, R["dineq.iqr"]["se"])


@pytest.mark.parametrize("q", [10, 25, 50, 90])
def test_rifreg_default_quantile_rule_is_close_to_stata_not_equal(q):
    """Screen only (largest gap observed 0.089 SE): near ``rifhdreg`` and never
    within 1e-6, so the default must not be described as aligned."""
    s = STATA[f"rif.q{q}"].loc[["_cons"] + X]
    m = _rif("y", "quantile", tau=q / 100)
    gap = np.abs(m.params.to_numpy() - s.b.to_numpy()) / s.se.to_numpy()
    assert 1e-6 < gap.max() < 0.1
    close(m.std_errors, s.se, rtol=0.02)


# --------------------------------------------------------------------------
# quantile_convention="rifhdreg": Stata's quantile RIF
# --------------------------------------------------------------------------
_RQ = pd.read_csv(FIX / "rif_quantile_Stata.csv")


@pytest.mark.parametrize("q", [10, 25, 50, 90])
def test_rifreg_quantiles_equal_stata(q):
    s = STATA[f"rif.q{q}"].loc[["_cons"] + X]
    m = _rif("y", "quantile", tau=q / 100, quantile_convention="rifhdreg")
    close(m.params, s.b)
    close(m.std_errors, s.se)


def test_rifreg_interquartile_range_equals_stata():
    s = STATA["rif.iqr"].loc[["_cons"] + X]
    m = _rif("y", "iqr", quantile_convention="rifhdreg")
    close(m.params, s.b)
    close(m.std_errors, s.se)


@pytest.mark.parametrize("weight", [None, "w", "fw"])
@pytest.mark.parametrize("q", [10, 50, 85])
@pytest.mark.parametrize("v", ["a", "b", "c"])
def test_rifhdreg_values_equal_rifvar(v, q, weight):
    """Row by row against ``rifvar``: sd below IQR/1.349 (a), ties (b), sd
    above IQR/1.349 (c), without weights, with sampling and frequency weights."""
    from statspai.decomposition._common import influence_function

    prefix = {None: "u", "w": "w", "fw": "f"}[weight]
    ours = influence_function(
        _RQ[v].to_numpy(),
        "quantile",
        tau=q / 100,
        w=None if weight is None else _RQ[weight].to_numpy(float),
        quantile_convention="rifhdreg",
    )
    np.testing.assert_allclose(ours, _RQ[f"{prefix}_{v}_{q}"], rtol=1e-11, atol=1e-12)


def test_rifhdreg_iqr_values_equal_rifvar():
    from statspai.decomposition._common import influence_function

    for v in "abc":
        ours = influence_function(
            _RQ[v].to_numpy(), "iqr", quantile_convention="rifhdreg"
        )
        np.testing.assert_allclose(ours, _RQ[f"u_{v}_iqr"], rtol=1e-11, atol=1e-11)


def test_rifhdreg_refuses_weights_that_sum_to_one():
    from statspai.decomposition._common import influence_function
    from statspai.exceptions import MethodIncompatibility

    y = _RQ["a"].to_numpy()
    with pytest.raises(MethodIncompatibility, match="sum to more than 1"):
        influence_function(
            y,
            "quantile",
            w=np.full(len(y), 1.0 / len(y)),
            quantile_convention="rifhdreg",
        )
