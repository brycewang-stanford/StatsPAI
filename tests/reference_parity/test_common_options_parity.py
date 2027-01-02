"""Options of common estimators that no comparison had used.

* ``sp.xtevent(absorb=)`` against Stata ``xtevent, reghdfe addabsorb()``
  3.1.0 (``_fixtures/_generate_common_options_Stata.do``). Every call with
  the option failed with a ``KeyError`` before this test was written.
* ``collin_tol=`` of ``sp.feols`` and ``sp.fepois`` against R ``fixest``
  0.14.0. The native engine took the argument and did not use it.
* ``sp.gsynth(min_T0=)`` against R ``gsynth(min.T0 = )`` 1.4.0
  (``_fixtures/_generate_common_options_R.R``).
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FX / "common_options_Stata.csv", skipinitialspace=True)
R = json.loads((FX / "common_options_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def policy():
    d = pd.read_csv(FX / "xtevent_continuous.csv")
    d["g4"] = d.id % 4
    d["gt"] = 100 * d.g4 + d.t
    return d


XTEVENT = dict(
    y="y", policy="z", panel="id", time="t", covariates=["x"], engine="reghdfe"
)


@pytest.mark.parametrize("absorb", ["gt", "g4^t", "gt + g4"])
@pytest.mark.parametrize(
    "key,options",
    [
        ("absorb_cluster", dict(window=2, cluster="cl")),
        ("absorb_robust", dict(window=(-1, 3), vce="robust")),
    ],
)
def test_xtevent_extra_effects(policy, key, options, absorb):
    fit = sp.xtevent(policy, absorb=absorb, **XTEVENT, **options)
    ours = fit.model_info["event_study"].set_index("relative_time")
    ref = STATA[(STATA.key == key) & STATA.name.str.startswith("_k_eq_")]
    k = ref.name.str[6:].str.replace("m", "-").str.replace("p", "").astype(int)
    assert fit.model_info["n_obs"] == ref.N.iloc[0]
    assert len(ref) == len(ours) - 1  # the normalised lead
    np.testing.assert_allclose(ours.loc[k, "estimate"], ref.b, rtol=1e-9)
    if absorb != "gt + g4":  # reghdfe's degrees of freedom count g4 again
        np.testing.assert_allclose(ours.loc[k, "se"], ref.se, rtol=1e-9)


def test_xtevent_extra_effect_with_missing_values(policy):
    """A row without its effect leaves the regression, not the lags."""
    gone = policy.assign(gt=policy["gt"].where(policy.index % 97 != 0))
    where = dict(window=2, cluster="cl", **XTEVENT)
    n = sp.xtevent(policy, absorb="gt", **where).model_info["n_obs"]
    fit = sp.xtevent(gone, absorb="gt", **where)
    assert n - gone["gt"].isna().sum() <= fit.model_info["n_obs"] < n
    with pytest.raises(Exception, match="nowhere"):
        sp.xtevent(policy, absorb="nowhere", **where)


@pytest.fixture(scope="module")
def late():
    return pd.read_csv(FX / "common_options_gsynth.csv")


GSYNTH = dict(outcome="y", unit="unit", time="time", treat="d", placebo=False)


@pytest.mark.parametrize("key", [k for k in R if k[0] == "T" and k != "T2_r2"])
def test_gsynth_min_T0(late, key):
    shortest, factors = map(int, key[1:].split("_r"))
    fit = sp.gsynth(
        late,
        min_T0=shortest,
        n_factors=factors,
        inference="parametric",
        n_boot=2,
        seed=0,
        **GSYNTH,
    )
    assert fit.estimate == pytest.approx(R[key]["att"], rel=1e-6)


def test_gsynth_refuses_more_factors_than_the_periods_carry(late):
    """R fits two factors and an intercept to three periods; we do not."""
    with pytest.raises(MethodIncompatibility, match="pre-treatment periods"):
        sp.gsynth(late, min_T0=2, n_factors=2, **GSYNTH)


@pytest.fixture(scope="module")
def near():
    return pd.read_csv(FX / "common_options_collinear.csv")


@pytest.mark.parametrize("name,outcome", [("feols", "y"), ("fepois", "c")])
@pytest.mark.parametrize("row", R["collin"], ids=lambda r: f"{r['tol']:g}-{r['k']}")
def test_collin_tol(near, row, name, outcome):
    k, ref = row["k"], row[name]
    fit = getattr(sp, name)(
        f"{outcome} ~ x + x{k} | h", near, collin_tol=row["tol"], vcov="iid"
    )
    kept = fit.params.dropna()
    assert list(kept.index) == list(ref["b"])
    b, se, rtol = list(ref["b"].values()), list(ref["se"].values()), 1e-6
    if len(kept) == 2 and k >= 5:
        # The normal equations lose 2k digits. Here R is the less exact side:
        # 1.8e-5 (k = 5) and 8e-4 to 2e-3 (k = 6) from the solution below.
        # In the doubles of the file x_k = x + 10^-k z, so the coefficient of
        # x_k is 10^k times that of z, a well conditioned regression.
        z = [
            float((Fraction(a) - Fraction(c)) * 10**k)
            for a, c in zip(near[f"x{k}"], near.x)
        ]
        exact = getattr(sp, name)(
            f"{outcome} ~ x + z | h", near.assign(z=z), vcov="iid"
        )
        truth = exact.params["z"] * 10**k, exact.std_errors["z"] * 10**k
        assert abs(b[1] / truth[0] - 1) > 1e-6
        kept, b, se = kept.iloc[1:], [truth[0]], [truth[1]]
        # the default is fitted here, a chosen tolerance by pyfixest
        rtol = 1e-6 if row["tol"] == 1e-10 else {5: 1e-4, 6: 2e-2}[k]
    np.testing.assert_allclose(kept, b, rtol=rtol)
    np.testing.assert_allclose(fit.std_errors[kept.index], se, rtol=rtol)


def test_collin_tol_is_refused_where_it_is_not_used(near):
    for name, y in (("feols", "y"), ("fepois", "c")):
        with pytest.raises(MethodIncompatibility, match="collin_tol"):
            getattr(sp, name)(
                f"{y} ~ x + v | h", near, collin_tol=1e-9, backend="native"
            )
