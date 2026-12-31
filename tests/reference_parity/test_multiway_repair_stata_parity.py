"""Multiway cluster variances with a negative eigenvalue vs Stata 18.

``V_a + V_b - V_ab`` need not be positive semi-definite, and with few clusters
in one dimension (six years, say) it often is not. All programs then set the
negative eigenvalues to zero, but the result depends on the units of the
regressors and on whether ``_cons`` is in the matrix:

* ``reghdfe``: regressors divided by their standard deviation, slopes only;
* ``areg`` and ``xtreg, fe``: original units, ``_cons`` in the matrix;
* ``ppmlhdfe``: standard-deviation units, ``_cons`` in the matrix.

Through 1.69.0 ``sp.hdfe_ols`` used original units without ``_cons`` for all,
and ``sp.ppmlhdfe`` did no repair (NaN when a variance itself was negative).

Reference numbers: ``_fixtures/_generate_multiway_repair.do``.
"""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(_FIX / "multiway_translation_data.csv").assign(
    big=lambda d: 1000 * d.x + 5
)
REF = pd.read_csv(_FIX / "multiway_repair_Stata.csv", na_values=["."])
#: After its repair reghdfe posts these two with missing standard errors,
#: because the block of the slopes and the row of _cons no longer fit
#: together. The slopes alone have a valid variance, reported here.
STATA_MISSING = {"id_t", "region_t"}


def _fit(case: str) -> Any:
    command, names = case.split(":")
    base, _, option = command.partition("_")
    cluster = names.split("_")
    rhs = "big + z" if option == "big" else "x + z"
    kw: dict = {"cluster": cluster, "drop_singletons": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if base == "ppmlhdfe":
            return sp.ppmlhdfe("n ~ x + z", DATA, absorb="region", **kw)
        if base == "xtreg":
            weights = "wid" if option else None
            return sp.hdfe_ols(
                "y ~ x + z | id", DATA, weights=weights, cluster_df="per_term", **kw
            )
        kw["weights"] = "w" if option == "aw" else None
        if base == "areg":
            kw.update(absorb_dof="areg", cluster_df="per_term")
        fe = "region + id" if (base, option) == ("reghdfe", "big") else "region"
        return sp.hdfe_ols(f"y ~ {rhs} | {fe}", DATA, **kw)


CASES = [
    case
    for case in REF["case"].unique()
    # three clusters in ppmlhdfe are refused; the pweight count of xtreg is
    # in test_stata_multiway_cluster_parity.py
    if case not in ("ppmlhdfe:id_mover_t", "xtreg_pw:firm_wid", "ppmlhdfe_ldv:h_week")
    and not (case.startswith("reghdfe") and case.split(":")[1] in STATA_MISSING)
]


@pytest.mark.parametrize("case", CASES)
def test_the_repair_is_that_of_the_stata_command(case: str) -> None:
    ref = REF[REF["case"] == case].set_index("term")
    fit = _fit(case)
    # 1000 * x + 5 next to z: Stata itself keeps about 9 digits there
    rtol = 1e-7 if "_big" in case else 1e-9
    got = fit.std_errors[ref.index]
    np.testing.assert_allclose(got, ref["se"].astype(float), rtol=rtol)


def test_the_constant_can_make_the_matrix_indefinite() -> None:
    """The slopes alone have a positive definite variance here, so R fixest
    repairs nothing (``sp.fepois``); ppmlhdfe does, because of ``_cons``."""
    d = pd.read_csv(_FIX / "option_gaps_ldv.csv")
    d = d.assign(h=d["g"] // 4, week=(d.groupby("g").cumcount() + 1) % 7)
    ref = REF[REF["case"] == "ppmlhdfe_ldv:h_week"].set_index("term")
    fit = sp.ppmlhdfe("cnt ~ x1 + x2 | g", d, cluster=["h", "week"], tol=1e-12)
    se = ref["se"].astype(float)
    # ppmlhdfe stops its own iterations at a gap of 5e-9 here
    np.testing.assert_allclose(fit.std_errors[ref.index], se, rtol=2e-8)
    fixest = sp.fepois("cnt ~ x1 + x2 | g", d, vcov={"CRV1": "h+week"})
    assert abs(float(fixest.std_errors["x2"]) / se["x2"] - 1) > 0.01


def test_the_cases_are_indefinite_somewhere_else_than_rounding() -> None:
    """Without the repair the numbers above would differ."""
    changed = 0
    for names in ("id_t", "region_t", "mover_t", "region_mover"):
        a, b = names.split("_")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits = [
                sp.hdfe_ols(
                    "y ~ x + z | region",
                    DATA,
                    cluster=c,
                    drop_singletons=False,
                )
                for c in ([a, b], a, b)
            ]
            both = DATA.assign(ab=DATA[a].astype(str) + "-" + DATA[b].astype(str))
            inter = sp.hdfe_ols(
                "y ~ x + z | region", both, cluster="ab", drop_singletons=False
            )
        g = [DATA[a].nunique(), DATA[b].nunique(), both["ab"].nunique()]
        factor = min(g[:2]) / (min(g[:2]) - 1)
        raw = sum(
            s * np.asarray(f.vcov) * (n - 1) / n
            for s, f, n in zip((1, 1, -1), (fits[1], fits[2], inter), g)
        )
        changed += bool(np.linalg.eigvalsh(np.asarray(raw) * factor)[0] < 0)
    assert changed >= 3


@pytest.mark.parametrize("names", [["mover", "t"], ["region", "mover"]])
def test_reghdfe_and_ppmlhdfe_do_not_depend_on_the_units(names: list) -> None:
    scaled = DATA.assign(x=DATA.x * 1e4)
    for fit in (
        lambda d: sp.hdfe_ols("y ~ x + z | region", d, cluster=names),
        lambda d: sp.ppmlhdfe("n ~ x + z", d, absorb="region", cluster=names),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b = fit(DATA), fit(scaled)
        np.testing.assert_allclose(b.std_errors["x"] * 1e4, a.std_errors["x"], 1e-7)
        np.testing.assert_allclose(b.std_errors["z"], a.std_errors["z"], 1e-7)
