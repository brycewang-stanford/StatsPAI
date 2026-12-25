"""CR2 / CR3 with absorbed fixed effects that are not nested in the clusters.

``I - H_gg`` is that of the whole regression. ``sp.hdfe_ols``, ``sp.feols``,
``sp.panel(method='fe')`` and ``sp.ivreg(absorb=)`` used the hat matrix of the
within-transformed regressors, which is the same thing only when every fixed
effect lies inside one cluster. A year effect with clusters of firms made the
CR2 standard error up to 13% too small on these data.

References. CR2: Stata 18 ``regress y x i.fe, vce(hc2 clustvar)`` and R
clubSandwich, which gives the same number for ``plm(model = "within")`` and for
``lm`` on the dummies (``_generate_option_values_cr2_fe_{R.R,Stata.do}``).
CR3: the delete-one-cluster refits it is defined by, and clubSandwich on
``lm`` and ``ivreg`` where the dummies survive the deletion.
``vcovCR(plm, type = "CR3")`` is not a reference here: it leaves out the
effects that are not nested, and so differs from ``vcovCR(lm)`` on the same
regression.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.inference._absorbed_hat import AbsorbedHat, terms_of_formula

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_cr2_fe_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FX / "option_values_cr2_fe_Stata.csv", skipinitialspace=True)
STATA = STATA.set_index(["fe", "cluster", "weights"])[["x", "z"]]
CELLS = [(fe, g) for fe in ("i", "i + t") for g in ("i", "s", "t")]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_cr2_fe.csv")


def close(fit, want, tol=1e-9):
    np.testing.assert_allclose(fit.std_errors[["x", "z"]], want, rtol=tol)


@pytest.mark.parametrize("fe,g", CELLS)
def test_cr2(d, fe, g):
    ref = STATA.loc[(fe, g, "none")].to_numpy()
    np.testing.assert_allclose(R["plm_CR2"][fe][g], ref, rtol=1e-9)
    np.testing.assert_allclose(R["lm_CR2"][fe][g], ref, rtol=1e-9)
    close(sp.hdfe_ols(f"y ~ x + z | {fe}", d, vce="CR2", cluster=g), ref)
    close(sp.feols(f"y ~ x + z | {fe}", d, vce="CR2", cluster=g), ref)
    weighted = STATA.loc[(fe, g, "w")].to_numpy()
    fit = sp.feols(f"y ~ x + z | {fe}", d, vce="CR2", cluster=g, weights="w")
    close(fit, weighted)
    if fe == "i":
        one = dict(entity="i", time="t", method="fe", vce="CR2")
        close(sp.panel(d, "y ~ x + z", cluster=g, **one), ref)


@pytest.mark.parametrize("g", ["i", "s", "t"])
def test_cr2_with_varying_slopes(d, g):
    ref = STATA.loc[("i + i#c.w + t", g, "none")]
    close(sp.hdfe_ols("y ~ x + z | i.i##c.w + t", d, vce="CR2", cluster=g), ref)


@pytest.mark.parametrize("fe,g", CELLS)
@pytest.mark.parametrize("spelling", ["CR3", "jackknife"])
def test_cr3_is_the_delete_one_cluster_jackknife(d, fe, g, spelling):
    f = f"y ~ x + z | {fe}"
    full = sp.hdfe_ols(f, d, cluster=g).params[["x", "z"]].to_numpy()
    dev = np.array(
        [
            sp.hdfe_ols(f, d[d[g] != k], cluster=g, drop_singletons=False)
            .params[["x", "z"]]
            .to_numpy()
            - full
            for k in d[g].unique()
        ]
    )
    want = np.sqrt((dev**2).sum(axis=0))
    close(sp.hdfe_ols(f, d, vce=spelling, cluster=g), want, 1e-7)
    close(sp.feols(f, d, vce=spelling, cluster=g), want, 1e-7)
    if fe == "i":
        one = dict(entity="i", time="t", method="fe", vce=spelling)
        close(sp.panel(d, "y ~ x + z", cluster=g, **one), want, 1e-7)
        if g == "t":
            np.testing.assert_allclose(R["lm_CR3"], want, rtol=1e-7)


@pytest.mark.parametrize("kind", ["CR2", "CR3"])
def test_ivreg_with_absorbed_effects(d, kind):
    f = "y ~ (x ~ q) + z"
    close(sp.ivreg(f, d, vce=kind, cluster="t", absorb="i"), R["ivreg"][kind])
    close(sp.ivreg(f + " + C(i)", d, vce=kind, cluster="t"), R["ivreg"][kind])


def test_dummies_nested_in_the_clusters_under_cr3(d):
    """The zero eigenvalue of a nested dummy was floored at 1e-12, not dropped:
    rounding error times 1e12 moved the standard error in the fifth digit."""
    fit = sp.regress("y ~ x + z + C(i)", d, vce="CR3", cluster="i")
    close(fit, sp.hdfe_ols("y ~ x + z | i", d, vce="CR3", cluster="i").std_errors)


@pytest.mark.parametrize("fe", ["i", "t", "i + t", "s + t + i", "i[w] + t"])
def test_absorbed_leverage_is_the_projection_on_the_dummies(d, fe):
    """Whichever term is swept out, against the dense hat matrix."""
    terms = terms_of_formula(fe, d)
    D = np.column_stack(
        [
            (c[:, None] == np.unique(c)) * (1 if v is None else v[:, None])
            for c, v in terms
        ]
    )
    for g in ("i", "s", "t"):
        codes = pd.factorize(d[g])[0]
        for w in (None, np.sqrt(d.w.to_numpy())):
            Dw = D if w is None else D * w[:, None]
            u, s, _ = np.linalg.svd(Dw, full_matrices=False)
            u = u[:, s > 1e-9 * s[0]]
            hat = AbsorbedHat(terms, codes, w)
            assert hat.needed == any(
                (pd.Series(codes).groupby(c).nunique() > 1).any() for c, _ in terms
            )
            if not hat.needed:
                continue
            for k in np.unique(codes):
                rows = np.flatnonzero(codes == k)
                gap = u[rows] @ u[rows].T - hat.block(rows)
                if hat._inside is not None:  # nested columns were swept out
                    inside = Dw[rows][:, (np.delete(Dw, rows, 0) == 0).all(0)]
                    gap -= inside @ np.linalg.pinv(inside)
                np.testing.assert_allclose(gap, 0, atol=1e-9)


def test_feols_refuses_cr2_for_an_iv_formula(d):
    """It gave the least-squares sandwich of the 2SLS design (0.13 for 0.18)."""
    for f in ("y ~ z | x ~ q", "y ~ z | i | x ~ q"):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="ivreg"):
            sp.feols(f, d, vce="CR2", cluster="t")
