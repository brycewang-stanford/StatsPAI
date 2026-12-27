"""``sp.xtivreg`` with a regressor that repeats another one, against Stata 18.

``c1 = 1 - 3 x1`` repeats ``x1`` everywhere, ``c2 = x1 + id`` within units only.
The two-stage solve inverted a singular matrix: slopes that were rounding noise,
standard errors of 0 or 1e6, no message. In random effects ``c2`` is identified,
but the within regression behind ``sigma_e`` had the same problem, so every
coefficient was off (``_fixtures/_generate_opt27_panel_xtivreg.do``).

``w`` is an excluded instrument that is constant within units. On the balanced
panel it used to be left out of the between regression behind ``sigma_u``
(1.106 where Stata has 1.073), which moved every random-effects coefficient.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(
    FX / "opt27_panel_xtivreg_Stata.csv", skipinitialspace=True, na_values="."
)
CASES = list(REF.groupby(["sample", "extra", "method"], sort=False).groups)


@pytest.fixture(scope="module")
def d():
    d = pd.read_csv(FX / "panel_ec_data.csv")
    return d.assign(c1=1 - 3 * d.x1, c2=d.x1 + d.id)


def _fit(d, sample, x, method):
    name, *switch = method.split()
    how = dict.fromkeys(switch, True)
    return sp.xtivreg(
        d if sample == "balanced" else d[d.holes != 1],
        "y1",
        x,
        endog=["y2"],
        instruments=["x3", "x4", "w"],
        id="id",
        method=name,
        time="t" if name == "fd" else None,
        **how,
    )


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("sample, extra, method", CASES)
def test_against_stata(d, sample, extra, method):
    ref = REF[(REF.iloc[:, :3] == [sample, extra, method]).all(axis=1)]
    ref = ref.assign(term=ref["term"].str.replace("D.", "")).set_index("term")
    fit = _fit(d, sample, ["x1", "x2", extra], method)
    if extra == "c2" and method == "fd":
        # on the panel with holes Stata keeps c2, whose differences are x1's
        ref = ref.rename(index={"c2": "x1", "oD.x1": "oD.c2"})
    sigma = ref.loc["sigma"]
    if (sample, extra) == ("holes", "c1") and method in ("re", "re ec2sls"):
        # Stata counts the omitted c1 in the K behind sigma_e, so its numbers
        # change with a column it leaves out; ours are those without it
        alone = _fit(d, sample, ["x1", "x2"], method)
        np.testing.assert_allclose(fit.params, alone.params, rtol=1e-12)
        np.testing.assert_allclose(fit.std_errors, alone.std_errors, rtol=1e-12)
        free = fit.data_info["nobs"] - fit.model_info["n_groups"] - 4 + 1
        ssr = fit.model_info["sigma_e"] ** 2 * free
        assert sigma["b"] ** 2 * (free - 1) == pytest.approx(ssr, rel=1e-9)
        return
    ref = ref.drop(index="sigma").rename(index={"_cons": "Intercept"})
    ref = ref[~ref.index.str.startswith("o")]
    assert sorted(fit.params.index) == sorted(ref.index)
    np.testing.assert_allclose(fit.params[ref.index], ref["b"], rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors[ref.index], ref["se"], rtol=1e-9)
    if method != "be":
        assert fit.model_info["sigma_e"] == pytest.approx(sigma["b"], rel=1e-9)
        if (extra, method) != ("c2", "fd"):  # levels of the column that is kept
            assert fit.model_info["sigma_u"] == pytest.approx(sigma["se"], rel=1e-9)


def test_the_omission_is_announced(d):
    with pytest.warns(UserWarning, match="c1 omitted because of collinearity"):
        _fit(d, "balanced", ["x1", "x2", "c1"], "re")
    # Stata stops here ("collinear with the panel variable")
    with pytest.warns(UserWarning, match="within panels"):
        fit = _fit(d, "balanced", ["x1", "x2", "c2"], "fe")
    alone = _fit(d, "balanced", ["x1", "x2"], "fe")
    np.testing.assert_allclose(fit.params, alone.params, rtol=1e-10)
    np.testing.assert_allclose(fit.std_errors, alone.std_errors, rtol=1e-10)


def test_an_endogenous_regressor_that_repeats_an_exogenous_one(d):
    with pytest.raises(sp.MethodIncompatibility, match="collinear"):
        sp.xtivreg(
            d,
            "y1",
            ["x1", "x2"],
            endog=["c1"],
            instruments=["x3", "x4"],
            id="id",
            method="fe",
        )


def test_the_bias_corrected_dynamic_panel_refuses(d):
    """It used to end in a bare LinAlgError; Stata's xtlsdvc omits the column."""
    with pytest.raises(sp.IdentificationFailure, match="c1.*collinear"):
        sp.xtlsdvc(d, "y", ["x1", "c1"], id="id", time="t")
