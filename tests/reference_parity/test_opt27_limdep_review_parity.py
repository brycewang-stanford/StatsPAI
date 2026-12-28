"""Second pass over the limited dependent variable models (2026-12-28).

``qcount(offset=, exposure=)`` against R ``Qtools::rq.counts`` on the noise
that R drew, ``clogit`` on outcomes coded 1/2/3 against Stata 18, and inputs
that were fitted without a word: a dependent regressor in ``mixlogit``, an
outcome coded 1/2 in ``biprobit``, negative weights and outcomes in
``ppmlhdfe``. Weights of zero in whole clusters, against Stata, for the
functions the first pass had compared with their own fit on the other rows.
References: ``_fixtures/_generate_opt27_limdep_review_*``.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = pathlib.Path(__file__).parent / "_fixtures"
D = pd.read_csv(FIX / "opt27_limdep_data.csv")
R = json.loads((FIX / "opt27_limdep_review_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "opt27_limdep_review_Stata.csv", skipinitialspace=True)


class _Noise:
    """Hands out R's uniforms in the place of NumPy's."""

    def __init__(self, draws: Any) -> None:
        self.draws = iter(np.asarray(draws, dtype=float))

    def random(self, n: int) -> np.ndarray:
        u = next(self.draws)
        assert len(u) == n
        return np.asarray(u)


@pytest.mark.parametrize("tau", [50, 75])
@pytest.mark.parametrize("option, column", [("offset", "off"), ("exposure", "expo")])
def test_qcount_offset_matches_rq_counts(monkeypatch, option, column, tau):
    d = D.set_index("row").loc[R["row"]]
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: _Noise(R["noise"]))
    fit = sp.qcount("yp ~ x1 + z", d, quantile=tau / 100, reps=2, **{option: column})
    # a linear program with one solution (the generator keeps an odd N)
    np.testing.assert_allclose(fit.params, R[f"{column}{tau}"], rtol=1e-10)


@pytest.mark.parametrize("vce", ["oim", "robust"])
@pytest.mark.parametrize("outcome", ["two", "many"])
def test_clogit_reads_a_nonzero_outcome_as_positive(outcome, vce):
    """The docstring promised it, but the likelihood took the number: with a
    2 for the choice in half of the cases the coefficients were 2.5 times too
    large, and with a 2 in all of them of order 1e153."""
    d = pd.read_csv(FIX / "b7_choice.csv")
    d["two"] = d["choice"] * (1 + d["case"] % 2)
    d["many"] = d["two"].mask(np.arange(1, len(d) + 1) % 11 == 0, 3)
    options: Dict[str, Any] = {} if vce == "oim" else {"vce": vce}
    fit = sp.clogit(f"{outcome} ~ price + time", d, group="case", **options)
    ref = STATA[STATA["key"] == f"{outcome}_{vce}"].set_index("coef")
    np.testing.assert_allclose(fit.params[["price", "time"]], ref["b"], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors[["price", "time"]], ref["se"], rtol=1e-8)


PW = dict(weights="pz", weights_as="sampling", vce="cluster", cluster="firm")
FW = dict(weights="fw", weights_as="frequency")


@pytest.mark.filterwarnings("ignore:.*zero weight")
@pytest.mark.parametrize(
    "key, formula, options",
    [
        ("fmm_regress", "cost ~ x1", PW),
        ("fmm_poisson", "yn ~ x1", {**PW, "family": "poisson"}),
        ("fmm_frequency", "cost ~ x1", FW),
    ],
)
def test_fmm_with_weights_matches_stata(key, formula, options):
    """Two of the ten clusters have weight zero throughout."""
    fit = sp.fmm(formula, D, 2, seed=1, **options)
    ref = STATA[STATA["key"] == key].set_index("coef")
    assert fit.n_obs == ref.loc["N", "b"]
    table = ref.drop(index="N")[["b", "se"]].to_numpy()
    # Stata: share, two slopes, two constants, variances. Here class by class,
    # and the classes are numbered by their mean.
    order, sign = [0, 3, 1, 4, 2, 5, 6], 1.0
    if (fit.params.iloc[2] < fit.params.iloc[4]) != (table[1, 0] < table[2, 0]):
        order, sign = [0, 4, 2, 3, 1, 6, 5], -1.0
    table = table[order[: len(table)]]
    table[0, 0] *= sign
    # both stop on a scaled gradient, far below this
    np.testing.assert_allclose(fit.params, table[:, 0], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors, table[:, 1], rtol=1e-8)


@pytest.mark.filterwarnings("ignore:.*zero weight")
def test_counts_with_clusters_of_weight_zero_match_stata():
    nb1 = sp.count_reg("yn ~ x1 + x2", D, dist="nb1", **PW)
    gp = sp.gpoisson("yp ~ x1 + x2", D, **PW)
    # the likelihood by mlexp is differentiated numerically by Stata
    for fit, key, rtol in ((nb1, "count_reg_nb1", 1e-8), (gp, "gpoisson", 1e-6)):
        ref = STATA[STATA["key"] == key].set_index("coef")
        assert fit.data_info["nobs"] == ref.loc["N", "b"]
        # x1, x2, constant, ancillary there; the constant is first here
        table = ref.drop(index="N")[["b", "se"]].to_numpy()[[2, 0, 1, 3]]
        np.testing.assert_allclose(fit.params, table[:, 0], rtol=rtol)
        np.testing.assert_allclose(fit.std_errors, table[:, 1], rtol=rtol)


def test_mixlogit_vce_words_are_the_robust_switch():
    """``robust=`` is compared with Stata in ``test_panel_mixlogit_parity.py``."""
    d = pd.read_csv(FIX / "b7_choice.csv")
    call: Dict[str, Any] = dict(
        y="choice", chid="case", x_fixed=["price"], x_random=["time"], n_draws=20
    )
    a, b = sp.mixlogit(d, vce="robust", **call), sp.mixlogit(d, robust=True, **call)
    c, e = sp.mixlogit(d, vce="nonrobust", **call), sp.mixlogit(d, robust=False, **call)
    np.testing.assert_array_equal(a.std_errors, b.std_errors)
    np.testing.assert_array_equal(c.std_errors, e.std_errors)
    assert not np.allclose(a.std_errors, c.std_errors, rtol=1e-3)
    with pytest.raises(MethodIncompatibility):
        sp.mixlogit(d, vce="hc3", **call)


def test_mixlogit_refuses_what_a_choice_cannot_identify():
    """Stata's ``mixlogit`` stops with 498 and 459. Here the fit went on: three
    coefficients with a standard error of zero."""
    d = pd.read_csv(FIX / "b7_choice.csv")
    d["sum_"], d["person"] = d["price"] - 2 * d["time"], 1.5 * d["case"]
    call: Dict[str, Any] = dict(y="choice", chid="case", x_random=["time"], n_draws=20)
    with pytest.raises(MethodIncompatibility, match="collinear within"):
        sp.mixlogit(d, x_fixed=["price", "sum_"], **call)
    with pytest.raises(MethodIncompatibility, match="do not vary within"):
        sp.mixlogit(d, x_fixed=["price", "person"], **call)
    # an error component beside a fixed coefficient has no mean of its own
    fit = sp.mixlogit(
        d, x_fixed=["price", "time"], random_dist={"time": "zero_mean_normal"}, **call
    )
    assert np.isfinite(fit.params).all()


def test_biprobit_refuses_an_outcome_that_is_not_0_1():
    """With 1/2 codes the slope came out with the wrong sign, and an outcome
    that never varies with a standard error of 1e8."""
    d = D.assign(b12=D["bin"] + 1, ones=1, flag=D["bin"] == 1)
    for y in ("b12", "ones"):
        with pytest.raises(MethodIncompatibility, match="must be 0/1"):
            sp.biprobit(d, y, "bin2", ["x1"], ["z"])
        with pytest.raises(MethodIncompatibility, match="must be 0/1"):
            sp.biprobit(d, "bin2", y, ["z"], ["x1"])
    a, b = (sp.biprobit(d, y, "bin2", ["x1"], ["z"]) for y in ("bin", "flag"))
    np.testing.assert_array_equal(a.params, b.params)


@pytest.mark.parametrize("options", [{}, {"cluster": "firm", "vce": "wild"}])
def test_ppmlhdfe_refuses_a_negative_outcome(options):
    """Stata: "yp must be greater than or equal to zero", r(459)."""
    d = D.assign(yp=D["yp"].mask(D["row"] == 6, -1))
    with pytest.raises(MethodIncompatibility, match="negative value"):
        sp.ppmlhdfe("yp ~ x1 | f", d, **options)


@pytest.mark.parametrize("value", [-1.0, np.inf])
def test_ppmlhdfe_and_gengam_refuse_impossible_weights(value):
    """Stata: "negative weights encountered", r(402)."""
    d = D.assign(bad=D["fw"].mask(D["row"] == 6, value))
    refused = (MethodIncompatibility, sp.exceptions.DataInsufficient)
    with pytest.raises(refused, match="weights"):
        sp.ppmlhdfe("yp ~ x1 | f", d, weights="bad")
    with pytest.raises(refused, match="weights"):
        sp.gengam("cost ~ x1", d, weights="bad")
