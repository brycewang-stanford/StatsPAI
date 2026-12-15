"""``sp.fitstat``, ``sp.listcoef``, ``sp.mchange``, ``sp.countfit`` against
SPost13 in Stata 18 (fitstat 4.1.10, listcoef 5.0.0, mchange 4.0.0,
countfit 3.2.2), run as black boxes by ``_fixtures/_generate_spost_Stata.do``.

Three SPost outputs are not reproduced, on purpose; each has a test here
that shows why:

* ``fitstat`` after ``zip`` / ``zinb`` prints the LR statistic of the
  two-constant null next to a p-value of another test;
* ``listcoef`` after ``tobit`` squares the error variance;
* ``listcoef`` after ``zip`` / ``zinb`` pairs the inflation coefficients
  with the standard deviations of the count equation's regressors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


def _reference():
    text = (FIX / "spost_Stata.csv").read_text(encoding="utf-8")
    cells = {}
    for line in text.splitlines():
        block, row, col, value = line.split("|")
        v = np.nan if value.strip().startswith(".") and len(value.strip()) <= 2 else 0.0
        cells.setdefault(block, {})[row, col] = v if np.isnan(v) else float(value)
    return cells


REF = _reference()


def _matrix(block: str) -> np.ndarray:
    cells = REF[block]
    m = np.full((max(int(r) for r, _ in cells), max(int(c) for _, c in cells)), np.nan)
    for (r, c), v in cells.items():
        m[int(r) - 1, int(c) - 1] = v
    return m


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    d = pd.read_csv(FIX / "ldv_margins_counts.csv")
    d["yt"] = np.maximum(0, 0.3 + 0.8 * d.x - 0.5 * d.z + 0.4 * d.f + (d.y - 1) / 2)
    d["yb"] = (d.y > 0).astype(int)
    d["yo"] = d.y.clip(upper=3)
    d["ym"] = d.y.clip(upper=2)
    d["w"] = d.g + 1.0
    return d


@pytest.fixture(scope="module")
def fits(d):
    count = {"data": d, "inflate": ["z", "x"]}
    rhs = "x + z + f"
    positive = d[d.y > 0]
    return {
        "zip": sp.zip_model("y ~ x + f", **count),
        "zinb": sp.zinb("y ~ x + f", **count),
        "tobit": sp.tobit(d, "yt", ["x", "z", "f"]),
        "tnbreg": sp.tnbreg(positive, "y", ["x", "f"]),
        "tpoisson": sp.tpoisson(positive, "y", ["x", "f"]),
        "logit": sp.logit(f"yb ~ {rhs}", data=d),
        "wlogit": sp.logit(f"yb ~ {rhs}", data=d, weights="w", robust="hc1"),
        "probit": sp.probit(f"yb ~ {rhs}", data=d),
        "ologit": sp.ologit(f"yo ~ {rhs}", data=d),
        "regress": sp.regress(f"yt ~ {rhs}", data=d),
        "nbreg": sp.nbreg(f"y ~ {rhs}", data=d),
        "mlogit": sp.mlogit(f"ym ~ {rhs}", data=d),
        "poisson": sp.poisson("y ~ x + C(g)", data=d),
    }


# --------------------------------------------------------------- fitstat


NAMES = {
    "ll": "ll",
    "ll_0": "ll_0",
    "N": "N",
    "Nparm": "K",
    "dev_df": "deviance_df",
    "dev": "deviance",
    "lrx2": "lr_chi2",
    "x2_df": "lr_df",
    "r2_mf": "r2_mcfadden",
    "r2_mfadj": "r2_mcfadden_adj",
    "r2_ml": "r2_ml",
    "r2_cu": "r2_cu",
    "aic": "aic",
    "aicbyn": "aic_n",
    "bic": "bic",
    "bic_p": "bic_prime",
}


@pytest.mark.parametrize("model", ["zip", "zinb", "tobit", "tnbreg"])
def test_fitstat_matches_spost(fits, model) -> None:
    ours = sp.fitstat(fits[model])
    cells = REF[model]
    assert len(cells) == len(NAMES)
    for (_, stat), value in cells.items():
        # log-likelihoods at the optimum: 1e-9 is the optimizers' tolerance
        assert ours[NAMES[stat]] == pytest.approx(value, rel=1e-9), stat


def test_fitstat_after_tpoisson_uses_the_maximized_null(d, fits) -> None:
    """Stata's e(ll_0) after ``tpoisson`` is not a maximum.

    ``tpoisson y if y>0, ll(0)`` itself reports ll = -828.95753 for the
    constant-only model and "LR chi2(0) = 11.20" against its own e(ll_0);
    fitstat passes e(ll_0) on. Ours is the maximum.
    """
    ours = sp.fitstat(fits["tpoisson"])
    ref = {stat: v for (_, stat), v in REF["tpoisson"].items()}
    for stat in ("ll", "N", "Nparm", "dev_df", "dev", "x2_df", "aic", "bic"):
        assert ours[NAMES[stat]] == pytest.approx(ref[stat], rel=1e-9), stat
    assert ours["ll_0"] == pytest.approx(-828.95753, abs=5e-6)
    y = d.y[d.y > 0].to_numpy()

    def loglik(b: float) -> float:
        mu = np.exp(b)
        return float((stats.poisson.logpmf(y, mu) - np.log1p(-np.exp(-mu))).sum())

    grid = [loglik(b) for b in np.linspace(0.7, 0.9, 2001)]
    assert ref["ll_0"] < max(grid) <= ours["ll_0"] + 1e-9


def test_fitstat_pvalue_belongs_to_its_statistic(fits) -> None:
    """SPost returns r(x2p) = 1.07e-28 for LR(4) = 180.1 after this zip."""
    fs = sp.fitstat(fits["zip"])
    assert fs["lr_pvalue"] == pytest.approx(stats.chi2.sf(fs["lr_chi2"], 4), rel=1e-12)


# -------------------------------------------------------------- listcoef

LC = {
    "factor": ["coefficient", "statistic", "p_value", "exp_b", "exp_b_sd_x", "sd_x"],
    "percent": ["coefficient", "statistic", "p_value", "pct", "pct_sd_x", "sd_x"],
    "std": [
        "coefficient",
        "statistic",
        "p_value",
        "b_sd_x",
        "b_sd_y",
        "b_sd_xy",
        "sd_x",
    ],
}


def _spost_rows(table: pd.DataFrame) -> pd.DataFrame:
    """SPost's row order: the regressors, then the constant."""
    is_constant = table["term"] == "Intercept"
    return pd.concat([table[~is_constant], table[is_constant]], ignore_index=True)


@pytest.mark.parametrize(
    "model,kind",
    [
        ("logit", "factor"),
        ("logit", "percent"),
        ("logit", "std"),
        ("wlogit", "factor"),
        ("probit", "std"),
        ("ologit", "factor"),
        ("ologit", "std"),
        ("regress", "std"),
        ("nbreg", "factor"),
    ],
)
def test_listcoef_matches_spost(fits, model, kind) -> None:
    ours = _spost_rows(sp.listcoef(fits[model], kind).table)
    ref = _matrix(f"lc_{model}_{kind}")[: len(ours)]
    skip = ()
    if model == "wlogit":
        # standard errors of weighted fits have their own parity tests
        skip = ("statistic", "p_value")
    for j, column in enumerate(LC[kind]):
        if column not in skip:
            # observed 1.7e-8 after Stata's logit (its own stopping rule),
            # below 1e-12 after the others
            np.testing.assert_allclose(ours[column], ref[:, j], rtol=1e-7, atol=1e-12)


def test_listcoef_multinomial_matches_spost(fits) -> None:
    ours = sp.listcoef(fits["mlogit"]).table
    ref = _matrix("lc_mlogit_factor")
    assert ref.shape == (18, 5)
    for j, column in enumerate(LC["factor"][:5]):
        np.testing.assert_allclose(ours[column], ref[:, j], rtol=1e-9)


def test_listcoef_zinb_pairs_each_coefficient_with_its_regressor(d, fits) -> None:
    table = sp.listcoef(fits["zinb"]).table
    count = _spost_rows(table[table.equation == "count"])
    ref = _matrix("lc_zinb_count")[:3]
    for j, column in enumerate(LC["factor"]):
        np.testing.assert_allclose(count[column], ref[:, j], rtol=1e-9)
    binary = _spost_rows(table[table.equation == "inflate"])
    ref = _matrix("lc_zinb_binary")
    for j in range(4):  # b, z, p and e^b agree
        np.testing.assert_allclose(binary[LC["factor"][j]], ref[:, j], rtol=1e-9)
    # SPost: z with the SD of x, x with the SD of f (the count equation's
    # regressors in order). Ours: each with its own.
    np.testing.assert_allclose(ref[:2, 5], [d.x.std(), d.f.std()], rtol=1e-9)
    np.testing.assert_allclose(binary["sd_x"][:2], [d.z.std(), d.x.std()], rtol=1e-12)


def test_listcoef_tobit_is_free_of_the_unit_of_the_outcome(d, fits) -> None:
    ours = sp.listcoef(fits["tobit"], data=d)
    table = _spost_rows(ours.table)
    ref = _matrix("lc_tobit_std")
    for j in (0, 3, 6):  # b, b * sd_x, sd_x
        np.testing.assert_allclose(table[LC["std"][j]], ref[:, j], rtol=1e-7)
    # SPost's latent SD is sqrt(Var(xb) + sigma^4)
    sigma2 = fits["tobit"].params["sigma"] ** 2
    var_xb = ours.sd_latent**2 - sigma2
    np.testing.assert_allclose(
        ref[:3, 4], ref[:3, 0] / np.sqrt(var_xb + sigma2**2), rtol=1e-6
    )
    d3 = d.assign(y3=3 * d.yt)
    scaled = sp.listcoef(sp.tobit(d3, "y3", ["x", "z", "f"]), data=d3).table
    np.testing.assert_allclose(
        _spost_rows(scaled)["b_sd_xy"][:3], table["b_sd_xy"][:3], rtol=1e-7
    )


# --------------------------------------------------------------- mchange

MC = [
    "estimate",
    "p_value",
    "conf_low",
    "conf_high",
    "statistic",
    "std_error",
    "start",
    "end",
]


def _check_changes(table: pd.DataFrame, ref: np.ndarray) -> None:
    assert len(table) == len(ref)
    for j, column in enumerate(MC):
        # observed 1.5e-7, from the numerical derivatives of Stata's margins
        np.testing.assert_allclose(
            table[column], ref[:, j], rtol=5e-7, atol=1e-7, err_msg=column
        )


@pytest.mark.parametrize(
    "model,tag,kwargs",
    [
        ("logit", "mc_logit", {"amount": "all", "centered": True}),
        ("logit", "mc_logit_means", {"atmeans": True}),
        ("logit", "mc_logit_trim", {"amount": "range", "trim": 10, "at": {"z": 1}}),
        ("poisson", "mc_poisson", {}),
    ],
)
def test_mchange_matches_spost(fits, model, tag, kwargs) -> None:
    table = sp.mchange(fits[model], **kwargs).table
    if model == "poisson":  # SPost lists the regressors in the command's order
        table = table.sort_values("term", key=lambda s: s != "x", kind="stable")
    _check_changes(table, _matrix(tag))


def test_mchange_after_zinb_matches_spost(fits) -> None:
    ref = _matrix("mc_zinb")
    # x: +1, +SD, Marginal; f; z: +1, +SD, Marginal
    _check_changes(sp.mchange(fits["zinb"]).table, ref)


def test_mchange_of_count_probabilities_matches_spost(fits) -> None:
    table = sp.mchange(fits["zinb"], ["x", "f"], predict=["pr(0)", "pr(2)"]).table
    ref = _matrix("mc_zinb_pr")
    for j, stat in enumerate(("pr(0)", "pr(2)")):
        block = table[table.outcome == stat]
        _check_changes(block, ref[:, j].reshape(4, len(MC)))


def test_mchange_of_ordered_probabilities_matches_spost(fits) -> None:
    table = sp.mchange(fits["ologit"]).table
    ref = _matrix("mc_ologit")
    for j in range(4):
        block = table[table.outcome == j]
        _check_changes(block, ref[:, j].reshape(7, len(MC)))


# -------------------------------------------------------------- countfit


def test_countfit_matches_spost(d, fits) -> None:
    out = sp.countfit("y ~ x + f", data=d, inflate=["z", "x"], vuong=True)
    labels = {"poisson": "PRM", "nbreg": "NBRM", "zip": "ZIP", "zinb": "ZINB"}
    columns = {
        "obeq": "observed",
        "preq": "predicted",
        "dif": "difference",
        "pearson": "pearson",
    }
    for model, label in labels.items():
        block = out.probabilities.query("model == @model").set_index("count")
        for stat, column in columns.items():
            ref = [REF["countfit"][f"{label}{k}", stat] for k in range(10)]
            # countfit fits nbreg at Stata's default tolerance (1.4e-8 off)
            tol = 5e-6 if stat == "pearson" else 5e-8
            np.testing.assert_allclose(
                block[column], ref, rtol=tol, atol=3e-8, err_msg=(model, stat)
            )
    # printed by countfit to three decimals
    tests = out.tests.set_index(["model", "versus", "criterion"])["statistic"]
    assert tests["poisson", "nbreg", "BIC"] == pytest.approx(396.091, abs=6e-4)
    assert tests["poisson", "nbreg", "LR"] == pytest.approx(402.893, abs=6e-4)
    assert tests["nbreg", "zip", "AIC"] == pytest.approx(-47.946, abs=6e-4)
    assert tests["zip", "zinb", "LR"] == pytest.approx(77.050, abs=6e-4)
    assert tests["poisson", "zip", "Vuong"] == pytest.approx(7.534, abs=6e-4)
    assert tests["nbreg", "zinb", "Vuong"] == pytest.approx(2.881, abs=6e-4)
