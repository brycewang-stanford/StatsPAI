"""Post-estimation of discrete-outcome models against Stata 18 and SPost13:
the models that ``test_spost_parity.py`` leaves out.

Reference: ``_fixtures/_generate_parts_m1_counts.do``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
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


def _reference():
    text = (FIX / "parts_m1_counts_Stata.csv").read_text(encoding="utf-8")
    cells = {}
    for line in text.splitlines():
        block, row, col, value = line.split("|")
        text = value.strip()
        number = np.nan if text in (".", ".z") else float(text)
        cells.setdefault(block, {})[row, col] = number
    return cells


REF = _reference()


def _matrix(block: str) -> np.ndarray:
    cells = REF[block]
    out = np.empty((max(int(r) for r, _ in cells), max(int(c) for _, c in cells)))
    for (r, c), v in cells.items():
        out[int(r) - 1, int(c) - 1] = v
    return out


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    d = pd.read_csv(FIX / "ldv_margins_counts.csv")
    d["yt"] = np.maximum(0, 0.3 + 0.8 * d.x - 0.5 * d.z + 0.4 * d.f + (d.y - 1) / 2)
    d["yb"] = (d.y > 0).astype(int)
    d["yo"] = d.y.clip(upper=3)
    d["ym"] = d.y.clip(upper=2)
    n = np.arange(1, len(d) + 1) % 3
    d["lo"] = d.yt - 0.25 * (n == 0)
    d["hi"] = np.where(n == 0, d.yt + 0.5, np.where(n == 1, np.nan, d.yt))
    return d


@pytest.fixture(scope="module")
def fits(d):
    rhs = "x + z + f"
    positive = d[d.y > 0]
    count = {"data": d, "inflate": ["z", "x"]}
    return {
        "mlogit": sp.mlogit(f"ym ~ {rhs}", data=d),
        "oprobit": sp.oprobit(f"yo ~ {rhs}", data=d),
        "tobit": sp.tobit(d, "yt", ["x", "z", "f"]),
        "tpoisson": sp.tpoisson(positive, "y", ["x", "f"]),
        "tnbreg": sp.tnbreg(positive, "y", ["x", "f"]),
        "clogit": sp.clogit(f"yb ~ {rhs}", data=d, group="g"),
        "intreg": sp.intreg(d, "lo", "hi", ["x", "z", "f"]),
        "hurdle": sp.hurdle("y ~ x + f | z + x + f", data=d),
        "zip": sp.zip_model("y ~ x + f", **count),
        "zinb": sp.zinb("y ~ x + f", **count),
    }


FIT = {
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
    "r2_ct": "r2_count",
    "r2_ctadj": "r2_count_adj",
    "r2_mz": "r2_mz",
}


@pytest.mark.parametrize("model", ["mlogit", "oprobit"])
def test_fitstat_matches_spost(fits, model) -> None:
    ours = sp.fitstat(fits[model])
    for (_, stat), value in REF[model].items():
        if np.isnan(value):
            continue
        assert ours[FIT[stat]] == pytest.approx(value, rel=1e-8), stat


def test_fitstat_after_hurdle_is_its_two_parts(fits) -> None:
    ours = sp.fitstat(fits["hurdle"])
    parts = {s: REF["h_logit"]["e", s] + REF["h_tpois"]["e", s] for s in ("ll", "ll_0")}
    # Stata counts the factor's base level in e(k)
    k, n = 4 + 3, REF["h_logit"]["e", "N"]
    lr = 2 * (parts["ll"] - parts["ll_0"])
    want = {
        **parts,
        "K": k,
        "lr_chi2": lr,
        "lr_df": k - 2,
        "r2_mcfadden": 1 - parts["ll"] / parts["ll_0"],
        "r2_ml": 1 - np.exp(-lr / n),
        "aic": -2 * parts["ll"] + 2 * k,
        "bic": -2 * parts["ll"] + k * np.log(n),
    }
    for name, value in want.items():
        assert ours[name] == pytest.approx(value, rel=1e-9), name


# --------------------------------------------------------------- mchange


def _check_changes(table: pd.DataFrame, ref: np.ndarray, skip=()) -> None:
    assert len(table) == len(ref)
    for j, column in enumerate(MC):
        want = ref[:, j].copy()
        have = table[column].to_numpy(dtype=float)
        if column == "p_value":
            # SPost prints 0 for the discrete changes; the others are compared
            # as the statistic they stand for (tails magnify its last digits)
            want[want == 0] = np.nan
            want, have = stats.norm.isf(want / 2), stats.norm.isf(have / 2)
        keep = np.isfinite(want)
        keep[[row for row, name in skip if name == column]] = False
        np.testing.assert_allclose(
            have[keep],
            want[keep],
            rtol=1e-6,
            atol=1e-8 if column in ("start", "end") else 0,
            err_msg=column,
        )


def test_mchange_after_mlogit_matches_spost(fits) -> None:
    table = sp.mchange(fits["mlogit"]).table
    ref = _matrix("mc_mlogit")
    for j in range(3):
        _check_changes(table[table.outcome == j], ref[:, j].reshape(7, len(MC)))


def test_mchange_after_tobit_matches_spost(fits) -> None:
    # Stata's tobit refers its statistics to t(N - number of regressors)
    out = sp.mchange(fits["tobit"], df=900 - 3)
    table = out.table
    assert out.df == 897 and sp.mchange(fits["tobit"]).df == np.inf
    _check_changes(table, _matrix("mc_tobit"))
    default = sp.mchange(fits["tobit"]).table
    np.testing.assert_allclose(
        default["p_value"], 2 * stats.norm.sf(default["statistic"].abs()), rtol=1e-9
    )


def test_mchange_after_weibull_matches_spost() -> None:
    """``margins, dydx()`` differentiates numerically: its standard error of
    the marginal change is 1.3e-6 off the closed form, and ours is not."""
    d = pd.read_csv(FIX / "ldv_margins_durations.csv")
    fit = sp.survreg("t ~ x + C(f)", d, event="died", dist="weibull")
    table, ref = sp.mchange(fit).table, _matrix("mc_streg")
    derived = [(2, c) for c in ("std_error", "statistic", "p_value")]
    _check_changes(table, ref, skip=derived)

    # d median(t)/dx = b_x ln(2)^s mean(exp(x'b)), s = exp(log sigma)
    b, s = fit.params.to_numpy()[:3], np.exp(fit.params.iloc[3])
    X = np.column_stack([np.ones(len(d)), d.x, d.f])
    mean = np.log(2) ** s * np.exp(X @ b)
    grad = np.append(b[1] * (X * mean[:, None]).mean(axis=0), 0.0)
    grad[1] += mean.mean()
    grad[3] = b[1] * mean.mean() * np.log(np.log(2)) * s
    exact = np.sqrt(grad @ np.asarray(fit.vcov()) @ grad)
    assert table["std_error"][2] == pytest.approx(exact, rel=1e-10)
    assert 1e-6 < abs(ref[2, 5] / exact - 1) < 2e-6


def test_mchange_after_hurdle_matches_margins_of_the_joint_likelihood(fits) -> None:
    for e, what in ((1, "n"), (2, "pr(0)")):
        table = sp.mchange(fits["hurdle"], ["x", "f"], predict=what).table
        rows = [table.iloc[0], table.iloc[1], table.iloc[3]]
        for u, row in enumerate(rows, start=1):
            est, se, start, end = _matrix(f"hur_{e}_{u}")[0]
            assert row["estimate"] == pytest.approx(est, rel=1e-6)
            assert row["std_error"] == pytest.approx(se, rel=1e-6)
            assert row["start"] == pytest.approx(start, rel=1e-6)
            assert row["end"] == pytest.approx(end, rel=1e-6)


# --------------------------------------------------------------- listcoef


@pytest.mark.parametrize("model", ["tpoisson", "tnbreg", "clogit"])
@pytest.mark.parametrize("kind", ["factor", "percent"])
def test_listcoef_matches_spost(d, fits, model, kind) -> None:
    sample = d if model == "clogit" else d[d.y > 0]
    out = sp.listcoef(fits[model], kind=kind, data=sample)
    table = out.table.set_index("term")
    ref = _matrix(f"lc_{model}_{kind}")
    change = {"factor": "exp_b", "percent": "pct"}[kind]
    columns = ["coefficient", "statistic", "p_value", change, f"{change}_sd_x", "sd_x"]
    names = [n for n in table.index if n != "Intercept"]
    for row, name in zip(ref, names):
        for column, value in zip(columns, row):  # clogit prints four columns
            assert table.loc[name, column] == pytest.approx(value, rel=1e-6), column


def test_listcoef_after_intreg(d, fits) -> None:
    """SPost takes ``ln(sigma)``, the parameter ``intreg`` estimates, for the
    error's standard deviation in the variance of ``y*``."""
    out = sp.listcoef(fits["intreg"], data=d)
    table = out.table.set_index("term")
    ref = _matrix("lc_intreg_std")
    sigma = REF["intreg"]["e", "sigma"]
    assert out.sd_error == pytest.approx(sigma, rel=1e-8)
    fitted = d[["x", "z", "f"]] @ table.loc[["x", "z", "f"], "coefficient"]
    theirs = np.sqrt(fitted.var() + np.log(sigma) ** 2)
    assert out.sd_latent == pytest.approx(np.sqrt(fitted.var() + sigma**2), rel=1e-12)
    for row, name in zip(ref, ["x", "z", "f"]):
        ours = table.loc[name]
        for column, value in zip(
            ["coefficient", "statistic", "p_value", "b_sd_x"], row[:4]
        ):
            if column == "p_value":  # SPost refers intreg's z to t(N - K)
                z = ours["statistic"]
                assert 2 * stats.norm.sf(abs(z)) == pytest.approx(ours[column])
                assert 2 * stats.t.sf(abs(z), 896) == pytest.approx(value, rel=1e-6)
                continue
            assert ours[column] == pytest.approx(value, rel=1e-6)
        ratio = out.sd_latent / theirs
        assert ours["b_sd_y"] * ratio == pytest.approx(row[4], rel=1e-7)
        assert ours["b_sd_xy"] * ratio == pytest.approx(row[5], rel=1e-7)


# ------------------------------------------------------ zeros, nlcom, levels


@pytest.mark.parametrize("model", ["zip", "zinb", "hurdle"])
def test_expected_zeros_of_two_part_models_match_stata(d, fits, model) -> None:
    out = sp.check_zeroinflation(fits[model])
    assert out["predicted_zeros"] == pytest.approx(REF["zeros"][model, "sum"], rel=1e-7)
    assert out["observed_zeros"] == (d.y == 0).sum()
    assert out["verdict"] == "ok"


def test_clogit_with_large_groups_matches_stata(d) -> None:
    """Three strata of 300 rows with about 150 positives each: the subset sums
    used to underflow in the line search and the fit was refused."""
    fit = sp.clogit("yb ~ x + z + f", data=d, group="g")
    ref = _matrix("lc_clogit_factor")
    np.testing.assert_allclose(fit.params, ref[:, 0], rtol=1e-7)
    np.testing.assert_allclose(fit.params / fit.std_errors, ref[:, 1], rtol=1e-7)


def test_nlcom_with_quoted_names_matches_stata(fits) -> None:
    for model, expr in (
        ("mlogit", "_b[1:x] / _b[2:x]"),
        ("oprobit", "-_b[/cut1] / _b[x]"),
        ("zip", "_b[inflate:x] / x"),
    ):
        est, var = _matrix(f"nl_{model}").ravel()
        out = sp.nlcom(fits[model], expr)
        assert out["estimate"] == pytest.approx(est, rel=1e-7)
        assert out["se"] == pytest.approx(np.sqrt(var), rel=1e-6)


@pytest.mark.parametrize("method", ["normal", "duan"])
def test_levpredict_for_new_rows_matches_stata(d, method) -> None:
    d = d.assign(ly=np.log1p(d.y) + 0.2 * d.x)
    fit = sp.regress("ly ~ x + z + f", data=d[d.g < 3])
    p = sp.levpredict(fit, method=method, newdata=d[d.g == 3])
    assert p.mean() == pytest.approx(REF["lev"][method, "mean"], rel=1e-12)
    assert p.max() == pytest.approx(REF["lev"][method, "max"], rel=1e-12)
    # the package's own command covers the estimation sample
    if method == "normal":
        inside = sp.levpredict(fit, method=method).mean()
        assert inside == pytest.approx(REF["lev"]["package", "in"], rel=1e-12)
