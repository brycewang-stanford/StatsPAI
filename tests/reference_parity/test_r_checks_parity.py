"""Diagnostics, comparisons and curves of R, translated by ``sp.from_r`` and run.

The numbers are those of R (``_fixtures/_generate_r_checks_R.R``): each call of the
fixture is translated, the Python code is executed as it stands, and every number of
the result is compared.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"


def _rows():
    path = FIXTURES / "r_checks_R.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))[1:]
    return [(*key, [float(v) for v in values.split()]) for *key, values in rows]


ROWS = _rows()


@pytest.fixture(scope="module")
def frames():
    data = pd.read_csv(FIXTURES / "stata_more_commands_data.csv")
    full = data.merge(pd.read_csv(FIXTURES / "r_calls_extra.csv"), on="tt")
    gaps = full.copy()
    for i, column in enumerate(["yy", "x1", "x2", "g", "t", "frac", "bb"]):
        gaps[column] = gaps[column].astype(float)
        gaps.loc[np.arange(4, 215, 40) + 5 * i, column] = np.nan
    return {
        name: d.assign(fold=d["tt"] % 5 + 1, vi=d["frac"] ** 2)
        for name, d in {"full": full, "gaps": gaps}.items()
    }


def _statistic_and_p(r):
    if isinstance(r, dict):
        return [r["statistic"], r["pvalue"]]
    return [r.statistic, r.pvalue]


def _survfit(r):
    """S, its standard error and the limits at t = 1, 1.5, 2, by group."""
    table = r.survival_table
    groups = [table]
    if "group" in table:
        groups = [part for _, part in table.groupby("group", sort=True)]
    rows = pd.DataFrame(
        [part[part["time"] <= t].iloc[-1] for part in groups for t in (1, 1.5, 2)]
    )
    return rows[["survival", "std_err", "ci_lower", "ci_upper"]].to_numpy().T.ravel("F")


def _adjusted(r):
    # R prints the lower triangle by column: 2-1, 3-1, 3-2
    return r["pvalue_adj"]


def _sensemakr(r):
    bounds = r["benchmark_table"]
    columns = ["r2dz_x", "r2yz_dx", "adjusted_estimate", "adjusted_se", "adjusted_t"]
    head = [r["rv_q"], r["rv_qa"], r["partial_r2_yd"]]
    return np.concatenate([head, bounds[columns].to_numpy().ravel()])


READ = {
    "test": _statistic_and_p,
    "vif": lambda r: r["vif_table"]["VIF"],
    "lrtest": lambda r: [r.chi2, r.df, r.p_value],
    "anova": lambda r: r.iloc[1][["F" if "F" in r else "chi2", "pvalue"]],
    "phtest": lambda r: [r["statistic"], r["df"], r["pvalue"]],
    "tukey": lambda r: r[["diff", "ci_lower", "ci_upper", "pvalue_adj"]]
    .to_numpy()
    .ravel(),
    "pairwise": _adjusted,
    "adjusted": lambda r: r,
    "survfit": _survfit,
    "survdiff": lambda r: [r["test_statistic"], r["p_value"]],
    "nls": lambda r: np.column_stack([r.params, r.std_errors]).ravel(),
    "rma": lambda r: [r.estimate, r.se, *r.ci, r.p_value, r.tau2, r.q],
    "loess": lambda r: np.asarray(r.fitted)[:20],
    "sensemakr": _sensemakr,
    "rdbwselect": lambda r: r[["h_left", "h_right", "b_left", "b_right"]]
    .to_numpy()
    .ravel(),
    "glmnet": lambda r: r.coefficients.to_numpy().ravel(),
    "cvglmnet": lambda r: [r.lambda_min, r.lambda_1se],
}


@pytest.mark.parametrize(
    "frame, kind, call, want",
    ROWS,
    ids=[f"{r[0]} {i} {r[2][:60]}" for i, r in enumerate(ROWS)],
)
def test_the_translation_gives_the_numbers_of_r(frame, kind, call, want, frames):
    out = sp.from_r(call)
    assert out["complete"], out
    df = frames[frame]
    if kind == "rma" and frame == "gaps":
        # rma leaves studies out with a warning; ours asks for it
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="Drop"):
            eval(out["python_code"], {"sp": sp, "df": df})
        df = df.dropna(subset=["yy", "frac"])
    fit = eval(out["python_code"], {"sp": sp, "df": df})
    got = np.asarray(READ[kind](fit), dtype=float)
    if 'statistics = "exact"' in call:
        got = np.append(got, [fit.enp, fit.sigma])
    if 'method = "FE"' in call:  # tau2 is not part of the model; R prints 0
        got[5] = 0
    np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize(
    "call, why",
    [
        ("vif(lm(y ~ x * factor(g), df))", "generalized"),
        ("bptest(lm(y ~ x, data = subset(df, g == 1)))", "data of the fit"),
        ("bgtest(lm(y ~ x, df), fill = NA)", "fill"),
        ("TukeyHSD(aov(y ~ g + x, df))", "one factor"),
        ("lrtest(m1, m2, m3)", "two fitted models"),
        ("survfit(coxph(Surv(t, e) ~ x, df))", "Surv"),
        ("ks.test(df$a, df$b)", "group column"),
        ("nls(y ~ SSlogis(x, A, m, s), df)", "start"),
        ("rma(yi, vi, mods = ~ x, data = df)", "meta_regression"),
        ("sensemakr(model = m, treatment = 'd')", "write the model"),
        ("glmnet(X, y)", "columns"),
        ("rdbwselect(df$y, df$x, weights = df$w)", "weights"),
    ],
)
def test_what_has_no_counterpart_is_refused(call, why):
    out = sp.from_r(call)
    assert not out["ok"] and why in out["error"], out


def test_a_fitted_model_is_taken_by_its_name():
    assert sp.from_r("bptest(m)")["python_code"] == "sp.estat(m, 'hettest')"
    assert sp.from_r("anova(m1, m2)")["python_code"] == "sp.anova(m1, m2)"


@pytest.mark.parametrize("components", ["swar", "amemiya", "walhus", "nerlove"])
def test_random_effects_with_missing_rows(components, frames):
    """The rows are left out before the variance components are estimated."""
    with_gaps, keys = frames["gaps"], {"entity": "grp", "time": "ti"}
    complete = with_gaps.dropna(subset=["yy", "x1", "x2"])
    options = {**keys, "method": "random", "random_method": components}
    a = sp.panel(with_gaps, "yy ~ x1 + x2", **options)
    b = sp.panel(complete, "yy ~ x1 + x2", **options)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)
