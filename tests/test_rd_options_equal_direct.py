"""RD functions that pass an option to ``sp.rdrobust`` (or to another
function compared with R in ``tests/reference_parity``): the same numbers as
the direct call. Kernel options of the hand-written local regressions are
checked against weighted least squares computed here.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

import statspai as sp

matplotlib.use("Agg")
pytestmark = pytest.mark.filterwarnings("ignore")
DATA = Path(__file__).parent / "reference_parity/_fixtures/option_values_rd.csv"


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(DATA)


def _row(row, fit):
    for name in ("estimate", "se", "pvalue"):
        assert row[name] == pytest.approx(getattr(fit, name), rel=1e-12)


KERNELS = ["triangular", "epanechnikov", "uniform"]

# --- sp.rd_flex without covariates is sp.rdrobust ------------------------
FLEX = [dict(bwselect=b) for b in ("mserd", "msetwo", "msesum", "msecomb1")]
FLEX += [dict(bwselect=b) for b in ("msecomb2", "cerrd", "certwo", "cersum")]
FLEX += [dict(bwselect=b) for b in ("cercomb1", "cercomb2", "cct")]
FLEX += [dict(kernel=k, p=2) for k in KERNELS]
FLEX += [dict(vce=v) for v in ("nn", "hc0", "hc1", "hc2", "hc3")]
FLEX += [dict(cluster="g", vce="hc1"), dict(fuzzy="takeup"), dict(alpha=0.1)]


@pytest.mark.parametrize("options", FLEX, ids=str)
def test_rd_flex_without_covariates(d, options):
    if options.get("bwselect") == "cct":
        pytest.importorskip("rdrobust")
    a = sp.rd_flex(d, "y", "x", **options)
    b = sp.rdrobust(d, "y", "x", **options)
    assert (a.estimate, a.se, a.pvalue) == (b.estimate, b.se, b.pvalue)
    assert tuple(a.ci) == tuple(b.ci)


# --- tables of rdrobust fits ---------------------------------------------
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("p", [1, 2])
def test_rdbalance(d, kernel, p):
    table = sp.rdbalance(d, "x", covs=["z", "x2"], kernel=kernel, p=p)
    for _, row in table.iterrows():
        _row(row, sp.rdrobust(d, row["covariate"], "x", kernel=kernel, p=p))


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("fuzzy", [None, "takeup"])
def test_rdbwsensitivity(d, kernel, fuzzy):
    options = dict(kernel=kernel, fuzzy=fuzzy, p=2)
    table = sp.rdbwsensitivity(d, "y", "x", n_grid=3, **options)
    assert len(table) == 3
    for _, row in table.iterrows():
        _row(row, sp.rdrobust(d, "y", "x", h=row["bandwidth"], **options))


@pytest.mark.parametrize("kernel", KERNELS)
def test_rdplacebo(d, kernel):
    options = dict(kernel=kernel, p=2)
    table = sp.rdplacebo(d, "y", "x", placebo_cutoffs=[-0.5, 0.5], **options)
    assert sorted(table["cutoff"]) == [-0.5, 0.0, 0.5]
    for _, row in table.iterrows():
        c = row["cutoff"]
        side = d if c == 0 else d[d.x < 0] if c < 0 else d[d.x >= 0]
        _row(row, sp.rdrobust(side, "y", "x", c=c, **options))


def test_rdplacebo_names_the_cutoffs_it_cannot_estimate(d):
    # every unit above 0 is treated, so a placebo at 0.5 has no first stage
    with pytest.warns(sp.exceptions.StatsPAIWarning, match="0.5"):
        table = sp.rdplacebo(d, "y", "x", fuzzy="takeup", placebo_cutoffs=[-0.5, 0.5])
    assert sorted(table["cutoff"]) == [-0.5, 0.0]
    _row(
        table[table["cutoff"] == 0].iloc[0],
        sp.rdrobust(d, "y", "x", fuzzy="takeup"),
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_rdsummary(d, kernel):
    options = dict(kernel=kernel, p=2, fuzzy="takeup")
    a = sp.rdsummary(d, "y", "x", verbose=False, **options)["estimate"]
    b = sp.rdrobust(d, "y", "x", **options)
    assert (a.estimate, a.se) == (b.estimate, b.se)


@pytest.mark.parametrize("vce", ["nn", "hc0", "hc1", "hc2", "hc3"])
@pytest.mark.parametrize("fuzzy", [None, "takeup"])
def test_rd_robustness_table(d, vce, fuzzy):
    table = sp.rd_robustness_table(
        d, "y", "x", fuzzy=fuzzy, vce=vce, bwselects=["mserd", "certwo"]
    )
    assert len(table) == 12
    for _, row in table.iterrows():
        fit = sp.rdrobust(
            d,
            "y",
            "x",
            fuzzy=fuzzy,
            vce=vce,
            kernel=row["kernel"],
            bwselect=row["bwselect"],
            p=row["p"],
        )
        detail = fit.detail
        for ours, theirs in (("conv", 0), ("rbc", -1)):
            got = detail.iloc[theirs]
            assert row[f"estimate_{ours}"] == pytest.approx(got["estimate"], rel=1e-12)
            assert row[f"se_{ours}"] == pytest.approx(got["se"], rel=1e-12)


def test_rd_compare_passes_fuzzy_to_every_method_that_has_it(d):
    extra = {
        "randinf": dict(wl=-0.2, wr=0.2, n_perms=10),
        "optimized": dict(M=1.0, M_fuzzy=1.0),
    }
    table = sp.rd_compare(
        d,
        "y",
        "x",
        fuzzy="takeup",
        methods=["rdrobust", "flex", "optimized", "randinf", "honest"],
        method_kwargs=extra,
    ).set_index("method")
    direct = {
        "rdrobust": sp.rdrobust,
        "flex": sp.rd_flex,
        "optimized": sp.rd_optimized,
        "randinf": sp.rdrandinf,
    }
    for name, fn in direct.items():
        fit = fn(d, "y", "x", fuzzy="takeup", **extra.get(name, {}))
        assert table.loc[name, "status"] == "ok"
        assert table.loc[name, "estimate"] == pytest.approx(fit.estimate, rel=1e-12)
        assert table.loc[name, "se"] == pytest.approx(fit.se, rel=1e-12)
        sharp = fn(
            d,
            "y",
            "x",
            **{k: v for k, v in extra.get(name, {}).items() if k != "M_fuzzy"},
        )
        assert abs(sharp.estimate - fit.estimate) > 0.05
    assert "intention to treat" in table.loc["honest", "status"]
    assert table.loc["honest", "estimate"] == pytest.approx(
        sp.rd_honest(d, "y", "x").estimate, rel=1e-12
    )


@pytest.mark.parametrize(
    "treated,options",
    [
        (lambda x: x < 2, {}),
        (lambda x: x < 2, dict(kernel="uniform", p=2)),
        (lambda x: x < -0.9, dict(h=0.2, b=0.3)),
    ],
    ids=["constant", "constant_p2", "constant_in_the_window"],
)
def test_a_treatment_that_never_changes_is_refused(d, treated, options):
    # the ratio used to come back as 1e15; R rdrobust stops as well
    w = treated(d.x).astype(float)
    with pytest.raises(sp.exceptions.IdentificationFailure, match="does not change"):
        sp.rdrobust(d.assign(w=w), "y", "x", fuzzy="w", **options)


# --- local randomization --------------------------------------------------
@pytest.mark.parametrize("statistic", ["diffmeans", "ranksum", "ksmirnov"])
def test_rdsensitivity_is_rdrandinf_window_by_window(d, statistic):
    table = sp.rdsensitivity(
        d, "y", "x", wlist=[0.1, 0.2], statistic=statistic, n_perms=200, seed=7
    )
    for _, row in table.iterrows():
        w = row["window"]
        fit = sp.rdrandinf(
            d, "y", "x", wl=-w, wr=w, statistic=statistic, n_perms=200, seed=7
        )
        assert row["estimate"] == pytest.approx(fit.estimate, rel=1e-12)
        assert row["pvalue"] == pytest.approx(fit.pvalue, abs=1e-12)


@pytest.mark.parametrize("vce", ["hc1", "hc2", "hc3"])
def test_rdsensitivity_linear_adjustment(d, vce):
    table = sp.rdsensitivity(d, "y", "x", wlist=[0.2], p=1, vce=vce, n_perms=50, seed=7)
    fit = sp.rdrandinf(d, "y", "x", wl=-0.2, wr=0.2, p=1, vce=vce, n_perms=50, seed=7)
    assert table["estimate"][0] == pytest.approx(fit.estimate, rel=1e-12)
    assert table["se"][0] == pytest.approx(fit.se, rel=1e-12)


def test_rdrandinf_dscale_is_d_in_control_standard_deviations(d):
    where = dict(y="y", x="x", wl=-0.2, wr=0.2, n_perms=10)
    left = d[(d.x >= -0.2) & (d.x < 0)]
    a = sp.rdrandinf(d, dscale=0.3, **where).model_info
    b = sp.rdrandinf(d, d=0.3 * left.y.std(), **where).model_info
    assert a["power_d"] == pytest.approx(0.3 * left.y.std(), rel=1e-12)
    assert a["power"] == pytest.approx(b["power"], rel=1e-12)


# --- names of the same thing ----------------------------------------------
@pytest.mark.parametrize("kernel", KERNELS)
def test_rd_discrete_K_is_M(d, kernel):
    s = d.assign(x=np.round(d.x * 10) / 10)
    a = sp.rd_discrete(s, "y", "x", K=1.5, kernel=kernel)
    b = sp.rd_discrete(s, "y", "x", M=1.5, kernel=kernel)
    assert (a.estimate, a.se, tuple(a.ci)) == (b.estimate, b.se, tuple(b.ci))


def test_rdit_hac_is_the_default(d):
    s = d.assign(tt=np.arange(len(d)))
    a = sp.rdit(s, "y", "tt", 450, h=200, vce="hac")
    b = sp.rdit(s, "y", "tt", 450, h=200)
    assert (a.estimate, a.se) == (b.estimate, b.se)


def test_rdhte_cr1_is_the_clustered_default(d):
    where = dict(y="y", x="x", z="z", cluster="g")
    a, b = sp.rdhte(d, h=0.4, vce="cr1", **where), sp.rdhte(d, h=0.4, **where)
    assert (a.estimate, a.se) == (b.estimate, b.se)
    assert sp.rdbwhte(d, vce="cr1", **where) == sp.rdbwhte(d, **where)


def test_rd_extrapolate_h_local(d):
    out = sp.rd_extrapolate(d, "y", "x", covs=["z"], h_local=0.3)
    local = sp.rdrobust(d, "y", "x", h=0.3)
    got = out.model_info["local_rd_estimate"]
    assert (got["estimate"], got["se"]) == (local.estimate, local.se)
    assert sp.rd_extrapolate(d, "y", "x", covs=["z"], h_local=0.5).estimate == (
        out.estimate  # a comparison number: the extrapolation does not use it
    )


# --- kernels of the hand-written local regressions -------------------------
def _k(u, kernel):
    if kernel == "gaussian":
        return np.exp(-0.5 * u**2)
    inside = (np.abs(u) <= 1).astype(float)
    if kernel == "uniform":
        return inside
    return inside * ((1 - np.abs(u)) if kernel == "triangular" else (1 - u**2))


def _jump(y, x, h, kernel):
    w = _k(x / h, kernel)
    out = []
    for side in (x >= 0, x < 0):
        s = side & (w > 0)
        X = np.column_stack([np.ones(s.sum()), x[s]])
        out.append(np.linalg.solve(X.T @ (w[s, None] * X), X.T @ (w[s] * y[s]))[0])
    return out[0] - out[1]


@pytest.mark.parametrize("kernel", KERNELS + ["gaussian"])
def test_rd_distribution_effects_are_local_linear_jumps(d, kernel):
    out = sp.rd_distribution(
        d,
        "y",
        "x",
        bandwidth=0.6,
        kernel=kernel,
        quantiles=np.array([0.3, 0.7]),
        n_boot=5,
    )
    also = sp.rd_distributional_design(
        d, "y", "x", bandwidth=0.6, kernel=kernel, quantiles=np.array([0.3, 0.7])
    )
    x = d.x.to_numpy()
    for j, at in enumerate(out.y_at_quantile):
        want = _jump((d.y <= at).to_numpy(float), x, 0.6, kernel)
        assert out.cdf_effect[j] == pytest.approx(want, rel=1e-9)
        assert also.rdd_effect[j] == pytest.approx(want, rel=1e-9)
