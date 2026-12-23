"""``sp.drdid(cluster=)`` and ``est_method='ipw_cells'``: identities, refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.did._drdid_cells import ipw_cells_rc
from statspai.did._rcs import std_ipw_did_rc
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _rows(seed=0, n=800, shift=0.0):
    rng = np.random.default_rng(seed)
    t, d = rng.integers(0, 2, n), rng.integers(0, 2, n)
    x = rng.normal(size=n) + shift * (0.3 * d + 0.3 * t + 0.2 * d * t)
    y = 1 + x + 0.5 * t + 0.6 * t * x + 0.3 * d + d * t + rng.normal(size=n)
    return pd.DataFrame(
        {"y": y, "d": d, "t": t, "x": x, "g": np.arange(n) // 10, "w": 1.0 + d}
    )


def _panel(seed=1, n=300):
    rng = np.random.default_rng(seed)
    d, x = rng.integers(0, 2, n), rng.normal(size=n)
    parts = []
    for t in (0, 1):
        y = x + t * (0.5 + 0.3 * x + d) + rng.normal(size=n)
        parts.append(
            pd.DataFrame(
                {
                    "i": np.arange(n),
                    "t": t,
                    "y": y,
                    "d": d,
                    "x": x,
                    "g": np.arange(n) // 6,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("est", ["dr", "ipw", "reg", "ipw_cells"])
def test_one_row_per_cluster_is_the_unclustered_se(est):
    df = _rows()
    df["row"] = np.arange(len(df))
    kw = dict(y="y", treat="d", time="t", covariates=["x"], est_method=est)
    plain, own = sp.drdid(df, **kw), sp.drdid(df, cluster="row", **kw)
    assert own.estimate == plain.estimate
    assert own.se == pytest.approx(plain.se, rel=1e-12)
    assert own.model_info["n_clusters"] == len(df)


def test_duplicated_rows_clustered_give_the_original_se():
    """Stacking the sample twice and clustering on the row id changes nothing."""
    df = _rows()
    df["row"] = np.arange(len(df))
    twice = pd.concat([df, df], ignore_index=True)
    kw = dict(y="y", treat="d", time="t", covariates=["x"], est_method="ipw_cells")
    assert sp.drdid(twice, cluster="row", **kw).se == pytest.approx(
        sp.drdid(df, **kw).se, rel=1e-8
    )


@pytest.mark.parametrize("est", ["dr", "ipw", "reg"])
def test_panel_clustered_on_the_unit_is_the_default(est):
    df = _panel()
    kw = dict(y="y", treat="d", time="t", covariates=["x"], id="i", est_method=est)
    assert sp.drdid(df, cluster="i", **kw).se == pytest.approx(
        sp.drdid(df, **kw).se, rel=1e-12
    )


def test_panel_twfe_clusters_both_periods_of_a_unit():
    """Clustered on the unit, the stacked TWFE SE is that of the differences.

    Without covariates the interaction is the difference in mean changes, so
    the SE is the two-sample HC0 formula on the unit changes.
    """
    df = _panel()
    fit = sp.drdid(df, "y", "d", "t", id="i", est_method="twfe", cluster="i")
    wide = df.pivot(index="i", columns="t", values="y")
    dy, d = (wide[1] - wide[0]).to_numpy(), df[df.t == 0].d.to_numpy()
    var = sum(np.var(dy[d == k]) / np.sum(d == k) for k in (0, 1))
    assert fit.se == pytest.approx(np.sqrt(var), rel=1e-10)


def test_all_carries_the_cluster():
    df = _rows()
    table = sp.drdid(
        df, "y", "d", "t", ["x"], est_method="all", cluster="g"
    ).detail.set_index("estimator")
    for label, kw in {"reg": {"est_method": "reg"}, "drimp": {}}.items():
        one = sp.drdid(df, "y", "d", "t", ["x"], cluster="g", **kw)
        assert table.loc[label, "se"] == pytest.approx(one.se, rel=1e-12)


def test_weights_equal_to_row_counts():
    """Integer weights reproduce the estimate on the duplicated rows."""
    df = _rows()
    long = df.loc[df.index.repeat(df["w"].astype(int))]
    kw = dict(y="y", treat="d", time="t", covariates=["x"], est_method="ipw_cells")
    assert sp.drdid(df, weights="w", **kw).estimate == pytest.approx(
        sp.drdid(long, **kw).estimate, rel=1e-9
    )


def test_cells_handle_changing_composition():
    """True effect 1; covariates shift across all four cells.

    The single-model weighting mixes the two periods and is off by about
    0.27 here, the three-cell version is centred (2000-draw simulation:
    mean 1.000, MC error .005). One large sample shows the same.
    """
    df = _rows(seed=2, n=60_000, shift=1.0)
    args = (df.y, df.t, df.d, df[["x"]].to_numpy())
    cells = ipw_cells_rc(*args)
    assert abs(cells.att - 1.0) < 4 * cells.se
    assert std_ipw_did_rc(*args).att - 1.0 > 0.15


def test_analytic_se_matches_the_sampling_spread():
    draws = []
    for seed in range(300):
        df = _rows(seed=seed, n=500, shift=1.0)
        draws.append(ipw_cells_rc(df.y, df.t, df.d, df[["x"]].to_numpy())[:2])
    att, se = np.array(draws).T
    # 300 draws: the SD has a relative Monte Carlo error of about 4%.
    assert se.mean() / att.std(ddof=1) == pytest.approx(1.0, abs=0.13)


def test_trimming_is_reported():
    df = _rows(shift=3.0)
    fit = sp.drdid(df, "y", "d", "t", ["x"], est_method="ipw_cells", trim_level=0.8)
    assert sum(fit.model_info["n_trimmed"].values()) > 0
    assert fit.model_info["drdid_reference"] == "causalweight::didweight"


def test_summary_of_a_clustered_fit_prints():
    """The few-cluster report is for regressions and leaves this result alone."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        text = str(sp.drdid(_rows(), "y", "d", "t", ["x"], cluster="g").summary())
    assert "ATT" in text


def test_refusals():
    df, pan = _rows(), _panel()
    with pytest.raises(MethodIncompatibility, match="takes no id"):
        sp.drdid(pan, "y", "d", "t", ["x"], id="i", est_method="ipw_cells")
    bad = df.assign(g=df.g.where(df.g > 0))
    with pytest.raises(MethodIncompatibility, match="missing value"):
        sp.drdid(bad, "y", "d", "t", cluster="g")
    with pytest.raises(DataInsufficient, match="single cluster"):
        sp.drdid(df.assign(g=1), "y", "d", "t", cluster="g")
    with pytest.raises(MethodIncompatibility, match="changes within"):
        sp.drdid(
            pan.assign(g=np.arange(len(pan)) % 7), "y", "d", "t", id="i", cluster="g"
        )
    with pytest.raises(DataInsufficient, match="drops every row"):
        sp.drdid(df, "y", "d", "t", ["x"], est_method="ipw_cells", trim_level=0.01)


def test_redundant_covariate_is_omitted_with_a_note():
    df = _rows()
    with pytest.warns(UserWarning, match="omitted because of collinearity"):
        both = sp.drdid(
            df.assign(x2=2 * df.x), "y", "d", "t", ["x", "x2"], est_method="ipw_cells"
        )
    one = sp.drdid(df, "y", "d", "t", ["x"], est_method="ipw_cells")
    assert both.estimate == pytest.approx(one.estimate, rel=1e-9)
    assert both.se == pytest.approx(one.se, rel=1e-9)
