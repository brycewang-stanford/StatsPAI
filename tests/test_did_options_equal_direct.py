"""DiD entry points that pass an option on: the same numbers as the function
that implements it.

``sp.did``, ``sp.distributional_did``, ``sp.functional_form_test``,
``sp.sensitivity_rr`` and ``sp.harvest_did`` hand their options to
estimators that ``tests/reference_parity`` compares with R and Stata. These
tests carry those comparisons over: same estimate, same standard error.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
DATA = Path(__file__).parent / "reference_parity/_fixtures/option_values_did.csv"


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(DATA)


def _same(a, b, rel=1e-12):
    for name in ("estimate", "se"):
        u = np.asarray(getattr(a, name), dtype=float)
        v = np.asarray(getattr(b, name), dtype=float)
        assert np.isfinite(u).all()
        np.testing.assert_allclose(u, v, rtol=rel, atol=0)


CS = dict(y="y", g="g", t="t", i="id")
DID = dict(y="y", treat="g", time="t", id="id")


@pytest.mark.parametrize("estimator", ["dr", "drimp", "ipw", "stdipw", "reg"])
@pytest.mark.parametrize("control_group", ["nevertreated", "notyettreated"])
def test_did_callaway_santanna(panel, estimator, control_group):
    options = dict(estimator=estimator, control_group=control_group)
    _same(
        sp.did(panel, method="callaway_santanna", covariates=["xc"], **DID, **options),
        sp.callaway_santanna(panel, x=["xc"], **CS, **options),
    )


@pytest.mark.parametrize("route", ["staggered_rollout", "staggered_cs", "staggered_sa"])
def test_did_random_timing_methods(panel, route):
    # these need a balanced panel with adoption timing as the design
    n = panel.groupby("id")["t"].transform("size")
    d = panel[n == n.max()]
    _same(
        sp.did(d, method=route, **DID),
        getattr(sp, route)(d, y="y", g="g", t="t", i="id"),
    )


def test_did_sdid_jackknife(panel):
    n = panel.groupby("id")["t"].transform("size")
    d = panel[(n == n.max()) & panel.g.isin([0, panel.g[panel.g > 0].max()])]
    ids = np.r_[d[d.g == 0].id.unique()[:20], d[d.g > 0].id.unique()[:6]]
    d = d[d.id.isin(ids)]
    first = d.g.max()
    d = d.assign(d=((d.g > 0) & (d.t >= first)).astype(int))
    through = sp.did(d, method="sdid", se_method="jackknife", **DID)
    direct = sp.sdid(
        d,
        y="y",
        unit="id",
        time="t",
        treat_unit=sorted(d[d.g > 0].id.unique()),
        treat_time=first,
        se_method="jackknife",
    )
    _same(through, direct)
    named = sp.did(
        d,
        method="sdid",
        se_method="jackknife",
        treat_unit=sorted(d[d.g > 0].id.unique()),
        treat_time=first,
        **DID,
    )
    _same(named, direct)


@pytest.fixture(scope="module")
def two_by_two(panel):
    d = panel[panel.g.isin([0, panel.g[panel.g > 0].min()])].copy()
    d["treated"] = (d.g > 0).astype(int)
    d["post"] = (d.t >= d.g.max()).astype(int)
    d["dd"] = d.treated * d.post
    d["few"] = d.state % 7
    return d


@pytest.mark.parametrize("robust", [True, False])
def test_did_2x2_robust(two_by_two, robust):
    where = dict(y="y", treat="treated", time="post")
    through = sp.did(two_by_two, method="2x2", robust=robust, **where)
    _same(through, sp.did_2x2(two_by_two, robust=robust, **where))
    fit = sp.regress(
        "y ~ treated + post + dd",
        two_by_two,
        vce="robust" if robust else "nonrobust",
    )
    assert through.estimate == pytest.approx(fit.params["dd"], rel=1e-9)
    assert through.se == pytest.approx(fit.std_errors["dd"], rel=1e-9)


@pytest.mark.parametrize("weight_type", ["rademacher", "mammen", "webb"])
def test_did_wild_weight_types_reach_the_bootstrap(two_by_two, weight_type):
    # Rademacher signs of 7 clusters are enumerated; the other two are drawn
    options = dict(
        cluster="few",
        vce="wild",
        wild_weight_type=weight_type,
        wild_reps=199,
        seed=11,
    )
    where = dict(y="y", treat="treated", time="post")
    through = sp.did(two_by_two, method="2x2", **where, **options)
    direct = sp.did_2x2(two_by_two, **where, **options)
    _same(through, direct)
    assert through.pvalue == direct.pvalue
    boot = sp.wild_cluster_bootstrap(
        two_by_two,
        y="y",
        x=["treated", "post", "dd"],
        cluster="few",
        test_var="dd",
        n_boot=199,
        weight_type=weight_type,
        seed=11,
    )
    assert through.pvalue == pytest.approx(boot["p_boot"], abs=1e-12)


@pytest.mark.parametrize(
    "estimator", ["dr", "drimp", "ipw", "stdipw", "ipw_abadie", "reg"]
)
@pytest.mark.parametrize("control_group", ["nevertreated", "notyettreated"])
def test_distributional_did_is_cs_on_the_bin_indicator(panel, estimator, control_group):
    cuts = [-1.0, 0.0, 1.0]
    options = dict(estimator=estimator, control_group=control_group, x=["xc"])
    out = sp.distributional_did(panel, binpoints=cuts, **CS, **options).table
    checked = 0
    for row in out.itertuples():
        if not row.used:
            continue
        d = panel.assign(
            y=((panel.y > row.bin_lower) & (panel.y <= row.bin_upper)).astype(float)
        )
        cs = sp.callaway_santanna(d, **CS, **options)
        group = sp.aggte(cs, type="group", bstrap=False, cband=False)
        assert row.estimate == pytest.approx(group.estimate, rel=1e-9)
        assert row.se == pytest.approx(group.se, rel=1e-9)
        checked += 1
    assert checked >= 3


@pytest.mark.parametrize("estimator", ["dr", "drimp", "ipw", "stdipw", "reg"])
def test_functional_form_is_cs_on_the_untreated_indicator(panel, estimator):
    # the treated cells' indicators are set to zero, so the ATT is minus the
    # change the design implies for the untreated distribution
    options = dict(estimator=estimator, control_group="notyettreated", x=["xc"])
    out = sp.functional_form_test(
        panel, binpoints=[-1.0, 0.0, 1.0], n_sims=200, **CS, **options
    ).table
    untreated = (panel.g == 0) | (panel.t < panel.g)
    checked = 0
    for row in out.itertuples():
        if not row.used:
            continue
        inside = (panel.y > row.bin_lower) & (panel.y <= row.bin_upper)
        d = panel.assign(y=(inside & untreated).astype(float))
        cs = sp.callaway_santanna(d, **CS, **options)
        group = sp.aggte(cs, type="group", bstrap=False, cband=False)
        assert row.implied_density == pytest.approx(-group.estimate, rel=1e-9)
        assert row.se == pytest.approx(group.se, rel=1e-9)
        checked += 1
    assert checked >= 3


@pytest.mark.parametrize("alias", ["bjs", "borusyak_jaravel_spiess"])
def test_bjs_names_are_did_imputation(alias):
    assert getattr(sp, alias) is sp.did_imputation


def test_etwfe_binomial_is_logit(panel):
    where = dict(y="yb", group="id", time="t", first_treat="g")
    _same(
        sp.etwfe(panel, family="binomial", **where),
        sp.etwfe(panel, family="logit", **where),
    )


@pytest.mark.parametrize("weighting", ["precision", "equal", "n_treated"])
def test_harvest_did_never_value(panel, weighting):
    where = dict(unit="id", time="t", outcome="y", cohort="g", weighting=weighting)
    base = sp.harvest_did(panel, **where)
    coded = panel.assign(g=panel.g.replace(0, 9999))
    _same(sp.harvest_did(coded, never_value=9999, **where), base)


def test_spillover_distances_are_the_coordinates(panel):
    rng = np.random.default_rng(5)
    ids = np.sort(panel.id.unique())
    place = pd.DataFrame(rng.uniform(0, 30, (len(ids), 2)), columns=["u", "v"])
    d = panel.merge(place.assign(id=ids), on="id")
    n = d.groupby("id")["t"].transform("size")
    d = d[n == n.max()]
    kept = place[np.isin(ids, d.id.unique())].to_numpy()
    dist = np.sqrt(((kept[:, None] - kept[None]) ** 2).sum(-1))
    where = dict(y="y", unit="id", time="t", cohort="g", ring_edges=(0.0, 0.3, 0.6))
    a = sp.spillover_did(d, coords=["u", "v"], **where)
    b = sp.spillover_did(d, distances=dist, **where)
    assert (a.direct, a.direct_se) == (b.direct, b.direct_se)
    assert a.direct_se > 0
    c = sp.spillover_did(
        d.assign(g=d.g.replace(0, -5)), distances=dist, never_value=-5, **where
    )
    assert (c.direct, c.direct_se) == (a.direct, a.direct_se)


@pytest.mark.parametrize(
    "method,cs_method",
    [
        ("relative_magnitude", "C-LF"),
        ("relative_magnitude", "Conditional"),
        ("smoothness", "FLCI"),
        ("smoothness", "C-F"),
        ("smoothness_relative_magnitude", "C-LF"),
    ],
)
def test_sensitivity_rr_is_honest_did(panel, method, cs_method):
    cs = sp.callaway_santanna(panel, base_period="universal", **CS)
    es = sp.aggte(cs, type="dynamic", bstrap=False, cband=False, min_e=-3, max_e=2)
    grid = [0.0, 0.5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rr = sp.sensitivity_rr(
            es, Mbar=grid, method=method, honestdid_method=cs_method, e=0
        )
        hd = sp.honest_did(es, m_grid=grid, method=method, honestdid_method=cs_method)
    table = getattr(rr, "table", None)
    table = rr.results if table is None else table
    np.testing.assert_allclose(
        table[["ci_lower", "ci_upper"]].to_numpy(float),
        hd[["ci_lower", "ci_upper"]].to_numpy(float),
        rtol=1e-9,
    )
