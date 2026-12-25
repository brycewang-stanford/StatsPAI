"""Decomposition and inequality functions against their second program.

Stata (``_generate_side_s1_decomp.do``): ineqdeco, inequal7, divcat,
rdecompose, rif (oaxaca_rif, rifhdreg). R (``_generate_side_s1_decomp_R.R``):
Counterfactual, regmedint, GiniDecompLY, dineq, lm().
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._side_s1_util import FIX, close, load

ST = load("side_s1_decomp_Stata.json")
R = load("side_s1_decomp_R.json")
CPS_X = ["education", "experience", "tenure"]
QTE_X = ["educ", "exper", "tenure"]


@pytest.fixture(scope="module")
def inc():
    d = pd.read_csv(FIX / "decomp_stata.csv")
    d["cell"] = 1 + d.female + 2 * d.married
    return d


# ---- inequality ------------------------------------------------------------


@pytest.mark.parametrize("w", ["none", "tenure"])
def test_inequality_index_matches_ineqdeco_and_inequal7(inc, w):
    wt = None if w == "none" else inc.tenure.to_numpy()

    def index(*a, **k):
        return sp.inequality_index(inc.wage.to_numpy(), *a, weights=wt, **k)

    s = {
        k: ST[f"ineqdeco_{w}_{k}"] for k in "ge0 ge1 ge2 gem1 gini a1 a2 ahalf".split()
    }
    t = {k: ST[f"inequal7_{w}_{k}"] for k in "mld theil ge2 ge_1 gini cov".split()}
    close(index("theil_l"), s["ge0"])
    close(index("theil_t"), s["ge1"])
    close(index("ge2"), s["ge2"])
    close(index(alpha=-1.0), s["gem1"])
    close(index("gini", gini="population"), s["gini"])
    for eps, key in ((0.5, "ahalf"), (1.0, "a1"), (2.0, "a2")):
        close(index("atkinson", eps=eps), s[key])
    close(index("mld"), t["mld"])
    close(index("theil_t"), t["theil"])
    close(index(alpha=-1.0), t["ge_1"])
    close(index("gini", gini="population"), t["gini"])
    if w == "none":  # inequal7's variance has divisor n - 1
        close(index("cv2") * len(inc) / (len(inc) - 1), t["cov"] ** 2 / 2)


@pytest.mark.parametrize("w", ["none", "tenure"])
def test_subgroup_decompose_matches_ineqdeco_beyond_theil(inc, w):
    kw = dict(y="wage", by="cell", weights=None if w == "none" else "tenure")
    for args, key in [
        (dict(alpha=-1.0), "gem1"),
        (dict(index="theil_l"), "ge0"),
        (dict(index="theil_t"), "ge1"),
        (dict(index="ge2"), "ge2"),
        (dict(index="atkinson", eps=0.5), "ahalf"),
        (dict(index="atkinson", eps=1.0), "a1"),
        (dict(index="atkinson", eps=2.0), "a2"),
    ]:
        r = sp.subgroup_decompose(inc, **kw, **args)
        close(r.total, ST[f"ineqdeco_{w}_{key}"])
        close(r.within, ST[f"ineqdeco_{w}_within_{key}"])
        close(r.between, ST[f"ineqdeco_{w}_between_{key}"])


@pytest.mark.parametrize("w", ["none", "tenure"])
@pytest.mark.parametrize("by", ["female", "cell"])
def test_subgroup_decompose_matches_dineq(inc, by, w):
    kw = dict(y="wage", by=by, weights=None if w == "none" else "tenure")
    ref = R[f"mld_{by}_{w}"]
    r = sp.subgroup_decompose(inc, index="theil_l", **kw)
    close([r.total, r.within, r.between], ref["parts"])
    close(r.per_group["theil_l_group"], ref["groups"])
    close(r.per_group["contribution"], ref["contribution"])
    ref = R[f"gini_{by}_{w}"]
    r = sp.subgroup_decompose(inc, index="gini", gini="population", **kw)
    close([r.total, r.within, r.between, r.overlap], ref["parts"])
    close(r.per_group["gini_group"], ref["groups"])
    close(r.per_group["contribution"], ref["contribution"])


@pytest.mark.parametrize("w, key", [(None, "source"), ("tenure", "source_w")])
def test_source_decompose_matches_ginidecomply(inc, w, key):
    ref = R[key]
    r = sp.source_decompose(
        inc, ["wage", "capital", "transfer"], weights=w, gini="population"
    )
    s = r.sources.set_index("source").loc[ref["source"]]
    close(s["share"], ref["share"])
    close(s["gini_k"], ref["gini"])
    close(s["gini_corr"], ref["corr"])
    close(s["contribution"], ref["abs"])
    close(s["pct_of_gini"] / 100, ref["rel"])
    close(r.total_gini, sum(ref["abs"]))


@pytest.mark.parametrize("index", ["theil_t", "theil_l", "gini"])
def test_shapley_inequality_matches_lm_and_dineq(index):
    d = pd.read_csv(FIX / "dq_wage.csv")
    kw = dict(y="wage", x=QTE_X)
    r = sp.shapley_inequality(
        d, index=index, gini="population" if index == "gini" else "corrected", **kw
    )
    ref = np.array(R["shapley"][index])
    close(r.shapley.set_index("variable").loc[QTE_X, "contribution"], ref)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="gini"):
        sp.shapley_inequality(d, index=index, gini="biased", **kw)


def test_diversity_index_matches_divcat():
    d = pd.read_csv(FIX / "nonpar1_species.csv")
    kw = dict(species="species", count="count", by="site")
    n = sum(k.startswith("divcat_GV") for k in ST)

    def ref(key):
        return np.array([ST[f"divcat_{key}_{g}"] for g in range(1, n + 1)])

    def ours(index, **k):
        return sp.diversity_index(d, index=index, **kw, **k).sort_index()

    assert n == len(ours("richness")) == 13
    close(ours("gini_simpson"), ref("GV"))
    close(ours("simpson"), 1 - ref("GV"))
    close(ours("inv_simpson"), 1 / (1 - ref("GV")))
    close(ours("hill", q=2.0), 1 / (1 - ref("GV")))
    close(ours("shannon", base=2), ref("H"))
    close(ours("shannon", base=10), ref("H10"))
    close(ours("hill", q=1.0), 2 ** ref("H"))
    nh = np.array([np.nan if v is None else v for v in ref("NH")], dtype=float)
    many = ours("richness").to_numpy() > 1  # evenness needs two species
    assert np.array_equal(many, np.isfinite(nh))
    close(ours("pielou")[many], nh[many])


# ---- rates -------------------------------------------------------------------


def test_das_gupta_matches_rdecompose():
    d = pd.read_csv(FIX / "decomp_dg6_5.csv")
    a, b = d[d["pop"] == 1968], d[d["pop"] == 1963]
    r = sp.das_gupta(a, b, ["A", "B", "C", "D"], by="agegroup")
    close(r.factor_effects["effect"], ST["dg6_5_b"][0])
    close([r.rate_b, r.rate_a], [ST["dg6_5_rate1"], ST["dg6_5_rate2"]])
    d = pd.read_csv(FIX / "decomp_dg2_1.csv")
    f = ["avg_earnings", "earner_prop"]
    r = sp.das_gupta(d[d["pop"] == "white"], d[d["pop"] == "black"], f)
    close(r.factor_effects["effect"], ST["dg2_1_b"][0])


def test_kitagawa_matches_rdecompose():
    d = pd.read_csv(FIX / "decomp_dg5_1.csv")
    d["g"] = (d["pop"] == 1970).astype(int)  # sp's gap is group 0 minus group 1
    r = sp.kitagawa_decompose(d, rate="rate", group="g", by="age_group", weights="size")
    close([r.composition_effect, r.rate_effect], ST["kitagawa_b"][0])
    close([r.rate_b, r.rate_a], [ST["kitagawa_rate1"], ST["kitagawa_rate2"]])


# ---- reweighted RIF decomposition ----------------------------------------------


def _ffl(stat, tau, g, frame=None, **kw):
    """With the default quantile convention, which is rifhdreg's."""
    d = pd.read_csv(FIX / "decomp_cps.csv") if frame is None else frame
    return sp.ffl_decompose(
        d,
        "log_wage",
        "female",
        CPS_X,
        stat=stat,
        tau=tau,
        reference=g,
        trim=0.0,
        inference="none",
        **kw,
    )


@pytest.mark.parametrize("g", [0, 1])
@pytest.mark.parametrize("stat, key", [("variance", "var"), ("gini", "gini")])
def test_ffl_matches_oaxaca_rif(stat, key, g):
    """All four terms and the detailed contributions of ``rwlogit()``."""
    b = np.array(ST[f"ffl_{key}_wgt{g}"][0])
    r = _ffl(stat, 0.5, g)
    close(r.gap, b[3])
    close(
        [r.composition, r.spec_error, r.reweight_error, r.structure],
        [b[7], b[8], b[17], b[18]],
    )


@pytest.mark.parametrize("g", [0, 1])
@pytest.mark.parametrize("q", [10, 50, 90])
def test_ffl_quantile_matches_three_rifhdreg_runs(q, g):
    """Quantiles: rifhdreg by group and on the reweighted group.

    ``oaxaca_rif`` itself carries the bandwidth of its first group over to
    the other two (next test), so the terms are put together from rifhdreg.
    """
    o = 1 - g

    def beta(key):
        return np.array(ST[f"rif_q{q}_{key}"][0])

    def mean(key):
        return np.array([ST[f"mean_{v}_{key}"] for v in CPS_X] + [1.0])

    # group o reweighted to the covariates of group g
    comp = (mean(f"c{g}") - mean(f"g{o}")) @ beta(f"g{o}")
    spec = mean(f"c{g}") @ (beta(f"c{g}") - beta(f"g{o}"))
    struct = mean(f"g{g}") @ (beta(f"g{g}") - beta(f"c{g}"))
    rew = (mean(f"g{g}") - mean(f"c{g}")) @ beta(f"c{g}")
    sign = 1 if g == 0 else -1
    r = _ffl("quantile", q / 100, g)
    close(
        [r.composition, r.spec_error, r.structure, r.reweight_error],
        sign * np.array([comp, spec, struct, rew]),
    )


@pytest.mark.parametrize("ref", [0, 1])
@pytest.mark.parametrize("q", [10, 50, 90])
def test_rif_decomposition_default_matches_rifhdreg_by_group(q, ref):
    """Explained, unexplained and total from rifhdreg in each group."""

    def beta(g):
        return np.array(ST[f"rif_q{q}_g{g}"][0])

    def mean(g):
        return np.array([ST[f"mean_{v}_g{g}"] for v in CPS_X] + [1.0])

    r = sp.rif_decomposition(
        "log_wage ~ " + " + ".join(CPS_X),
        pd.read_csv(FIX / "decomp_cps.csv"),
        "female",
        tau=q / 100,
        reference=ref,
    )
    close(
        [r.explained, r.unexplained, r.total_diff],
        [
            (mean(1) - mean(0)) @ beta(ref),
            mean(1 - ref) @ (beta(1) - beta(0)),
            mean(1) @ beta(1) - mean(0) @ beta(0),
        ],
    )


@pytest.mark.parametrize("stat", ["quantile", "iqr"])
def test_ffl_weights_given_as_shares_equal_mean_one_weights(stat):
    """Stata's bandwidth needs sum(w) > 1; shares are rescaled, and say so."""
    d = pd.read_csv(FIX / "decomp_cps.csv")
    w = 0.5 + (np.arange(len(d)) % 7) / 6
    d["mean_one"] = w / w.mean()
    d["share"] = w / w.sum()
    a = _ffl(stat, 0.5, 0, weights="mean_one", frame=d)
    with pytest.warns(UserWarning, match="rescaled to average one"):
        b = _ffl(stat, 0.5, 0, weights="share", frame=d)
    for k in ("gap", "composition", "structure", "spec_error", "reweight_error"):
        close(getattr(b, k), getattr(a, k))


@pytest.mark.parametrize("q, key", [(0.1, "q10"), (0.5, "q50")])
def test_oaxaca_rif_reuses_the_first_groups_bandwidth(q, key):
    from statspai.decomposition import _common as c

    d = pd.read_csv(FIX / "decomp_cps.csv")
    y1 = d.log_wage[d.female == 0].to_numpy()
    y2 = d.log_wage[d.female == 1].to_numpy()
    group_1, _, group_2 = ST[f"ffl_{key}_wgt0"][0][:3]
    close(
        c.influence_function(y1, "quantile", q, quantile_convention="rifhdreg").mean(),
        group_1,
    )
    # bandwidth of group 1, then the density of group 2 with it
    iqr = np.subtract(*np.percentile(y1, [75, 25], method="averaged_inverted_cdf"))
    scale = min(y1.std(ddof=1), iqr / 1.3489795003921634)
    h = 1.3643 * (4 * np.pi) ** -0.1 * scale * len(y1) ** -0.2
    q2 = np.percentile(y2, 100 * q, method="averaged_inverted_cdf")
    f2 = np.mean(np.exp(-0.5 * ((y2 - q2) / h) ** 2)) / (h * np.sqrt(2 * np.pi))
    close(q2 + (q - np.mean(y2 < q2)) / f2, group_2)


# ---- counterfactual distributions ------------------------------------------------


def _sides(res):
    """q00, q11 and the counterfactual implied by a Counterfactual run."""
    cf = np.array(res["marginal_counterfactual"])
    return (
        cf - np.array(res["composition_effect"]),
        cf + np.array(res["structral_effect"]),
        cf,
    )


_QR = [
    # reference, key, rows, regressions
    (0, "qr_female", 1000, 100),
    (1, "qr_male", 1000, 100),
    (0, "qr_female_700_100", 700, 100),
    (0, "qr_female_700_37", 700, 37),
]


def _check_counterfactual_qr(g, ref, key):
    own = ("q_a", "q_b", "q_cf") if ref == 0 else ("q_b", "q_a", "q_cf")
    for col, r in zip(own, _sides(R[key])):
        close(g[col], r)
    sign = 1 if ref == 0 else -1
    close(sign * g["composition"], -np.array(R[key]["composition_effect"]))
    close(sign * g["structure"], -np.array(R[key]["structral_effect"]))


@pytest.mark.parametrize("ref, key, n, nreg", _QR)
def test_melly_matches_counterfactual_qr(ref, key, n, nreg):
    """The same quantile regressions, pooled the same way, with the package's
    reading of a quantile; also with groups of 500 and 200 rows."""
    kw = dict(y="log_wage", group="female", x=QTE_X, tau_grid=R["quantiles"])
    kw.update(reference=ref, n_tau_qr=nreg)
    d = pd.read_csv(FIX / "dq_wage.csv").sort_values("female", kind="stable")[:n]
    g = sp.melly_decompose(d, quantile_convention="counterfactual", **kw)
    _check_counterfactual_qr(g.quantile_grid, ref, key)


@pytest.mark.parametrize("ref, key, n, nreg", _QR)
def test_machado_mata_without_draws_matches_counterfactual_qr(ref, key, n, nreg):
    """``n_sim=None`` evaluates every (tau, x) pair, as the package does."""
    kw = dict(y="log_wage", group="female", x=QTE_X, tau_grid=R["quantiles"])
    kw.update(reference=ref, n_tau_qr=nreg)
    d = pd.read_csv(FIX / "dq_wage.csv").sort_values("female", kind="stable")[:n]
    g = sp.machado_mata(d, n_sim=None, quantile_convention="counterfactual", **kw)
    _check_counterfactual_qr(g.quantile_grid, ref, key)
    # and in our own reading it is Melly's estimator
    a = sp.machado_mata(d, n_sim=None, **kw).quantile_grid
    pd.testing.assert_frame_equal(a, sp.melly_decompose(d, **kw).quantile_grid)


@pytest.mark.parametrize("ref, key", [(0, "logit_female"), (1, "logit_male")])
def test_cfm_matches_counterfactual_logit(ref, key):
    """Distribution regression at each sample's own thresholds."""
    d = pd.read_csv(FIX / "dq_wage.csv")
    res = R[key]
    q00, q11, cf = _sides(res)

    def check(thr, pairs):
        # A logit with an intercept reproduces its own group's proportions, so
        # tau can equal the fitted CDF up to round-off: accept either side.
        side = [
            sp.cfm_decompose(
                d,
                y="log_wage",
                group="female",
                x=QTE_X,
                tau_grid=np.array(R["quantiles"]) + eps,
                reference=ref,
                thresholds=thr,
                inversion="step",
            ).quantile_grid
            for eps in (-1e-7, 1e-7)
        ]
        for col, r in pairs:
            v = np.stack([g[col].to_numpy() for g in side])
            close(v[np.abs(v - r).argmin(axis=0), np.arange(len(r))], r)

    own, other = ("q_a", "q_b") if ref == 0 else ("q_b", "q_a")
    check(res["depeval"], [(own, q00), ("q_cf", cf)])
    check(res["depeval_1"], [(other, q11)])


def test_machado_mata_draws_are_centred_on_counterfactual_qr():
    """The simulated version: 30 seeds, the mean must lie within four Monte
    Carlo errors."""
    d = pd.read_csv(FIX / "dq_wage.csv")
    draws = []
    for seed in range(30):
        g = sp.machado_mata(
            d,
            y="log_wage",
            group="female",
            x=QTE_X,
            tau_grid=R["quantiles"],
            n_sim=5000,
            seed=seed,
            quantile_convention="counterfactual",
        ).quantile_grid
        draws.append(g[["q_a", "q_b", "q_cf"]].to_numpy())
    draws = np.array(draws)
    ref = np.column_stack(_sides(R["qr_female"]))
    se = draws.std(axis=0, ddof=1) / np.sqrt(len(draws))
    gap = np.abs(draws.mean(axis=0) - ref)
    assert se.max() < 0.005
    assert np.all(gap < 4 * se), (gap / se).max()


def test_quantile_convention_and_n_sim_are_checked():
    d = pd.read_csv(FIX / "dq_wage.csv")
    kw = dict(y="log_wage", group="female", x=QTE_X)
    for f in (sp.melly_decompose, sp.machado_mata):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="convention"):
            f(d, quantile_convention="hmisc", **kw)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="n_sim"):
        sp.machado_mata(d, n_sim=0, **kw)


# ---- mediation -------------------------------------------------------------------


def test_mediation_decompose_matches_regmedint():
    m = pd.read_csv(FIX / "dq_med.csv")
    r = sp.mediation_decompose(
        m, y="y", treatment="a", mediator="m", covariates=["c1", "c2"]
    )
    s = {t: i for i, t in enumerate(R["regmedint"]["terms"])}
    names = {"cde": "cde", "nde": "pnde", "nie": "tnie", "total": "te"}
    for ours, ref in names.items():
        i = s[ref]
        close(getattr(r, ours), R["regmedint"]["est"][i])
        close(r.se[ours], R["regmedint"]["se"][i])
        close(r.ci[ours], [R["regmedint"]["lo"][i], R["regmedint"]["hi"][i]])
    close(r.propn_mediated, R["regmedint"]["est"][s["pm"]])


def test_mediation_bootstrap_cde_has_its_own_standard_error():
    """The bootstrap copied the NDE's SE into the CDE's slot."""
    m = pd.read_csv(FIX / "dq_med.csv")
    kw = dict(y="y", treatment="a", mediator="m", covariates=["c1", "c2"])
    b = sp.mediation_decompose(m, inference="bootstrap", n_boot=400, seed=1, **kw)
    # resampling (A, M, X) also moves the mean of M among the unexposed, which
    # the delta method holds fixed; both land within 15% of each other
    a = sp.mediation_decompose(m, **kw)
    assert b.se["cde"] != b.se["nde"]
    assert b.se["cde"] == pytest.approx(a.se["cde"], rel=0.15)
    assert b.ci["cde"][0] < b.cde < b.ci["cde"][1]
