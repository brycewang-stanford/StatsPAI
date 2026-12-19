"""Interference, proximal, surrogate-index, dynamic-policy and transport
functions against R, on frozen fixtures.

Reference: ``_fixtures/dec20_graph2_R.json`` written by
``_fixtures/_generate_dec20_graph2_R.R`` (package versions inside the JSON)
on the files written once by ``_fixtures/_generate_dec20_graph2_data.py``.
No R at test time.

What is compared, and the conventions the numbers depend on:

* ``two_stage_interference`` vs ``experiment::CADErand`` (Imai, Jiang and
  Malani) with full compliance. Point estimates of the direct effect at
  each saturation and of the spillover on the untreated and on the treated
  agree for both weightings. The cross-saturation standard errors agree
  (both are between-group variances, one term per saturation). The
  direct-effect variance is a documented different estimator: CADErand
  reports ``(1 - J_a / J) * V_between + mean_j(s1j^2 / m_j + s0j^2 /
  (n_j - m_j)) / J`` where StatsPAI reports ``V_between`` alone; the
  identity is asserted with StatsPAI's own ``V_between``.
* ``interference_test`` vs ``ri2::conduct_ri`` with every admissible
  assignment enumerated: the statistic and the exact p-values
  (two-sided ``mean(|T_b| >= |T_obs|)``, the realised assignment
  included). The Monte Carlo branch and the ``anonymous`` /
  ``no_higher_order`` hypotheses are not covered.
* ``pci_mtp``, and the outcome-bridge stage of ``proximal_regression`` /
  ``fortified_pci`` / ``bidirectional_pci``, vs ``pci2s::p2sls.lm`` (linear
  first stage on ``1 + A + Z + X``), ``ivreg`` and ``PCL::pclfit`` (POR).
* ``select_pci_proxies`` vs ``cor`` / ``pcalg::pcorOrder`` /
  ``pcalg::gaussCItest``.
* ``surrogate_index`` (estimate and two-sample delta-method standard
  error), ``long_term_from_short`` and ``proximal_surrogate_index``
  (estimates; their standard errors are bootstrap) vs ``lm`` /
  ``sandwich::vcovHC(HC1)`` / ``ivreg``.
* ``mdp_policy_value`` with the tabular basis vs the plug-in value from
  ``markovchain::steadyStates``; ``marginal_policy_effect`` vs ``lm`` /
  ``glm`` / ``sandwich::NeweyWest``.
* ``identify_transport`` vs ``dosearch`` on 160 selection diagrams.
* ``transport_generalize`` vs the ``glm`` / ``sandwich`` numbers already
  frozen in ``misc_sens_R.json``.

Tolerance: 1e-10 relative wherever both sides evaluate closed forms on the
same bytes; looser entries say why where they occur.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "dec20_graph2_R.json").read_text(encoding="utf-8"))

TIGHT = 1e-10


def _read(name: str) -> pd.DataFrame:
    """Read a fixture CSV with Python's correctly rounded ``float``, so the
    values are the same doubles on every platform and pandas version."""
    raw = pd.read_csv(_FIX / name, dtype=str)
    out = {}
    for c in raw.columns:
        vals = raw[c].map(float).to_numpy()
        is_int = raw[c].str.fullmatch(r"-?\d+").all()
        out[c] = vals.astype(int) if is_int else vals
    return pd.DataFrame(out)


def _close(ours, ref, rtol=TIGHT, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, dtype=float),
        np.asarray(ref, dtype=float),
        rtol=rtol,
        atol=atol,
    )


# --------------------------------------------------------------------------
# Two-stage randomized design (experiment::CADErand)
# --------------------------------------------------------------------------

TS = _read("dec20_graph2_twostage.csv")


@pytest.mark.parametrize("weighting", ["group", "individual"])
def test_two_stage_interference_matches_caderand(weighting):
    ref = R["two_stage"][weighting]
    r = sp.two_stage_interference(TS, "Y", "Z", "id", "A", weighting=weighting)
    det = r.detail.set_index(["effect", "saturation"])
    _close(det.loc[("direct", 0.7), "estimate"], ref["DEY1"])
    _close(det.loc[("direct", 0.3), "estimate"], ref["DEY0"])
    _close(det.loc[("indirect", 0.7), "estimate"], ref["SEY0"])
    _close(det.loc[("indirect", 0.7), "se"], np.sqrt(ref["var.SEY0"]))
    # total = direct at the high saturation + spillover on the untreated
    _close(det.loc[("total", 0.7), "estimate"], ref["DEY1"] + ref["SEY0"])
    # spillover on the treated, from the reported means Ybar(1; a)
    means = r.model_info["means"]
    m1 = means[means["treat"].astype(str) == "1"].set_index("saturation")
    _close(m1.loc[0.7, "estimate"] - m1.loc[0.3, "estimate"], ref["SEY1"])
    _close(m1.loc[0.7, "se"] ** 2 + m1.loc[0.3, "se"] ** 2, ref["var.SEY1"])


@pytest.mark.parametrize("weighting", ["group", "individual"])
def test_two_stage_direct_variance_convention(weighting):
    """CADErand's direct-effect variance adds a within-group term and
    shrinks the between-group term by the share of groups at the other
    saturation; StatsPAI reports the between-group term alone."""
    ref = R["two_stage"][weighting]
    r = sp.two_stage_interference(TS, "Y", "Z", "id", "A", weighting=weighting)
    det = r.detail.set_index(["effect", "saturation"])
    sizes = TS.groupby("id")["Y"].transform("size")
    y = TS["Y"] * (
        sizes / TS.groupby("id").size().mean() if weighting != "group" else 1
    )
    work = TS.assign(y=y)
    n_groups = work["id"].nunique()
    for a, key in ((0.7, "var.DEY1"), (0.3, "var.DEY0")):
        sub = work[work["A"] == a]
        j_a = sub["id"].nunique()
        within = sub.groupby(["id", "Z"])["y"].agg(["var", "size"])
        term = (within["var"] / within["size"]).groupby("id").sum().mean()
        ours = det.loc[("direct", a), "se"] ** 2
        _close(ours * (1 - j_a / n_groups) + term / n_groups, ref[key])


# --------------------------------------------------------------------------
# Spillover contrasts by peer exposure (base R: ave, median, lm)
# --------------------------------------------------------------------------

SPILL = _read("dec20_graph2_spill.csv")


@pytest.mark.parametrize("exposure_fn", ["fraction", "count", "any"])
def test_spillover_contrasts_match_cell_regression(exposure_fn):
    """Leave-one-out exposure, threshold at the median of the positive
    exposures, differences in cell means. The standard errors are a cluster
    bootstrap and are not compared."""
    ref = R["spillover"][exposure_fn]
    r = sp.spillover(
        SPILL, y="y", treat="d", cluster="cl", exposure_fn=exposure_fn, n_bootstrap=20
    )
    info = r.model_info
    _close(info["median_exposure"], ref["threshold"])
    _close(info["direct_effect"], ref["direct"])
    _close(info["spillover_effect"], ref["spillover"])
    _close(info["total_effect"], ref["total"])
    _close(r.estimate, ref["total"])
    assert info["cell_sizes"] == {
        "treated_high": ref["n_t_hi"],
        "untreated_high": ref["n_u_hi"],
        "untreated_low": ref["n_u_lo"],
    }


# --------------------------------------------------------------------------
# Randomization tests on a network (ri2::conduct_ri, exact enumeration)
# --------------------------------------------------------------------------

NODES = _read("dec20_graph2_net_nodes.csv")
EDGES = _read("dec20_graph2_net_edges.csv")
ADJ = np.zeros((len(NODES), len(NODES)), dtype=int)
ADJ[EDGES["i"], EDGES["j"]] = 1
ADJ = ADJ + ADJ.T
_ALT = {"two-sided": "two-tailed", "greater": "upper", "less": "lower"}


@pytest.mark.parametrize("alternative", list(_ALT))
def test_interference_test_no_effect_matches_ri2(alternative):
    ref = R["ri"]["no_effect"]
    r = sp.interference_test(
        NODES["Y"], NODES["Z"], null="no_effect", n_perm=5000, alternative=alternative
    )
    assert r.exact and r.n_perm == ref["n_assignments"] == 3432
    _close(r.statistic, ref["statistic"])
    # A p-value is a count over 3432 assignments: 1e-12 is one part in
    # 3e8 of the smallest possible step.
    _close(r.pvalue, ref["p"][_ALT[alternative]], rtol=1e-12)


@pytest.mark.parametrize("alternative", list(_ALT))
def test_interference_test_no_spillover_matches_ri2(alternative):
    ref = R["ri"]["no_spillover"]
    r = sp.interference_test(
        NODES["Y"],
        NODES["Z"],
        ADJ,
        null="no_spillover",
        statistic="neighbor_share",
        focal=np.asarray(ref["focal0"]),
        alternative=alternative,
    )
    assert r.exact and r.n_perm == ref["n_assignments"] == 35
    _close(r.statistic, ref["statistic"])
    _close(r.pvalue, ref["p"][_ALT[alternative]], rtol=1e-12)


# --------------------------------------------------------------------------
# Proximal causal inference (pci2s::p2sls.lm, PCL::pclfit, ivreg, pcalg)
# --------------------------------------------------------------------------

PCI = _read("dec20_graph2_pci.csv")
_COV = ["x1", "x2"]


@pytest.mark.parametrize("delta", [1.0, 0.5, -2.0])
def test_pci_mtp_matches_p2sls(delta):
    """With a linear bridge the effect of shifting the treatment by delta
    is delta times the proximal 2SLS coefficient on the treatment."""
    ref = R["pci"]["continuous_2proxy"]
    r = sp.pci_mtp(
        PCI, "yc", "dc", ["z1", "z2"], ["w1", "w2"], delta, covariates=_COV, n_boot=20
    )
    _close(r.estimate, delta * ref["D"])


def test_pci_mtp_one_proxy_matches_p2sls():
    ref = R["pci"]["continuous_1proxy"]
    r = sp.pci_mtp(PCI, "yc", "dc", ["z1"], ["w1"], 1.0, covariates=_COV, n_boot=20)
    _close(r.estimate, ref["D"])


def test_pci_mtp_bootstrap_se_screen():
    """Screen, not parity: the bootstrap standard error (400 draws, Monte
    Carlo error about 3.5%) against p2sls.lm's sandwich in the
    just-identified one-proxy model. Bound stated in advance: 15%.

    The two-proxy model of this fixture is not used for the screen: both
    outcome proxies load on one latent factor, so their two coefficients
    are weakly identified and the bootstrap spread is 22% above the
    sandwich there (measured 2026-12-20), which is a property of the
    design, not of either implementation."""
    ref = R["pci"]["continuous_1proxy"]
    r = sp.pci_mtp(PCI, "yc", "dc", ["z1"], ["w1"], 1.0, covariates=_COV, n_boot=400)
    assert abs(r.se / ref["D_se"] - 1) < 0.15


def test_proximal_regression_bridge_matches_p2sls_and_pcl():
    ref = R["pci"]["binary_1proxy"]
    r = sp.proximal_regression(PCI, "y", "d", "z1", "w1", covariates=_COV)
    for k, v in ref["est"].items():
        _close(r.bridge_coefs[k], v)
    _close(r.bridge_coefs["D"], ref["ivreg_D"])
    # PCL solves the bridge moment numerically: it agrees with the closed
    # form of pci2s / ivreg to 8e-8 only.
    _close(r.bridge_coefs["D"], ref["pcl_por"], rtol=1e-6)


def test_fortified_pci_is_the_mean_of_p2sls_and_ols():
    """The implemented estimate is the equal-weight mean of the proximal
    2SLS coefficient and the OLS coefficient of Y on (D, Z, X)."""
    ref = R["pci"]["binary_2proxy"]
    r = sp.fortified_pci(
        PCI, "y", "d", ["z1", "z2"], ["w1", "w2"], covariates=_COV, n_boot=20
    )
    _close(r.estimate, 0.5 * ref["D"] + 0.5 * ref["ols_D"])


def test_bidirectional_pci_bridge_half_matches_p2sls():
    """The implemented estimate is the equal-weight mean of the proximal
    2SLS coefficient and an inverse-probability-weighted contrast with a
    ridge-penalised logit of D on (Z, X) (scikit-learn defaults, clipped to
    [0.02, 0.98]). Removing the second half leaves p2sls.lm's coefficient;
    the logit is solved by L-BFGS, hence 1e-8."""
    from sklearn.linear_model import LogisticRegression

    ref = R["pci"]["binary_2proxy"]
    r = sp.bidirectional_pci(
        PCI, "y", "d", ["z1", "z2"], ["w1", "w2"], covariates=_COV, n_boot=20
    )
    zx = PCI[["z1", "z2"] + _COV].to_numpy()
    d, y = PCI["d"].to_numpy(float), PCI["y"].to_numpy()
    ps = LogisticRegression(max_iter=1000).fit(zx, d).predict_proba(zx)[:, 1]
    ps = np.clip(ps, 0.02, 0.98)
    ipw = np.mean(d * y / ps) - np.mean((1 - d) * y / (1 - ps))
    _close(2 * r.estimate - ipw, ref["D"], rtol=1e-8)


def test_select_pci_proxies_matches_pcalg():
    cand = ["z1", "z2", "w1", "w2"]
    r = sp.select_pci_proxies(PCI, "y", "d", cand, covariates=_COV)
    z = r.z_candidates.set_index("name")
    w = r.w_candidates.set_index("name")
    for c in cand:
        ref = R["proxy"][c]
        _close(z.loc[c, "score_z"], abs(ref["rho_d"]) - abs(ref["partial_zy"]))
        _close(w.loc[c, "score_w"], abs(ref["rho_y"]) - abs(ref["partial_wd"]))
        # Fisher z p-values down to 1e-53: relative agreement of the tail
        # probability amplifies the 1e-15 error of the correlation.
        _close(z.loc[c, "p_indep"], ref["p_indep"], rtol=1e-9)
        _close(w.loc[c, "p_indep"], ref["p_indep"], rtol=1e-9)
    assert list(z.index) == sorted(cand, key=lambda c: -z.loc[c, "score_z"])


# --------------------------------------------------------------------------
# Surrogate index (lm, sandwich::vcovHC, ivreg)
# --------------------------------------------------------------------------

EXP = _read("dec20_graph2_surr_exp.csv")
OBS = _read("dec20_graph2_surr_obs.csv")


def test_surrogate_index_estimate_and_delta_se():
    ref = R["surrogate"]["index"]
    r = sp.surrogate_index(
        EXP,
        OBS,
        treatment="t",
        surrogates=["s1", "s2"],
        long_term_outcome="y",
        covariates=["x"],
    )
    _close(r.estimate, ref["estimate"])
    _close(r.se, ref["se"])
    assert r.model_info["inference"] == "delta_method"


def test_surrogate_index_custom_model_se_is_experimental_only():
    """A user-supplied model has no analytic first-stage variance: the
    standard error holds the fitted index fixed and says so."""
    from sklearn.linear_model import LinearRegression

    ref = R["surrogate"]["index"]
    with pytest.warns(sp.AssumptionWarning, match="holds the fitted index fixed"):
        r = sp.surrogate_index(
            EXP,
            OBS,
            treatment="t",
            surrogates=["s1", "s2"],
            long_term_outcome="y",
            covariates=["x"],
            model=LinearRegression(),
        )
    _close(r.estimate, ref["estimate"])
    _close(r.se, ref["se_experimental_only"])
    assert r.model_info["inference"] == "experimental_sample_only"


def test_surrogate_index_se_tracks_sampling_sd_when_first_stage_dominates():
    """Known truth: a small observational sample and a large surrogate
    contrast, so nearly all the sampling error comes from the slope fitted
    on the observational sample. Over 200 draws the mean reported standard
    error must match the standard deviation of the estimate (Monte Carlo
    error of that ratio is about 5%; bound 20%). The formula used until
    1.60.0 gave a ratio of 0.03 here."""
    est, se = [], []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        t = (rng.random(2000) < 0.5).astype(int)
        s = 3.0 * t + 0.3 * rng.normal(size=2000)
        so = 1.5 + 0.3 * rng.normal(size=150)
        yo = so + 3.0 * rng.normal(size=150)
        r = sp.surrogate_index(
            pd.DataFrame({"t": t, "s": s}),
            pd.DataFrame({"s": so, "y": yo}),
            treatment="t",
            surrogates=["s"],
            long_term_outcome="y",
        )
        est.append(r.estimate)
        se.append(r.se)
    assert abs(np.mean(se) / np.std(est, ddof=1) - 1) < 0.20


def test_long_term_from_short_matches_chained_lm():
    r = sp.long_term_from_short(
        EXP,
        OBS,
        treatment="t",
        surrogates_waves=[["s1", "s2"], ["s3"]],
        long_term_outcome="y",
        covariates=["x"],
        n_boot=50,
        random_state=0,
    )
    _close(r.estimate, R["surrogate"]["two_wave"]["estimate"])


def test_proximal_surrogate_index_matches_ivreg():
    r = sp.proximal_surrogate_index(
        EXP,
        OBS,
        treatment="t",
        surrogates=["s1", "s2"],
        proxies=["w1", "w2", "w3"],
        long_term_outcome="y",
        covariates=["x"],
        n_boot=50,
        random_state=0,
    )
    # two least-squares stages against ivreg's QR: 1e-9
    _close(r.estimate, R["surrogate"]["proximal"]["estimate"], rtol=1e-9)


# --------------------------------------------------------------------------
# Dynamic systems (markovchain::steadyStates, sandwich::NeweyWest)
# --------------------------------------------------------------------------

MDP = _read("dec20_graph2_mdp.csv")
MDP["pt"] = np.where(MDP["a"] == 1, MDP["p"], 1 - MDP["p"])


def test_mdp_policy_value_tabular_equals_plug_in_value():
    """With one indicator per state the doubly robust value is the
    stationary distribution of the weighted empirical transition matrix
    times the weighted mean reward per state. The standard error has no
    reference and is not compared."""
    ref = R["mdp"]["value"]
    kw = dict(propensity="pt")
    v1 = sp.mdp_policy_value(MDP, "y", "a", ["x"], 1, **kw)
    v0 = sp.mdp_policy_value(MDP, "y", "a", ["x"], 0, **kw)
    vt = sp.mdp_policy_value(
        MDP, "y", "a", ["x"], lambda s: (s["x"] >= 1).astype(int).to_numpy(), **kw
    )
    _close(v1.value, ref["always1"])
    _close(v0.value, ref["always0"])
    _close(vt.value, ref["threshold"])
    diff = sp.mdp_policy_value(MDP, "y", "a", ["x"], 1, baseline=0, **kw)
    _close(diff.value, ref["always1"] - ref["always0"])


@pytest.mark.parametrize("which", ["known", "logit"])
def test_marginal_policy_effect_matches_lm_and_newey_west(which):
    ref = R["mdp"]["marginal"][which]
    r = sp.marginal_policy_effect(
        MDP,
        "y",
        "a",
        ["x"],
        horizon=3,
        propensity="p" if which == "known" else None,
    )
    # the logit is a Newton iteration stopped at a step of 1e-10
    tol = TIGHT if which == "known" else 1e-8
    _close(r.estimate, ref["estimate"], rtol=tol)
    _close(r.se, ref["se"], rtol=tol)
    _close(r.per_treatment, ref["per_treatment"], rtol=tol)


# --------------------------------------------------------------------------
# Transportability (dosearch; glm + sandwich)
# --------------------------------------------------------------------------

DIAGRAMS = json.loads((_FIX / "dec20_graph2_seldiag.json").read_text(encoding="utf-8"))


def test_identify_transport_agrees_with_dosearch_on_every_diagram():
    """Every DAG on W, X, M, Y in which X reaches Y, with a selection node
    into one variable (160 diagrams). dosearch is given the data design of
    ``sp.identify_transport``: an experiment on X in the source and the
    non-descendants of X in the target. The two agree on which effects
    transport; an empty admissible set is direct transport in dosearch, a
    non-empty one a formula weighting by a target margin."""
    ref = {t["id"]: t for t in R["transport"]}
    assert len(DIAGRAMS) == len(ref) == 160
    n_yes = 0
    for g in DIAGRAMS:
        dag = sp.dag("; ".join(f"{a} -> {b}" for a, b in g["edges"]))
        r = sp.identify_transport(dag, treatment="X", outcome="Y", selection_nodes="S")
        t = ref[g["id"]]
        assert r.transportable == t["identifiable"], g["id"]
        if not r.transportable:
            continue
        n_yes += 1
        direct = t["formula"] == "p(Y|do(X),S)"
        assert direct == (not r.admissible_set), g["id"]
        if r.admissible_set:
            # a factor p(...) with neither do() nor S: a target margin
            factors = t["formula"].replace("\\sum_", "").split("p(")[1:]
            assert any("do(" not in f and "S" not in f for f in factors), g["id"]
    assert n_yes == 104


def test_transport_generalize_matches_glm_weights_and_hc0():
    """Same numbers as ``sp.transport_weights_fn`` in
    test_misc_sens_R_parity.py: inverse-odds weights from glm, clipped at
    their 1% / 99% type-7 quantiles, WLS effect and its HC0 sandwich."""
    ref = json.loads((_FIX / "misc_sens_R.json").read_text(encoding="utf-8"))
    ref = ref["transport"]
    r = sp.transport_generalize(
        _read("misc_sens_src.csv"),
        _read("misc_sens_tgt.csv"),
        features=["x1", "x2"],
        treatment="a",
        outcome="y",
    )
    _close(r.effect_transported, ref["effect"], rtol=1e-12)
    _close(r.se_transported, ref["se_hc0"], rtol=1e-12)
    _close(r.ess, ref["ess"], rtol=1e-12)
    _close(r.effect_source, ref["source_effect"], rtol=1e-12)


def test_no_warning_filter_is_needed():
    """The fixtures load without the pandas float-precision option."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _read("dec20_graph2_net_edges.csv").dtypes.eq(int).all()
