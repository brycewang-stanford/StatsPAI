"""Power, multiple imputation, surrogate indices and annuities on the side of
R or Stata they had not been compared with.

Generators: ``_generate_side_s1_other_R.R`` and ``_generate_side_s1_other.do``.
"""

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.imputation.mice import _rubins_rules

from ._side_s1_util import FIX, close, load

S = load("side_s1_other_Stata.json")
R = load("side_s1_other_R.json")


# ---- power -------------------------------------------------------------------


def test_power_cluster_rct_matches_power_twomeans_cluster():
    for k, m, d, rho, a, sd, ref in S["cluster"]:
        r = sp.power_cluster_rct(k, m, d, rho, alpha=a, sigma=sd)
        close(r.power, ref)


def test_power_logrank_matches_power_logrank_schoenfeld():
    r = sp.power_logrank(200, 0.6, S["lr_e1"], strict=False)
    close(r.power, S["lr_p1"])
    r = sp.power_logrank(
        300, 0.7, S["lr_e2"], ratio=2, alpha=0.025, alternative="one-sided"
    )
    close(r.power, S["lr_p2"])
    r = sp.power_logrank(
        None, 0.6, S["lr_e3"], ratio=2, alternative="one-sided", power_target=0.8
    )
    assert r.n == math.ceil(S["lr_n3"])
    assert r.params["n_events"] == math.ceil(S["lr_ev3"])


def test_power_logrank_strict_adds_the_wrong_direction():
    """Stata's own ``power twomeans`` counts it, here 2.8e-6."""
    e = S["lr_e1"]
    drift = abs(math.log(0.6)) * math.sqrt(200 * e / 4)
    far = stats.norm.cdf(-stats.norm.ppf(0.975) - drift)
    both, one = (sp.power_logrank(200, 0.6, e, strict=k).power for k in (True, False))
    close(both - one, far)
    assert sp.power_logrank(200, 0.6, e).power == both
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="strict"):
        sp.power_logrank(200, 0.6, e, strict="no")


def test_power_onecorrelation_matches_pwrss():
    for c in R["onecor"]:
        r = sp.power_onecorrelation(
            n=c["n"],
            effect_size=c["r"],
            r0=c["r0"],
            alpha=c["alpha"],
            alternative="two-sided" if c["sides"] == 2 else "greater",
        )
        close(r.power, c["power"])


def test_power_onecorrelation_sample_size_and_pwr_approximation():
    """pwrss solves for n without the far tail of the two-sided test; pwr adds
    r/(2(n-1)) to Fisher's z and takes its critical value from Student's t."""
    q = stats.norm.ppf(0.975)
    one_tail = 3 + ((q + stats.norm.ppf(0.8)) / math.atanh(0.3)) ** 2
    close(one_tail, R["onecor_n"])
    r = sp.power_onecorrelation(effect_size=0.3, power=0.8)
    assert r.n == math.ceil(R["onecor_n"])
    n = 50
    t = stats.t.ppf(0.975, n - 2)
    crit = math.atanh(t / math.sqrt(t * t + n - 2))
    z = math.atanh(0.3) + 0.3 / (2 * (n - 1))
    s = math.sqrt(n - 3)
    close(stats.norm.cdf((z - crit) * s) + stats.norm.cdf((-z - crit) * s), R["pwr_r"])


def test_power_logistic_matches_logit_on_expected_frequencies():
    b1 = sp.power_logistic(200, p0=0.2, p1=0.35, parameter=0.5)
    close(b1.power, S["logit_b1"])
    b2 = sp.power_logistic(300, p0=0.5, p1=0.65, parameter=0.7, alpha=0.01)
    close(b2.power, S["logit_b2"])
    for key, n, p0, p1 in (
        ("logit_n1", 150, 0.25, 0.35),
        ("logit_n2", 400, 0.1, 0.15),
    ):
        r = sp.power_logistic(n, p0=p0, p1=p1, family="normal", parameter=(0, 1))
        close(r.power, S[key])


def test_retrodesign_matches_stata():
    r = sp.retrodesign([0.1, 0.5, 2, 5], 3.3).table
    close(r[["power", "type_s", "type_m"]], S["retro"])
    r = sp.retrodesign([0.5, 2], 1.2, alpha=0.1).table
    close(r[["power", "type_s", "type_m"]], S["retro_a"])
    # with df() the module uses the shifted t and simulates the type M error
    r = sp.retrodesign([2, 5], 3.3, dof=20, method="shifted").table
    ref = np.array(S["retro_t"])
    close(r[["power", "type_s"]], ref[:, :2])
    np.testing.assert_allclose(r["type_m"], ref[:, 2], rtol=0.01)  # 2e6 draws


# ---- multiple imputation -------------------------------------------------------


def test_mi_test_matches_mice_d1_and_mitml():
    flong = pd.read_csv(FIX / "mi_test_flong.csv")
    for c in R["mi"]:
        ests = []
        for j in range(1, c["m"] + 1):
            rows = (flong["_mi_m"] == j) & (flong["_mi_id"] <= c["n"])
            f = sp.regress("y ~ x1 + x2 + x3", data=flong[rows])
            ests.append(
                {
                    "params": f.params.to_numpy(),
                    "var_cov": np.asarray(f.data_info["var_cov"]),
                    "df_resid": f.data_info["df_resid"],
                }
            )
        pooled = _rubins_rules(ests)
        pooled["var_names"] = list(f.params.index)
        for small, tag in ((True, "small"), (False, "large")):
            r = sp.mi_test(pooled, ["x2", "x3"], small=small)
            for pkg in ("d1", "mitml"):
                ref = c[f"{pkg}_{tag}"]
                close([r["F"], r["df1"], r["df2"], r["pvalue"]], list(ref.values()))


def test_mice_is_seed_equivalent_to_mi_impute_chained():
    """150 seeds a side, five normal-regression imputations after ten chained
    iterations. Same bound as in the comparison with R's mice, set there in
    advance: seed means within 0.1 pooled standard errors (TOST, 5%)."""
    py = json.loads((FIX / "mice_seed_py.json").read_text(encoding="utf-8"))
    est, se = (np.array(py["norm"][k]) for k in ("est", "se"))
    b, s = np.array(S["mice_b"]), np.array(S["mice_se"])
    assert est.shape == b.shape == (150, 4)
    d = est.mean(0) - b.mean(0)
    half = 1.65 * np.sqrt(est.var(0, ddof=1) / 150 + b.var(0, ddof=1) / 150)
    bound = 0.1 * s.mean(0)
    assert np.all(np.abs(d) + half < bound)
    np.testing.assert_allclose(se.mean(0), s.mean(0), rtol=0.05)
    np.testing.assert_allclose(est.std(0, ddof=1), b.std(0, ddof=1), rtol=0.25)
    # the stored seeds are what sp.mice returns
    data = pd.read_csv(FIX / "misc_sens_mi.csv")
    imp = sp.mice(data, m=5, max_iter=10, method="norm", seed=py["seeds"][0])
    coef = []
    for i in range(5):
        c = imp.complete(i)
        X = np.column_stack([np.ones(len(c)), c[["x1", "x2", "x3"]]])
        coef.append(np.linalg.lstsq(X, c["y"], rcond=None)[0])
    close(np.mean(coef, axis=0), est[0])


# ---- interference and surrogates --------------------------------------------------


@pytest.mark.parametrize("e", ["fraction", "count", "any"])
def test_spillover_matches_cell_regression(e):
    d = pd.read_csv(FIX / "dec20_graph2_spill.csv")
    r = sp.spillover(d, y="y", treat="d", cluster="cl", exposure_fn=e, n_bootstrap=5)
    m = r.model_info
    close(m["median_exposure"], S[f"sp_{e}_med"])
    close(m["direct_effect"], S[f"sp_{e}_direct"])
    close(m["spillover_effect"], S[f"sp_{e}_spill"])
    close([r.estimate, m["total_effect"]], [S[f"sp_{e}_total"]] * 2)


def _surrogates():
    return [pd.read_csv(FIX / f"dec20_graph2_surr_{k}.csv") for k in ("exp", "obs")]


def test_surrogate_index_matches_regress_and_delta_method():
    r = sp.surrogate_index(
        *_surrogates(),
        treatment="t",
        surrogates=["s1", "s2"],
        long_term_outcome="y",
        covariates=["x"],
    )
    close([r.estimate, r.se], [S["surr_b"], S["surr_se"]])


def test_long_term_from_short_matches_chained_regress():
    r = sp.long_term_from_short(
        *_surrogates(),
        treatment="t",
        surrogates_waves=[["s1", "s2"], ["s3"]],
        long_term_outcome="y",
        covariates=["x"],
        n_boot=50,
        random_state=0,
    )
    close(r.estimate, S["wave_b"])


def test_proximal_surrogate_index_matches_ivregress():
    r = sp.proximal_surrogate_index(
        *_surrogates(),
        treatment="t",
        surrogates=["s1", "s2"],
        proxies=["w1", "w2", "w3"],
        long_term_outcome="y",
        covariates=["x"],
        n_boot=50,
        random_state=0,
    )
    close(r.estimate, S["prox_b"])


# ---- time value of money --------------------------------------------------------------

ANN = pd.read_csv(FIX / "side_s1_fin_ann.csv")
CASES = [
    (i, a.rate, int(a.n), a.pv, a.fv, int(a.when), int(a.per), a.pmt)
    for i, a in enumerate(ANN.itertuples())
]


def _stata(i, col):
    return S["ann"][i][["pmt", "fv", "pv", "nper", "rate", "ipmt", "ppmt"].index(col)]


def test_pmt_matches_fincal_and_ledger():
    for i, r, n, pv, fv, w, per, p in CASES:
        got = sp.pmt(r, n, pv, fv, w)
        close(got, R["ann"][i]["pmt"])
        close(got, _stata(i, "pmt"))


def test_fv_matches_fincal_and_ledger():
    for i, r, n, pv, fv, w, per, p in CASES:
        got = sp.fv(r, n, 0.9 * p, pv, w)
        close(got, R["ann"][i]["fv"])
        close(got, _stata(i, "fv"))


def test_pv_matches_fincal_and_ledger():
    for i, r, n, pv, fv, w, per, p in CASES:
        got = sp.pv(r, n, p, fv, w)
        close(got, R["ann"][i]["pv"])
        close(got, _stata(i, "pv"))


def test_nper_matches_fincal_and_ledger():
    for i, r, n, pv, fv, w, per, p in CASES:
        got = sp.nper(r, p, pv, fv, w)
        close(got, R["ann"][i]["nper"])
        close(got, _stata(i, "nper"))


def test_interest_rate_matches_jrvfinance_and_ledger():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a second, negative rate
        for i, r, n, pv, fv, w, per, p in CASES:
            close(sp.interest_rate(n, p, pv, fv, w), _stata(i, "rate"))
            level = sp.pv(r, n, -1.0, 0.0, w)
            close(sp.interest_rate(n, -1.0, level, 0.0, w), R["ann"][i]["rate_jrv"])


def test_ipmt_ppmt_match_jrvfinance_fincal_and_ledger():
    for i, r, n, pv, fv, w, per, p in CASES:
        a, b = sp.ipmt(r, per, n, pv, fv, w), sp.ppmt(r, per, n, pv, fv, w)
        close([a, b], [_stata(i, "ipmt"), _stata(i, "ppmt")])
        if (per, w) != (1, 1):  # a payment at time zero carries no interest
            close(a, R["ann"][i]["ipmt"])
        if w == 0:
            part = [-f(r, per, n, pv, 0, w) for f in (sp.ipmt, sp.ppmt)]
            close(part, [R["ann"][i]["interest0"], R["ann"][i]["principal0"]])


@pytest.mark.parametrize("when", [0, 1])
def test_schedule_of_an_annuity_due_does_not_close_in_jrvfinance(when):
    """The principal parts of a loan must add up to the loan.

    With payments at the start of the period jrvFinance charges the first
    payment, made the day the loan is granted, a full period of interest, so
    its schedule repays 943.71 of 1000 and ends with a balance of 9.38. The
    instalment itself agrees.
    """
    jrv = pd.DataFrame(R["schedule"][when])
    per = np.arange(1, 7)
    interest = np.array([-sp.ipmt(0.05, k, 6, 1000, 0, when) for k in per])
    principal = np.array([-sp.ppmt(0.05, k, 6, 1000, 0, when) for k in per])
    close(interest + principal, jrv["interest.part"] + jrv["principal.part"])
    close(principal.sum(), 1000.0)
    if when == 0:
        close(interest, jrv["interest.part"])
        close(jrv["principal.part"].sum(), 1000.0)
    else:
        assert interest[0] == 0
        close(jrv["interest.part"][0], 50.0)
        close(jrv["principal.part"].sum(), 943.7092948658)
        close(jrv["closing.principal"][5], 9.3817842086)


FLOWS = pd.read_csv(FIX / "side_s1_fin_flows.csv")


def _flows():
    return [g.cf.tolist() for _, g in FLOWS.groupby("id")]


def test_npv_matches_jrvfinance_fincal_and_stata():
    for i, f in enumerate(_flows()):
        got = sp.npv(0.06, f)
        close(got, R["npv"][i]["jrv"])
        close(got, R["npv"][i]["fincal"])
        close(got, S["irr"][i][0])


def test_irr_matches_jrvfinance_and_stata():
    module = 0
    for i, f in enumerate(_flows()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # several rates
            got = sp.irr(f)
        jrv = R["irr"][i]["jrv"]
        if jrv is None:
            assert np.isnan(got) and S["irr"][i][1] is None
            continue
        close(got, jrv)
        close(got, S["irr"][i][1])
        if S["irr"][i][2] is not None:
            # the SSC module steps up in 1e-5 to the first rate with NPV < 0
            module += 1
            assert -1e-12 < S["irr"][i][2] - got < 1.0001e-5
    assert module > 5
