"""Propensity-score, balance, mediation and Q-learning tools against Stata.

``_generate_side_s1_match.do`` runs imb (cem), medsens (mediation), covbal,
teffects ipw + tebalance, psweight and composed official commands.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._side_s1_util import FIX, close, load

ST = load("side_s1_match_Stata.json")
X = ["x1", "x2", "x3", "b"]
LALONDE_X = "age educ married nodegree re74 re75 black hispan".split()


@pytest.fixture(scope="module")
def bal():
    return pd.read_csv(FIX / "matching_balance_data.csv")


@pytest.fixture(scope="module")
def weights(bal):
    ps, t = np.array(ST["ps"]), bal.t.to_numpy()
    return {
        "ate": np.where(t == 1, 1 / ps, 1 / (1 - ps)),
        "att": np.where(t == 1, 1.0, ps / (1 - ps)),
        "ato": np.where(t == 1, 1 - ps, ps),
    }


# ---- balance ---------------------------------------------------------------


def test_l1_imbalance_matches_imb(bal):
    """imb's Sturges rule is ``floor(log2(n) + 1)`` = 9 bins at n = 500."""
    k = int(np.floor(np.log2(len(bal)) + 1))
    close(sp.l1_imbalance(bal, "t", X, n_bins=k), ST["imb_L1"])
    close(sp.l1_imbalance(bal, "t", ["x1", "x2"], n_bins=k), ST["imb_L1_x1x2"])
    one = [sp.l1_imbalance(bal, "t", [v], n_bins=k) for v in X]
    close(one, [row[0] for row in ST["imb_imbal"]])


TEB = [("ate", "tebalance_ate"), ("att", "tebalance_atet")]


@pytest.mark.parametrize("key, teb", TEB)
def test_balance_diagnostics_matches_covbal_and_tebalance(bal, weights, key, teb):
    def table(divisor):
        return sp.balance_diagnostics(
            bal,
            "t",
            X,
            weights=weights[key],
            ps=np.array(ST["ps"]),
            variance_divisor=divisor,
        ).table

    raw, c = np.array(ST["covbal_raw"]), np.array(ST[f"covbal_{key}"])
    e = np.array(ST[teb])
    tab = table("count")
    close(tab["mean_treat"], raw[:, 0])
    close(tab["mean_control"], raw[:, 3])
    close(tab["smd_raw"], raw[:, 6])
    close(tab["smd_raw"], e[:, 0])
    close(tab["weighted_mean_treat"], c[:, 0])
    close(tab["weighted_mean_control"], c[:, 3])
    close(tab[["smd_weighted", "variance_ratio_weighted"]], c[:, [6, 7]])
    close(table("total")[["smd_weighted", "variance_ratio_weighted"]], e[:, [1, 3]])


@pytest.mark.parametrize("key, teb", TEB)
def test_ps_balance_matches_covbal_and_tebalance(bal, weights, key, teb):
    def table(divisor):
        return sp.ps_balance(
            bal, "t", X, weights=weights[key], variance_divisor=divisor
        ).table

    raw, c = np.array(ST["covbal_raw"]), np.array(ST[f"covbal_{key}"])
    tab = table("count")
    close(tab["smd_raw"], raw[:, 6])
    close(tab["variance_ratio_raw"], raw[:, 7])
    close(tab[["smd_weighted", "variance_ratio"]], c[:, [6, 7]])
    e = np.array(ST[teb])[:, [1, 3]]
    close(table("total")[["smd_weighted", "variance_ratio"]], e)


@pytest.mark.parametrize("fn", [sp.ps_balance, sp.balance_diagnostics])
def test_variance_divisor_choices(bal, fn):
    """All three are the sample variance under equal weights of any level."""
    kw = {"ps": np.array(ST["ps"])} if fn is sp.balance_diagnostics else {}
    one = np.full(len(bal), 0.37)
    tabs = [
        fn(bal, "t", X, weights=one, variance_divisor=d, **kw).table
        for d in ("effective", "count", "total")
    ]
    for tab in tabs:
        close(tab["smd_weighted"], tab["smd_raw"])
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="variance_divisor"):
        fn(bal, "t", X, weights=one, variance_divisor="n", **kw)


# ---- trimming ----------------------------------------------------------------


def test_trimming_matches_the_crump_rule_in_mata(bal):
    n = np.arange(len(bal))
    kept = sp.trimming(bal, "t", X).index
    assert np.array_equal(kept, n[np.array(ST["keep_logit"]) == 1])
    kept = sp.trimming(bal, "t", X, ps_method="probit").index
    assert np.array_equal(kept, n[np.array(ST["keep_probit"]) == 1])
    kept = sp.trimming(bal, "t", X, method="sturmer").index
    assert np.array_equal(kept, n[np.array(ST["keep_fixed"]) == 1])
    assert 0 < sum(ST["keep_logit"]) < len(bal)


# ---- mediation sensitivity --------------------------------------------------------


def test_mediate_sensitivity_matches_medsens():
    m = pd.read_csv(FIX / "misc_sens_med.csv")
    r = sp.mediate_sensitivity(
        m, y="y", treat="t", mediator="m", covariates=["x1", "x2"], n_grid=19
    )
    close(r.rho_grid, ST["medsens_rho"])
    close(r.acme_at_rho, ST["medsens_acme"])
    # the lower limit at rho = 0.4 is -0.00063 with a single-precision error
    # of 3e-9: absolute there
    close(r.ci_lower, ST["medsens_lo"], atol=1e-7)
    close(r.ci_upper, ST["medsens_hi"])
    # medsens rounds the three scalars to four decimals
    assert round(r.rho_at_zero, 4) == pytest.approx(ST["medsens_errcr"], abs=1e-12)
    assert round(r.r2star_threshold, 4) == pytest.approx(ST["medsens_r2s"], abs=1e-12)
    assert round(r.r2tilde_threshold, 4) == pytest.approx(ST["medsens_r2t"], abs=1e-12)


# ---- weights ------------------------------------------------------------------------


def _cbps(estimand, variant):
    d = pd.read_csv(FIX / "matching_lalonde.csv")
    r = sp.cbps(
        d,
        y="re78",
        treat="treat",
        covariates=LALONDE_X,
        estimand=estimand,
        variant=variant,
        n_bootstrap=2,
        seed=0,
        weighting_point="mle",
    )
    Z = np.column_stack([np.ones(len(d)), d[LALONDE_X]])
    ps = 1 / (1 + np.exp(-Z @ r.model_info["beta"]))
    sd = np.r_[1.0, d[LALONDE_X].std().to_numpy()]
    mean = np.r_[0.0, d[LALONDE_X].mean().to_numpy()]
    return r, ps, (Z - mean) / sd, d.treat.to_numpy(float)


def _moments(ps, Z, t, att):
    n = len(t)
    w = (t - ps) / (1 - ps) * n / t.sum() if att else (t - ps) / (ps * (1 - ps))
    return np.r_[Z.T @ (t - ps), Z.T @ w] / n


@pytest.mark.parametrize("estimand, key", [("ATE", "ate"), ("ATT", "atet")])
def test_cbps_exact_matches_psweight(estimand, key):
    """psweight minimises the squared imbalance and stops short of zero."""
    r, ps, Z, t = _cbps(estimand, "exact")
    close(r.estimate, ST[f"psweight_cbps_{key}_tau"])
    att = estimand == "ATT"
    theirs = np.array(ST[f"psweight_cbps_{key}_ps"])
    assert np.max(np.abs(ps - theirs)) < 1e-5
    ours = np.abs(_moments(ps, Z, t, att)[9:]).max()
    assert ours < 1e-10
    assert np.abs(_moments(theirs, Z, t, att)[9:]).max() > 100 * ours


@pytest.mark.parametrize("estimand, key", [("ATE", "ate"), ("ATT", "atet")])
def test_cbps_over_with_mle_weighting_matches_psweight(estimand, key):
    r, ps, Z, t = _cbps(estimand, "over")
    close(r.estimate, ST[f"psweight_cbpsoid_{key}_tau"], rtol=5e-6)
    theirs = np.array(ST[f"psweight_cbpsoid_{key}_ps"])
    assert np.max(np.abs(ps - theirs)) < 1e-5
    # the same criterion, a little lower at our solution
    d = pd.read_csv(FIX / "matching_lalonde.csv")
    p = sp.logit("treat ~ " + " + ".join(LALONDE_X), data=d)
    xb = np.column_stack([np.ones(len(d)), d[LALONDE_X]]) @ p.params.to_numpy()
    q = 1 / (1 + np.exp(-xb))
    n, att = len(d), estimand == "ATT"

    def block(v):
        return (Z * v[:, None]).T @ Z / n

    c = n / t.sum()
    if att:
        s = [[q * (1 - q), q * c], [q * c, q / (1 - q) * c**2]]
    else:
        s = [[q * (1 - q), np.ones(n)], [np.ones(n), 1 / (q * (1 - q))]]
    W = np.linalg.pinv(np.block([[block(v) for v in row] for row in s]))

    def crit(ps_):
        g = _moments(ps_, Z, t, att)
        return g @ W @ g

    assert crit(ps) <= crit(theirs) * (1 + 1e-12)
    assert crit(theirs) / crit(ps) - 1 < 1e-8


@pytest.mark.parametrize("estimand", ["ATO", "ATE", "ATT", "ATC"])
def test_overlap_weights_match_logit_and_weighted_regression(estimand):
    d = pd.read_csv(FIX / "overlap_weights_data.csv")
    r = sp.overlap_weights(
        d, y="y", treat="d", covariates=["x1", "x2"], estimand=estimand, n_bootstrap=2
    )
    close(r.estimate, ST[f"ow_{estimand}"])


def test_stabilized_weights_match_logit_and_regress():
    d = pd.read_csv(FIX / "teffects_long.csv")
    kw = dict(id="id", time="t", time_varying=["l"], baseline=["v"])
    close(sp.stabilized_weights(d, treat="a", **kw), ST["sw_binary"])
    close(sp.stabilized_weights(d, treat="ac", **kw), ST["sw_gaussian"])
    # rows in another order get their own weights (they came back sorted)
    s = d.sample(frac=1.0, random_state=0)
    w = pd.Series(sp.stabilized_weights(s, treat="a", **kw), index=s.index)
    close(w.sort_index(), ST["sw_binary"])


# ---- Q-learning ----


def test_q_learning_matches_regress_by_stage():
    d = pd.read_csv(FIX / "dtr_backward.csv")
    r = sp.q_learning(
        d,
        y="y",
        actions=["a1", "a2"],
        stage_covariates=[["x1"], ["x2"]],
        baseline=["b0"],
    )
    close(r.value, ST["q_value"])
    assert np.array_equal(r.optimal_actions[:, 0], ST["q_opt1"])
    assert np.array_equal(r.optimal_actions[:, 1], ST["q_opt2"])
    for k in (1, 2):
        close(r.stage_coefs[k - 1]["advantage_norm"], ST[f"q_advnorm{k}"])
