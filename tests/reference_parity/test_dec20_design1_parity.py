"""Experiment design and analysis functions against R and Stata.

Frozen fixtures, no R or Stata at test time:

* ``_fixtures/dec20_design1_*.csv`` -- the data, written once by
  ``_generate_dec20_design1_data.py`` with 17 significant digits and read as
  the same doubles by all sides.
* ``_fixtures/dec20_design1_R.json`` -- ``_generate_dec20_design1_R.R``
  (R 4.5.2; package versions are inside the file).
* ``_fixtures/dec20_design1_Stata.json`` --
  ``_generate_dec20_design1_Stata.do`` (Stata 18 MP, SSC ``nnest`` and
  ``levpredict``).
* ``_fixtures/dec20_design1_seed_study_{py,R}.json`` -- 40 seeded runs a side
  of two stochastic searches (``_generate_dec20_design1_seed_study*``).

What is compared, function by function:

=========================  ==================================================
``sp.adaptive_inference``  ``banditsCI::aw_scores`` / ``aw_estimate`` /
                           ``aw_var`` (AIPW and IPW scores); base R for the
                           sample mean
``sp.bandit_allocate``     ``bandit::best_binomial_bandit`` (Beta posteriors),
                           ``mvtnorm::pmvnorm`` (normal posteriors)
``sp.cuped``               ``stats::lm`` slope, then
                           ``estimatr::difference_in_means`` on the adjusted
                           outcome; ``estimatr::lm_lin``
``sp.msprt``,              ``mixtureSPRT::mSPRT`` (GitHub), known variance
``sp.msprt_lambda``
``sp.switchback``,         the companion code of Bojinov, Simchi-Levi and
``sp.switchback_design``   Zhao (github.com/jinglongzhao/DASE)
``sp.nnest``               ``lmtest::jtest`` / ``coxtest``; Stata ``nnest``
``sp.levpredict``          Stata ``levpredict``
``sp.declare_design``,     ``DeclareDesign::run_design`` on the same data;
``sp.redesign``            ``DeclareDesign::redesign``
``sp.randomize``,          ``randomizr``: the arm counts a design fixes
``sp.random_sample``
``sp.support_points``      ``support::sp``: seed-replication equivalence
``sp.space_filling``       ``SFDesign``: a screen (not a parity claim)
=========================  ==================================================

The R and Stata packages were run as black boxes; none of their source was
used to write StatsPAI code.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "dec20_design1_R.json").read_text(encoding="utf-8"))
STATA = json.loads((FIX / "dec20_design1_Stata.json").read_text(encoding="utf-8"))

# Closed-form quantities (finite sums, one least-squares solve): the two
# sides differ by rounding error only. 1e-9 leaves room for another BLAS.
RTOL = 1e-9


def _read(name: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas deprecates float_precision
        return pd.read_csv(
            FIX / f"dec20_design1_{name}.csv", float_precision="round_trip"
        )


# ---------------------------------------------------------------------------
# sp.adaptive_inference against banditsCI
# ---------------------------------------------------------------------------


class TestAdaptiveInference:
    data = _read("adaptive")
    probs = ["prob_0", "prob_1", "prob_2"]
    ref = REF["adaptive"]

    def _fit(self, method):
        return sp.adaptive_inference(
            self.data, "reward", "arm", "prob", probs=self.probs, method=method
        )

    def test_aipw_with_square_root_weights(self):
        # banditsCI::aw_estimate / aw_var with evalwts = sqrt(e_t(w)) on
        # aw_scores(mu_hat = the arm's mean over earlier periods)
        got = self._fit("aipw").estimates
        want = np.array(self.ref["aipw"])
        np.testing.assert_allclose(got["estimate"], want[:, 0], rtol=RTOL)
        np.testing.assert_allclose(got["se"], np.sqrt(want[:, 1]), rtol=RTOL)

    def test_contrasts_add_the_arm_variances(self):
        # Hadad et al., Section 3, "separate" contrasts: the difference of
        # the two arm estimates with the sum of their variances
        got = self._fit("aipw").contrasts
        want = np.array(self.ref["aipw"])
        for row, k in zip(got.itertuples(), (1, 2)):
            est = want[k, 0] - want[0, 0]
            se = np.sqrt(want[k, 1] + want[0, 1])
            assert row.estimate == pytest.approx(est, rel=RTOL)
            assert row.se == pytest.approx(se, rel=RTOL)
            assert row.pvalue == pytest.approx(
                2 * stats.norm.sf(abs(est / se)), rel=1e-8
            )

    def test_ipw_is_the_uniformly_weighted_ipw_score(self):
        # Same estimate. banditsCI divides the sum of squares by T^2, the
        # sample variance here by T (T - 1): a documented divisor.
        got = self._fit("ipw").estimates
        want = np.array(self.ref["ipw"])
        T = self.ref["n"]
        np.testing.assert_allclose(got["estimate"], want[:, 0], rtol=RTOL)
        np.testing.assert_allclose(
            got["se"], np.sqrt(want[:, 1] * T / (T - 1)), rtol=RTOL
        )

    def test_sample_mean(self):
        got = self._fit("mean").estimates
        want = np.array(self.ref["mean"])
        np.testing.assert_allclose(got["estimate"], want[:, 0], rtol=RTOL)
        np.testing.assert_allclose(got["se"], np.sqrt(want[:, 1]), rtol=RTOL)

    def test_self_normalised_weights_solve_their_estimating_equation(self):
        # method="aw" has no counterpart in banditsCI. Its estimate is the
        # root of sum_t 1{A_t = w} (Y_t - mu) / sqrt(e_t) = 0.
        got = sp.adaptive_inference(self.data, "reward", "arm", "prob").estimates
        d = self.data
        for k, est in zip(got["arm"], got["estimate"]):
            sel = d["arm"] == k
            score = ((d["reward"] - est) / np.sqrt(d["prob"]))[sel]
            assert abs(score.sum()) <= 1e-9 * np.abs(score).sum()


# ---------------------------------------------------------------------------
# sp.bandit_allocate against bandit and mvtnorm
# ---------------------------------------------------------------------------


BANDIT = _read("bandit")


def _history(case):
    return BANDIT[BANDIT["case"] == case]


@pytest.mark.parametrize("case", ["bern2", "bern3", "bern4", "bern_far"])
def test_bandit_allocate_thompson_beta(case):
    """Posterior probability that each arm is best, uniform Beta priors.

    ``bandit::best_binomial_bandit`` integrates numerically
    (``stats::integrate``); its probabilities sum to one to 1e-11 in these
    cases, and that is the size of the differences (largest 5e-12, on a
    probability of 1.5e-10 in ``bern_far``, hence the relative 1e-6 with
    an absolute 1e-10 next to it).
    """
    want = np.array(REF["bandit"][case]["thompson"])
    got = sp.bandit_allocate(_history(case), "y", "arm", model="bernoulli")
    assert abs(want.sum() - 1) < 1e-10
    np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-6, atol=0)
    np.testing.assert_allclose(got.to_numpy(), want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("case", ["gauss2", "gauss3", "gauss5"])
@pytest.mark.parametrize("scale", ["sigma1", "pooled"])
def test_bandit_allocate_thompson_normal(case, scale):
    """Normal posteriors N(mean_k, sd^2 / n_k), known or pooled sd.

    Two arms: a closed form. Three: ``mvtnorm`` evaluates the bivariate
    orthant probability to 1e-15. Five: its quasi-Monte Carlo error
    estimate is 4e-8 (stored in the fixture) on probabilities of 0.06 to
    0.29, so 1e-6 relative is the reference's accuracy (observed 1.7e-7).
    """
    ref = REF["bandit"][case][f"thompson_{scale}"]
    kwargs = {"sigma": 1.0} if scale == "sigma1" else {}
    got = sp.bandit_allocate(_history(case), "y", "arm", **kwargs)
    rtol = 1e-6 if case == "gauss5" else 1e-10
    # the reference's own error estimate stays inside the tolerance
    bound = rtol * min(ref["p"]) if case == "gauss5" else 1e-14
    assert max(np.atleast_1d(ref["error"])) <= bound
    np.testing.assert_allclose(got.to_numpy(), ref["p"], rtol=rtol, atol=0)


def test_bandit_experiment_records_these_probabilities():
    # The simulator draws arms with NumPy and cannot be compared with R run
    # for run; what it records each period is sp.bandit_allocate on the
    # history, which is what the tests above pin.
    data = _read("adaptive")
    for t in (5, 40, 299):
        p = sp.bandit_allocate(
            data.iloc[:t],
            "reward",
            "arm",
            arms=[0, 1, 2],
            sigma=1.0,
            prob_floor=0.05,
        )
        np.testing.assert_allclose(
            p.to_numpy(),
            data.loc[t, ["prob_0", "prob_1", "prob_2"]].to_numpy(float),
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# sp.cuped against lm + estimatr
# ---------------------------------------------------------------------------


CUPED = _read("cuped")


def _same_inference(res, want, tol=RTOL):
    assert res.estimate == pytest.approx(want["estimate"], rel=tol)
    assert res.se == pytest.approx(want["se"], rel=tol)
    assert res.pvalue == pytest.approx(want["pvalue"], rel=1e-7)
    np.testing.assert_allclose(res.ci, want["ci"], rtol=1e-7)


@pytest.mark.parametrize(
    "key,kwargs",
    [
        ("one", dict(y="y", treat="d", covariates=["pre1"])),
        ("two", dict(y="y", treat="d", covariates=["pre1", "pre2"])),
        (
            "fixed_theta",
            dict(y="y", treat="d", covariates=["pre1", "pre2"], theta=[0.8, 0.25]),
        ),
        (
            "cluster",
            dict(y="yc", treat="dc", covariates=["pre1", "pre2"], cluster="cl"),
        ),
    ],
)
def test_cuped_is_a_difference_in_means_of_the_adjusted_outcome(key, kwargs):
    """theta is the pooled least-squares slope (``lm``); the estimate, the
    Welch (or cluster) standard error, degrees of freedom, p-value and
    interval are ``estimatr::difference_in_means`` of ``y - (x - xbar)
    theta``. p-values and intervals go through a t quantile: 1e-7."""
    want = REF["cuped"][key]
    res = sp.cuped(CUPED, **kwargs)
    np.testing.assert_allclose(
        list(res.model_info["theta"].values()), np.atleast_1d(want["theta"]), rtol=RTOL
    )
    _same_inference(res, want["adjusted"])
    assert res.model_info["df"] == pytest.approx(want["adjusted"]["df"], rel=RTOL)
    assert res.model_info["estimate_unadjusted"] == pytest.approx(
        want["raw"]["estimate"], rel=RTOL
    )
    assert res.model_info["se_unadjusted"] == pytest.approx(want["raw"]["se"], rel=RTOL)
    assert res.model_info["variance_reduction"] == pytest.approx(
        1 - (want["adjusted"]["se"] / want["raw"]["se"]) ** 2, rel=1e-8
    )


def test_cuped_lin_is_estimatr_lm_lin():
    res = sp.cuped(CUPED, "y", "d", ["pre1", "pre2"], method="lin")
    _same_inference(res, REF["cuped"]["lin"])
    res = sp.cuped(CUPED, "yc", "dc", ["pre1", "pre2"], method="lin", cluster="cl")
    _same_inference(res, REF["cuped"]["lin_cluster"])


# ---------------------------------------------------------------------------
# sp.msprt / sp.msprt_lambda against mixtureSPRT
# ---------------------------------------------------------------------------


MSPRT = _read("msprt")


@pytest.mark.parametrize("key", ["null0", "null_shift", "wide_tau"])
def test_msprt_likelihood_ratio_path(key):
    """One look per pair of observations, known sigma: the mixture
    likelihood ratio after every pair is ``mSPRT(...)$spr``; the first look
    with ratio above 1 / alpha is its ``n.rejection``."""
    ref = REF["msprt"][key]
    res = sp.msprt(
        MSPRT,
        "y",
        "d",
        tau=ref["tau"],
        sigma=ref["sigma"],
        theta0=ref["theta"],
        time="pair",
    )
    spr = np.array(ref["spr"])
    np.testing.assert_allclose(res.path["likelihood_ratio"], spr, rtol=RTOL)
    np.testing.assert_allclose(
        res.path["p_value"],
        np.minimum.accumulate(np.minimum(1.0, 1.0 / spr)),
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        res.path["estimate"], REF["msprt"]["running_difference"], rtol=RTOL, atol=1e-13
    )
    rejected = ref["decision"] == "Accept H1"
    assert res.rejected is rejected
    assert res.stop_look == (ref["n_rejection"] if rejected else None)


@pytest.mark.parametrize("key", ["null0", "null_shift", "wide_tau"])
def test_msprt_lambda(key):
    ref = REF["msprt"][key]
    diff = np.array(REF["msprt"]["running_difference"])
    n = np.arange(1, diff.size + 1)
    lam = sp.msprt_lambda(
        diff, 2 * ref["sigma"] ** 2 / n, tau=ref["tau"], theta0=ref["theta"]
    )
    np.testing.assert_allclose(lam, ref["spr"], rtol=RTOL)


# ---------------------------------------------------------------------------
# sp.switchback / sp.switchback_design against the authors' companion code
# ---------------------------------------------------------------------------


SWITCHBACK = _read("switchback")


@pytest.mark.parametrize("case", ["opt_m1", "opt_m2", "opt_m3", "every4_m2"])
def test_switchback_estimate_and_conservative_inference(case):
    """``generate_estimator`` (Horvitz-Thompson, equation 4),
    ``generate_variance_UB_OPTDesign(which.upper.bound = 2)`` (Corollary 1)
    and ``my_neyman_test`` of the companion code. The last design flips a
    coin every four periods; the paper has no variance estimator for it and
    only the estimate is compared."""
    ref = REF["switchback"][case]
    d = SWITCHBACK[SWITCHBACK["case"] == case]
    res = sp.switchback(
        d, y="y", treat="treat", m=ref["m"], design="randomize", n_draws=0
    )
    assert res.estimate == pytest.approx(ref["estimate"], rel=RTOL)
    if case.startswith("opt"):
        assert res.se == pytest.approx(np.sqrt(ref["variance_bound_2"]), rel=RTOL)
        assert res.pvalue == pytest.approx(ref["neyman_pvalue"], rel=1e-8)
        # the design is recognised as the optimal one from its points
        by_name = sp.switchback(
            d, y="y", treat="treat", m=ref["m"], design="optimal", n_draws=0
        )
        assert by_name.se == pytest.approx(res.se, rel=1e-12)
    else:
        assert np.isnan(res.se)


@pytest.mark.parametrize("key", sorted(REF["switchback_design"]))
def test_switchback_design_optimal_points(key):
    """The randomization points of the optimal design, as the companion
    script writes them: ``c(1, seq(2m+1, T-2m+1, by = m))``. The assignment
    path itself is a NumPy draw and is not compared."""
    T, m = (int(v[1:]) for v in key.split("_"))
    plan = sp.switchback_design(T, m=m, seed=0)
    points = plan.loc[plan["randomize"], "period"].tolist()
    assert points == list(np.atleast_1d(REF["switchback_design"][key]))
    # the path is constant between randomization points
    block = plan["randomize"].cumsum()
    assert (plan.groupby(block)["treat"].nunique() == 1).all()


def test_switchback_design_points_of_the_analysed_experiments():
    for case in ("opt_m1", "opt_m2", "opt_m3"):
        ref = REF["switchback"][case]
        assert ref["points"] == ref["optimal_points_of_the_script"]
        plan = sp.switchback_design(ref["n_periods"], m=ref["m"], seed=1)
        assert plan.loc[plan["randomize"], "period"].tolist() == ref["points"]


# ---------------------------------------------------------------------------
# sp.nnest against lmtest and Stata nnest; sp.levpredict against Stata
# ---------------------------------------------------------------------------


POSTEST = _read("postest")


def test_nnest_matches_lmtest():
    out = sp.nnest("ly ~ x1 + x2", "ly ~ z1 + z2", data=POSTEST)
    j, cox = REF["nnest"]["jtest"], REF["nnest"]["coxtest"]
    for rows, ref, stat in (
        (out.iloc[:2], j, "t.value"),
        (out.iloc[2:], cox, "z.value"),
    ):
        np.testing.assert_allclose(rows["estimate"], ref["Estimate"], rtol=RTOL)
        np.testing.assert_allclose(rows["se"], ref["Std..Error"], rtol=RTOL)
        np.testing.assert_allclose(rows["statistic"], ref[stat], rtol=RTOL)
    # p-values down to 1e-91: a relative comparison of the tail
    np.testing.assert_allclose(out["pvalue"].iloc[:2], j["Pr...t.."], rtol=1e-8)
    np.testing.assert_allclose(out["pvalue"].iloc[2:], cox["Pr...z.."], rtol=1e-8)
    np.testing.assert_allclose(out["df"].iloc[:2], REF["nnest"]["df_j"])


def test_nnest_matches_stata_nnest():
    out = sp.nnest("ly ~ x1 + x2", "ly ~ z1 + z2", data=POSTEST)
    assert out.attrs["n"] == STATA["nnest_nobsm1"]
    stat = out["statistic"].to_numpy()
    want = [STATA[f"nnest_{k}"] for k in ("tcm1", "tcm2", "qm1", "qm2")]
    np.testing.assert_allclose(stat, want, rtol=RTOL)
    p = out["pvalue"].to_numpy()
    np.testing.assert_allclose(
        p[:2], [STATA["nnest_tsigm1"], STATA["nnest_tsigm2"]], rtol=1e-8
    )
    # Stata prints the one-sided 1 - Phi(|z|) for the Cox test: half of the
    # two-sided p-value here. Its second value underflows to exactly 0
    # (1 - normal(20.3)); ours keeps the tail (8.7e-92, as lmtest).
    assert p[2] / 2 == pytest.approx(STATA["nnest_qsigm1"], rel=1e-8)
    assert STATA["nnest_qsigm2"] <= p[3] / 2 < 1e-80


def test_levpredict_matches_stata():
    fit = sp.regress("ly ~ x1 + x2", data=POSTEST)
    assert fit.diagnostics["Root MSE"] == pytest.approx(STATA["rmse"], rel=RTOL)
    for method, key in (("normal", "lev_normal"), ("duan", "lev_duan")):
        lev = sp.levpredict(fit, method=method)
        assert len(lev) == STATA["n"]
        assert lev.mean() == pytest.approx(STATA[f"{key}_mean"], rel=RTOL)
        assert lev.iloc[0] == pytest.approx(STATA[f"{key}_first"], rel=RTOL)
        assert lev.iloc[-1] == pytest.approx(STATA[f"{key}_last"], rel=RTOL)
        # the retransformation factor is one number for all rows
        factor = lev.to_numpy() / np.exp(np.asarray(fit.fitted_values(), dtype=float))
        assert factor.min() == pytest.approx(STATA[f"{key}_factor_min"], rel=RTOL)
        assert factor.max() == pytest.approx(STATA[f"{key}_factor_max"], rel=RTOL)


# ---------------------------------------------------------------------------
# sp.declare_design / sp.redesign against DeclareDesign
# ---------------------------------------------------------------------------


def test_declare_design_estimators_and_inquiry_on_the_same_data():
    """A design whose model returns the frozen data has nothing random left:
    the inquiry and both estimators are those of ``DeclareDesign::run_design``
    (``estimatr::lm_robust``, HC2, t with n - k degrees of freedom)."""
    data = _read("declare")
    design = sp.declare_design(
        lambda: data,
        {"ATE": "Y1 - Y0"},
        {"plain": "Y ~ Z", "adjusted": "Y ~ Z + X"},
    )
    run = design.run(seed=1).set_index("estimator")
    for name, want in REF["declare"].items():
        got = run.loc[name]
        assert got["estimand"] == pytest.approx(want["estimand"], rel=RTOL)
        assert got["estimate"] == pytest.approx(want["estimate"], rel=RTOL)
        assert got["std_error"] == pytest.approx(want["se"], rel=RTOL)
        assert got["pvalue"] == pytest.approx(want["pvalue"], rel=1e-7)
        np.testing.assert_allclose(
            [got["ci_lower"], got["ci_upper"]], want["ci"], rtol=1e-7
        )


def _toy_design():
    def model(rng, N, tau, prob):
        return pd.DataFrame({"Y": tau + rng.normal(size=N)})

    return sp.declare_design(model, "@tau", "Y ~ 1", N=30, tau=0.3, prob=0.5)


def _grid(designs, names):
    return sorted(tuple(d.parameters[k] for k in names) for d in designs)


def test_redesign_gives_the_parameter_grid_of_declaredesign():
    """The same set of designs as ``DeclareDesign::redesign``. The order
    differs (R varies the first parameter fastest, as ``expand.grid``; here
    the last, as ``itertools.product``), so the sets are compared."""
    ref = REF["redesign"]
    base = _toy_design()

    def of(key, names):
        return sorted(tuple(row[0][k] for k in names) for row in ref[key])

    crossed = sp.redesign(base, N=[30, 60, 90], tau=[0.1, 0.3])
    assert _grid(crossed, ("N", "tau")) == of("crossed", ("N", "tau"))
    paired = sp.redesign(base, N=[30, 60], tau=[0.1, 0.3], expand=False)
    assert _grid(paired, ("N", "tau")) == of("paired", ("N", "tau"))
    single = sp.redesign(base, prob=0.4)
    assert _grid(single, ("prob",)) == of("single", ("prob",))
    # parameters that were not changed keep their declared value
    assert {d.parameters["prob"] for d in crossed} == {0.5}


# ---------------------------------------------------------------------------
# sp.randomize / sp.random_sample against randomizr
# ---------------------------------------------------------------------------


BLOCKS = pd.DataFrame({"blk": np.repeat(["a", "b", "c"], [10, 20, 7])})
BLOCKS["pu"] = BLOCKS["blk"].map({"a": 0.5, "b": 0.1, "c": 0.3})
CLUSTERS = pd.DataFrame(
    {"cl": np.repeat(np.arange(1, 13), 3), "blk": np.repeat(["u", "v"], [15, 21])}
)
ALL37 = pd.DataFrame({"i": np.arange(37)})

RANDOMIZE = {
    "block_prob": (BLOCKS, dict(strata="blk", block_prob=[0.3, 0.75, 0.5])),
    "block_m": (BLOCKS, dict(strata="blk", block_m=[2, 15, 3])),
    "block_m_each": (
        BLOCKS,
        dict(strata="blk", n_arms=3, block_m=[[2, 3, 5], [10, 5, 5], [1, 1, 5]]),
    ),
    "block_prob_each": (
        BLOCKS,
        dict(
            strata="blk",
            n_arms=3,
            block_prob=[[0.2, 0.3, 0.5], [0.5, 0.25, 0.25], [0.4, 0.2, 0.4]],
        ),
    ),
    "prob_unit": (BLOCKS, dict(strata="blk", prob_unit="pu")),
    "block_default": (BLOCKS, dict(strata="blk")),
    "complete": (ALL37, dict(method="complete", prob=[0.7, 0.3])),
    "complete_3": (ALL37, dict(method="complete", n_arms=3, prob=[0.2, 0.3, 0.5])),
    "cluster": (CLUSTERS, dict(cluster="cl", prob=[0.6, 0.4])),
    "block_cluster": (CLUSTERS, dict(strata="blk", cluster="cl")),
}
N_DRAWS = 120


def _count_range(draw, by, arms):
    """Smallest and largest count of each arm in each block over the seeds."""
    levels = sorted(pd.unique(by))
    tabs = np.array(
        [
            [[int(((by == b) & (z == a)).sum()) for a in arms] for b in levels]
            for z in (np.asarray(draw(seed)) for seed in range(N_DRAWS))
        ]
    )
    return tabs.min(axis=0).tolist(), tabs.max(axis=0).tolist(), tabs


@pytest.mark.parametrize("key", sorted(RANDOMIZE))
def test_randomize_has_the_arm_counts_of_randomizr(key):
    """The draws are NumPy's, so single assignments cannot equal R's. What
    a design fixes can: where ``N p`` is whole the count is the same in
    every draw; where it is not, the count is ``floor`` or ``ceiling``.
    The fixture holds the smallest and largest count of every block and arm
    over 400 randomizr assignments; ours over 120 seeds must be the same.
    (The rarest ceiling here has probability 0.1, so 120 draws miss it with
    probability 3e-6; the seeds are fixed.)"""
    ref = REF["randomizr"]["randomize"][key]
    data, kwargs = RANDOMIZE[key]
    by = data["blk"].to_numpy() if "strata" in kwargs else np.repeat("all", len(data))
    lo, hi, tabs = _count_range(
        lambda seed: sp.randomize(data, seed=seed, **kwargs).data["treatment"],
        by,
        ref["arms"],
    )
    assert lo == ref["min"]
    assert hi == ref["max"]
    if "prob" in ref:
        # declare_ra's exact assignment probabilities against our share of
        # each arm in each block: 5 Monte Carlo standard errors (a screen)
        want = np.array(ref["prob"])
        sizes = tabs[0].sum(axis=1, keepdims=True)
        share = tabs.mean(axis=0) / sizes
        se = np.sqrt(want * (1 - want) / (N_DRAWS * sizes))
        assert (np.abs(share - want) <= 5 * se + 1e-12).all()


RANDOM_SAMPLE = {
    "strata_n": (BLOCKS, dict(strata="blk", strata_n=[2, 3, 1])),
    "strata_prob": (BLOCKS, dict(strata="blk", strata_prob=[0.3, 0.25, 1 / 7])),
    "complete_n": (100, dict(n=30)),
    "complete_prob": (7, dict(prob=0.3)),
    "cluster_n": (CLUSTERS, dict(cluster="cl", n=4)),
}


@pytest.mark.parametrize("key", sorted(RANDOM_SAMPLE))
def test_random_sample_has_the_sample_sizes_of_randomizr(key):
    """As above for ``strata_rs`` / ``complete_rs`` / ``cluster_rs``:
    columns are (not sampled, sampled)."""
    ref = REF["randomizr"]["random_sample"][key]
    data, kwargs = RANDOM_SAMPLE[key]
    size = data if isinstance(data, int) else len(data)
    by = data["blk"].to_numpy() if "strata" in kwargs else np.repeat("all", size)
    lo, hi, tabs = _count_range(
        lambda seed: sp.random_sample(data, seed=seed, **kwargs), by, ref["arms"]
    )
    assert lo == ref["min"]
    assert hi == ref["max"]
    if key == "complete_prob":
        # 7 * 0.3 = 2.1: three units with probability 0.1, so that every
        # unit is sampled with probability 0.3 (declare_rs)
        p = REF["randomizr"]["random_sample"]["complete_prob_exact"]
        share = tabs[:, 0, 1].mean() / 7
        assert abs(share - p) <= 5 * np.sqrt(0.1 * 0.9 / N_DRAWS) / 7
    if key == "cluster_n":
        s = sp.random_sample(data, seed=3, **kwargs)
        assert s.groupby(data["cl"]).nunique().max() == 1  # whole clusters


# ---------------------------------------------------------------------------
# Stochastic searches: 40 seeded runs a side
# ---------------------------------------------------------------------------


STUDY_PY = json.loads(
    (FIX / "dec20_design1_seed_study_py.json").read_text(encoding="utf-8")
)
STUDY_R = json.loads(
    (FIX / "dec20_design1_seed_study_R.json").read_text(encoding="utf-8")
)


def _tost(ours, theirs, margin):
    """Larger p-value of the two one-sided Welch tests of |difference| >= margin."""
    a, b = np.asarray(ours), np.asarray(theirs)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = np.sqrt(va + vb)
    df = se**4 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    diff = a.mean() - b.mean()
    return diff, max(
        stats.t.sf((diff + margin) / se, df), stats.t.cdf((diff - margin) / se, df)
    )


def test_support_points_seed_replication_equivalence():
    """T3. ``sp.support_points`` and ``support::sp`` on the same 500 x 2
    sample, 25 points, seeds 1 to 40 a side; the outcome of a run is the
    energy distance of its points to the sample. Margin fixed beforehand:
    2% of the mean of the R runs; two one-sided Welch tests at 5%.

    In hindsight that margin is wide (25 rows drawn at random are 2.9% away
    from the R points), so the difference is also held against a tenth of
    that gap. It is 0.6% of it, in our favour.
    """
    ours = STUDY_PY["support_points_energy_25"]
    theirs = STUDY_R["support_points_energy_25"]
    assert len(ours) == len(theirs) == 40
    diff, p = _tost(ours, theirs, 0.02 * np.mean(theirs))
    assert p < 0.05
    gap = np.mean(STUDY_R["random_subsample_energy_25"]) - np.mean(theirs)
    assert gap > 0
    assert abs(diff) < 0.1 * gap


def test_support_points_still_belongs_to_the_studied_runs():
    # The frozen Python runs are the current code's: a fresh run lies
    # within the 2% margin of their mean (their own spread is 0.03%).
    from statspai.doe.criteria import energy_to_sample

    frame = pd.read_csv(FIX / "dec20_design1_support_sample.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pts = sp.support_points(frame, 25, seed=1).points.to_numpy()
    energy = energy_to_sample(frame.to_numpy(), pts)
    assert energy == pytest.approx(
        np.mean(STUDY_PY["support_points_energy_25"]), rel=0.02
    )


def test_space_filling_is_not_worse_than_sfdesign():
    """A screen, not a parity grade. Maximum projection designs of 20 runs
    in 3 factors, seeds 1 to 40 a side, against
    ``SFDesign::maxpro.optim(maxproLHD())``. The equivalence test with the
    margin fixed beforehand (2% of the R mean) does NOT pass: our criterion
    is lower (better) by 1.6% on average, too close to the margin. What
    holds is one-sided: ours is not worse.
    """
    ours = STUDY_PY["space_filling_maxpro_20_3"]
    theirs = STUDY_R["space_filling_maxpro_20_3"]
    assert len(ours) == len(theirs) == 40
    diff, p_equivalent = _tost(ours, theirs, 0.02 * np.mean(theirs))
    assert p_equivalent > 0.05  # recorded as it came out: not equivalent
    assert diff < 0  # smaller is better
    one_sided = stats.ttest_ind(ours, theirs, equal_var=False, alternative="less")
    assert one_sided.pvalue < 1e-4
    # both searches are far from a random Latin hypercube
    assert max(ours) < 0.5 * np.mean(STUDY_R["random_lhd_maxpro_20_3"])


def test_sequential_design_is_not_worse_than_diceoptim():
    """A screen, not a parity grade. Branin on the unit square, ten initial
    runs and fifteen added by expected improvement, seeds 1 to 20 a side,
    against ``DiceOptim::EGO.nsteps`` on a ``DiceKriging::km`` model with a
    Gaussian kernel. Outcome: the smallest value found minus the global
    minimum. The equivalence test with the margin fixed beforehand (0.05)
    does NOT pass: the R runs end further from the minimum (mean 1.77
    against 0.004 here; several stop near 2.8). The two sides differ in the
    initial design, the fit of the kernel parameters and the maximiser of
    the acquisition function, and the R configuration was not tuned, so
    this says only that ours is not worse.
    """
    ours = json.loads(
        (FIX / "dec20_design1_ego_study_py.json").read_text(encoding="utf-8")
    )["regret"]
    theirs = json.loads(
        (FIX / "dec20_design1_ego_study_R.json").read_text(encoding="utf-8")
    )["regret"]
    assert len(ours) == len(theirs) == 20
    assert min(ours) >= 0 and min(theirs) >= 0  # nothing below the minimum
    _, p_equivalent = _tost(ours, theirs, 0.05)
    assert p_equivalent > 0.05  # recorded as it came out: not equivalent
    less = stats.mannwhitneyu(ours, theirs, alternative="less")
    assert less.pvalue < 1e-3
    assert max(ours) < 0.05  # every run of ours ends within the margin
