"""sp.causal_impact(method="bsts") against R CausalImpact 1.4.1 / bsts 0.9.11
and Stata causalimpact (2026-12-22).

Deterministic pieces, against the objects R builds (1e-9): the
standardisation, every prior constant ``CausalImpact`` hands to ``bsts``, the
Kalman log-likelihood ``bsts`` records per iteration, ``SuggestBurn`` and
``CausalImpact``'s summary table compiled from R's own posterior samples.

The posterior: seed-replication equivalence (T3, not parity; no digit is
pinned). Protocol (``_fixtures/_generate_causal_impact_bsts_py.py``, written
before any side was run): 20 runs per side, seeds 1000 + 100000 k, 10000
iterations; posterior means within 0.1 posterior sd (interval limits within
0.1 sd of the effect, probabilities within 0.1 sqrt(q (1 - q))), log ratio of
posterior sds within 0.1, by two one-sided tests at 5 percent (Welch); every
quantity of every case, against R and against Stata separately.

Result: against R every quantity of every case passes (T3). Against Stata
every quantity passes except one posterior sd in ``ss6`` (``EXCEEDED``), so
Stata ``causalimpact`` is a screen here, not a grade.

``n_seasons`` / ``season_duration`` are in
``test_causal_impact_bsts_seasonal.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.causal_impact import _bsts as B

FIX = Path(__file__).parent / "_fixtures"
T0 = {"ll": 61, "reg2": 71, "ss6": 71}
DELTA = 0.1
K = 20


def _data(case):
    return pd.read_csv(FIX / f"ci_bsts_{case}.csv")


@pytest.fixture(scope="module")
def pins():
    return json.loads((FIX / "ci_bsts_pins_R.json").read_text(encoding="utf-8"))


def _close(a, b, rtol=1e-9):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scale = np.maximum(np.abs(b), np.max(np.abs(b)) * 1e-12)
    assert np.max(np.abs(a - b) / scale) < rtol


def _standardised(case):
    d = _data(case)
    n0 = T0[case] - 1
    pre = np.arange(len(d)) < n0
    cols = [c for c in d.columns if c != "t"]
    out = [B.standardize(d[c].to_numpy(), pre) for c in cols]
    Z = np.column_stack([o[0] for o in out])
    X = None if len(cols) == 1 else np.column_stack([np.ones(len(d)), Z[:, 1:]])
    return d, n0, out, Z, X


# --------------------------------------------------------------------- #
#  Deterministic pieces (1e-9)
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("case", list(T0))
def test_standardisation_and_priors_match_the_objects_r_builds(pins, case):
    p = pins[case]
    d, n0, out, Z, X = _standardised(case)
    R = np.array(p["standardised"], dtype=float)  # post-period y is NA in R
    Z[n0:, 0] = np.nan
    np.testing.assert_allclose(Z, R, rtol=1e-9, atol=1e-12)
    _close([o[1:] for o in out], p["scale"])
    pr = B.priors(Z[:n0, 0], X, 0.01)
    lev = p["level_prior"]
    _close(
        [pr["level_sigma_guess"], pr["level_df"], pr["level_upper"]],
        [lev["guess"], lev["df"], lev["upper"]],
    )
    _close(
        [pr["initial_mean"], pr["initial_sd"]],
        [p["initial"]["mu"], p["initial"]["sigma"]],
    )
    if X is None:
        q = p["obs_prior"]
        _close(
            [pr["obs_sigma_guess"], pr["obs_df"], pr["obs_upper"]],
            [q["guess"], q["df"], q["upper"]],
        )
    else:
        q = p["prior"]
        _close(pr["omega"], q["siginv"])
        assert np.all(np.asarray(q["mu"]) == 0)
        _close(
            [pr["obs_sigma_guess"], pr["obs_df"], pr["obs_upper"]],
            [q["guess"], q["df"], q["upper"]],
        )
        _close(pr["inclusion"], q["inclusion"])


@pytest.mark.parametrize("case", list(T0))
def test_log_likelihood_and_burn_in_match_bsts(pins, case):
    p = pins[case]
    d, n0, out, Z, X = _standardised(case)
    k = B.kernels()
    if X is None:
        ys = Z[:n0, 0]
        ours = [
            k["loglik"](
                ys, so * so, sl * sl, p["initial"]["mu"], p["initial"]["sigma"] ** 2
            )
            for so, sl in zip(p["sigma_obs"], p["sigma_level"])
        ]
        _close(ours, p["loglik"])
    else:
        # bsts folds the intercept into the level, so the kernel is pinned on
        # a fit of the same data without an intercept
        ni = p["no_intercept"]
        b = np.array(ni["beta"], dtype=float)
        ys, Xp = Z[:n0, 0], Z[:n0, 1:]
        a1, p1 = ni["initial"]["mu"], ni["initial"]["sigma"] ** 2
        ours = [
            k["loglik"](ys - Xp @ b[i], so * so, sl * sl, a1, p1)
            for i, (so, sl) in enumerate(zip(ni["sigma_obs"], ni["sigma_level"]))
        ]
        _close(ours, ni["loglik"])
    assert B.suggest_burn(np.array(p["loglik"])) == p["burn"]


def test_summary_table_from_r_posterior_samples(pins):
    p = pins["reg2"]
    d = _data("reg2")
    y = d["y"].to_numpy()[T0["reg2"] - 1 :]
    ours = B.compile_summary(
        y,
        np.array(p["samples_post"], dtype=float),
        np.array(p["point_pred_post"], dtype=float),
        0.05,
    )
    ref = pd.DataFrame(p["summary"])
    for col in ours.columns:
        _close(ours[col].to_numpy(), ref[col].to_numpy())


def test_suggest_burn_boundaries():
    # a chain that only climbs: the burn-in is where the last tenth's 0.9
    # quantile is first reached; one that starts at its plateau keeps 1
    climb = np.arange(100.0)
    assert B.suggest_burn(climb) == int(
        np.flatnonzero(climb >= np.quantile(climb[90:], 0.9))[0]
    )
    assert B.suggest_burn(np.full(50, 3.0)) == 1
    with pytest.raises(ValueError):
        B.suggest_burn(np.zeros(4))


# --------------------------------------------------------------------- #
#  Seed-replication equivalence (T3)
# --------------------------------------------------------------------- #


def _json_side(name):
    d = json.loads((FIX / name).read_text(encoding="utf-8"))
    f = lambda key: pd.DataFrame(  # noqa: E731
        np.array(d[key], dtype=float), columns=d["names"]
    )
    return f("mean"), f("sd")


def _stata_side(case):
    d = pd.read_csv(FIX / f"ci_bsts_{case}_Stata.csv")
    names = list(dict.fromkeys(d["name"]))
    return tuple(
        d.pivot(index="seed", columns="name", values=c)[names].reset_index(drop=True)
        for c in ("mean", "sd")
    )


def _upper(a, b):
    """Upper 95 percent bound of ``|mean(a) - mean(b)|`` (Welch)."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


def _scale(ref_mean, ref_sd, names):
    """The margin's unit per quantity, from the reference side."""
    out = {}
    for n in names:
        if n in ("abs_effect_lower", "abs_effect_upper"):
            out[n] = ref_sd["abs_effect"].mean()
        elif n == "p" or n.startswith("pip["):
            q = ref_mean[n].mean()
            out[n] = np.sqrt(q * (1 - q))
        elif n in ref_sd and ref_sd[n].notna().all():
            out[n] = ref_sd[n].mean()
        else:  # Stata reports no sd of the sigmas: R's (``_bounds``)
            out[n] = None
    return out


def _bounds(case, ref):
    our_mean, our_sd = _json_side(f"ci_bsts_{case}_py.json")
    ref_mean, ref_sd = (
        _json_side(f"ci_bsts_{case}_R.json") if ref == "R" else _stata_side(case)
    )
    names = list(ref_mean.columns)
    assert len(ref_mean) == len(our_mean) == K
    assert set(names) <= set(our_mean.columns)
    scale = _scale(ref_mean, ref_sd, names)
    r_sd = _json_side(f"ci_bsts_{case}_R.json")[1]
    for n in names:
        if scale[n] is None:
            scale[n] = r_sd[n].mean()
    upper = _upper(our_mean[names], ref_mean[names]) / pd.Series(scale)[names]
    # an indicator that is 1 in every draw of every run on both sides (the
    # controls with posterior inclusion 1): no spread, equal values
    fixed = [n for n in names if scale[n] == 0]
    for n in fixed:
        assert (our_mean[n] == ref_mean[n].iloc[0]).all() and ref_mean[n].nunique() == 1
        upper[n] = 0.0
    assert upper.notna().all()
    both = [n for n in names if ref_sd[n].notna().all() and our_sd[n].notna().all()]
    upper_sd = _upper(np.log(our_sd[both]), np.log(ref_sd[both]))
    return upper, upper_sd


#: Quantities whose equivalence bound exceeded the margin in the study, kept
#: as found (the protocol forbids rerunning without a sampler fix). Against
#: Stata, ss6: the posterior sd of a noise control included in 1 percent of
#: the draws; mean log sd -5.186 (ours), -5.222 (R), -5.246 (Stata), between-
#: run sd 0.07-0.10 per side, bound 0.107. Its inclusion probability passes
#: (0.0100 / 0.0098 / 0.0094), and R against Stata gives a bound of 0.067.
EXCEEDED = {("Stata", "ss6"): {"sd": ["beta[x4]"]}}


@pytest.mark.parametrize("ref", ["R", "Stata"])
@pytest.mark.parametrize("case", list(T0))
def test_posterior_is_equivalent(case, ref):
    upper, upper_sd = _bounds(case, ref)
    assert upper.max() < DELTA, upper.round(4).to_dict()
    assert len(upper_sd) >= 2  # Stata reports no sd of the sigmas
    out = EXCEEDED.get((ref, case), {}).get("sd", [])
    # the recorded exceedances are the only ones, and still exceed
    assert (upper_sd[out] >= DELTA).all()
    rest = upper_sd.drop(out)
    assert rest.max() < DELTA, rest.round(4).to_dict()


def test_against_r_every_quantity_passes():
    """The grade (T3 against R bsts) rests on no exceedance at all."""
    assert not any(ref == "R" for ref, _ in EXCEEDED)


def test_default_call_against_the_study():
    """One default call (1000 iterations) sits within Monte Carlo reach of
    the R study's average: 4 posterior sds of a 1000-draw run's error is
    generous, 0.5 is what an off-by-a-prior error would move it."""
    d = _data("ss6")
    res = sp.causal_impact(
        d, "y", "t", T0["ss6"], covariates=[f"x{j}" for j in range(1, 7)], seed=11
    )
    assert res.model_info["method"] == "bsts"
    ref_mean, ref_sd = _json_side("ci_bsts_ss6_R.json")
    gap = abs(res.estimate - ref_mean["abs_effect"].mean())
    assert gap < 0.5 * ref_sd["abs_effect"].mean()
    assert abs(np.log(res.se / ref_sd["abs_effect"].mean())) < 0.25
