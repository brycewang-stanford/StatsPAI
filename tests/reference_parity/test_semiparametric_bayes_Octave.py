"""sp.semiparametric_bayes against Mueller and Norets's own Matlab code.

``_fixtures/_generate_semiparametric_bayes_Octave.py`` runs the authors'
replication package (Zenodo 18929290, CC-BY-4.0) as a black box under GNU
Octave; its docstring lists what runs and what does not.

Deterministic pieces, both of the paper's models, at two fixed parameter
points: the per-observation log-likelihood, the augmentation score
s_gamma, the efficient score, log K(delta's_gamma), the priors, and the
augmented log posterior given a set of rejected proposals
(``logLklhdPriorAugHapprox.m``). The authors' prior densities omit their
normalising constants, and their acceptance bound is ``maxKaug = 2.001``
where sp uses 2: any bound at or above sup K = 2 leaves the posterior of
(theta, delta) unchanged, so the log posterior is compared with the bound
set to 2 and the constants added back. Observed gaps are at machine
precision (about 1e-15).

The authors' samplers draw by Hamiltonian Monte Carlo through Matlab's
``hmcSampler``, which Octave lacks; their random-walk option runs, and the
posterior it draws is compared with sp's by a T3 seed-replication study
fixed before it was run (20 seeds per side, margins 0.1 posterior sd for
the posterior means and 0.1 for the log posterior sds, two one-sided
Welch tests at 5 percent).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.mcmc._semiparametric_models import (
    _log_k0,
    _norm_logpdf,
    _orthogonalise,
    _student_t_spec,
    _weibull_spec,
)
from statspai.mcmc.semiparametric import _aug_log_post

FIX = Path(__file__).parent / "_fixtures"
INTEREST = ["lagy", "prvwinpty", "deminc", "repinc"]


@pytest.fixture(scope="module")
def ref():
    return json.loads(
        (FIX / "semiparametric_bayes_Octave.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def weibull_data():
    return pd.read_csv(FIX / "semiparametric_bayes_weibull_data.csv")


@pytest.fixture(scope="module")
def resistant():
    d = pd.read_csv(FIX / "semiparametric_bayes_resistant.csv")
    for k in range(1, 21):
        d[f"yr{k}"] = (d["year"] == k).astype(float)
    return d


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def _pieces(spec, u, d, y, X):
    sg = spec.ldelta(u, y, X)
    return np.column_stack(
        [
            spec.loglik(u, y, X),
            sg,
            spec.efficient_score(u, y, X),
            _log_k0(sg @ d),
        ]
    )


def _check_model(r, spec, y, X, to_u, prior_const, m):
    tilde_row = np.asarray(r["tilde_row"])
    y_all = np.concatenate([y, r["tilde_y"]])
    X_all = np.vstack([X, X[tilde_row]])
    delta_const = _norm_logpdf(np.zeros(len(r["points_delta"][0])), 0.0, 0.2)
    lp = r["lpdf"]
    for k in range(2):
        u, d = to_u(np.asarray(r["points_theta"][k])), np.asarray(r["points_delta"][k])
        ours = _pieces(spec, u, d, y, X)
        theirs = r[f"obs{k + 1}"]
        assert _rel(ours.sum(axis=0), theirs["sums"]) <= 1e-9
        assert _rel(ours[theirs["rows"]], theirs["values"]) <= 1e-9
        assert spec.log_prior(u) - prior_const == pytest.approx(
            lp["log_prior_theta"][k], rel=1e-9
        )
        assert _norm_logpdf(d, 0.0, 0.2) - delta_const == pytest.approx(
            lp["log_prior_delta"][k], rel=1e-9, abs=1e-12
        )
        ours_lp = _aug_log_post(
            spec, np.concatenate([u, d]), m, len(y), y_all, X_all, 0.2
        )
        theirs_lp = lp["maxKaug_2"][k] + prior_const + delta_const
        theirs_lp -= len(tilde_row) * np.log(2.0)  # log(2 - K) = log 2 + log(1 - K/2)
        assert ours_lp == pytest.approx(theirs_lp, rel=1e-12)


def test_weibull_model_pieces_match_authors_code(ref, weibull_data):
    r = ref["weibull"]
    y = weibull_data["y"].to_numpy()
    X = np.column_stack([np.ones(len(y)), weibull_data["x"].to_numpy()])
    names = ["Intercept", "x"]
    Xo, pos, Pi = _orthogonalise(X, names, None)
    spec = _weibull_spec(y, Xo, names, pos, Pi, 10.0)
    _check_model(r, spec, y, X, lambda t: t, _norm_logpdf(np.zeros(3), 0.0, 10.0), 3)


def test_student_t_partial_regression_pieces_match_authors_code(ref, resistant):
    r = ref["t_partreg"]
    names = INTEREST + [f"yr{k}" for k in range(1, 21)]
    X0 = resistant[names].to_numpy(float)
    y = resistant["y"].to_numpy(float)
    Xo, pos, Pi = _orthogonalise(X0, names, INTEREST)
    # the regressors of interest replaced by their residuals on the dummies
    assert _rel(Xo.sum(axis=0), r["X_orth_sums"]) <= 1e-9
    spec = _student_t_spec(y, Xo, names, pos, Pi, 10.0)

    def to_u(t):
        # theirs (b, log(nu - 2), log sigma); sp's (b, log sigma, log(nu - 2))
        return np.concatenate([t[:24], [t[25], t[24]]])

    const = spec.log_prior(np.concatenate([np.zeros(25), [np.log(2.0)]]))
    _check_model(r, spec, y, Xo, to_u, const, 26)


@pytest.mark.filterwarnings("ignore")  # short chains: only the estimator is read
def test_weibull_efficient_estimate_matches_authors_code(ref, weibull_data):
    res = sp.semiparametric_bayes(
        "y ~ x",
        weibull_data,
        model="weibull",
        draws=200,
        burnin=100,
        seed=1,
        baseline=False,
    )
    comp = res.diagnostics_info["comparison"]
    # the authors solve the same moment condition with fsolve
    assert comp["efficient"].to_numpy() == pytest.approx(
        ref["weibull"]["speff"][:2], rel=1e-6
    )


@pytest.mark.filterwarnings("ignore")  # short chains: only the estimator is read
def test_student_t_efficient_estimate_matches_authors_code(ref, resistant):
    r = ref["t_partreg"]
    f = "y ~ " + " + ".join(INTEREST + [f"yr{k}" for k in range(1, 21)]) + " - 1"
    res = sp.semiparametric_bayes(
        f,
        resistant,
        model="student_t",
        interest=INTEREST,
        draws=50,
        burnin=50,
        seed=1,
        baseline=False,
    )
    comp = res.diagnostics_info["comparison"]
    assert comp["efficient"].to_numpy() == pytest.approx(r["speff"][:4], rel=1e-9)
    # OLS standard errors: theirs divide the residual sum of squares by n,
    # sp's by n - p
    n, p = len(resistant), 24
    assert comp["efficient_se"].to_numpy() == pytest.approx(
        np.asarray(r["speff_se_interest"]) * np.sqrt(n / (n - p)), rel=1e-9
    )


def _tost(x, y, margin):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x.mean() - y.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))
    return max(stats.t.sf((d + margin) / se, df), stats.t.cdf((d - margin) / se, df))


def test_posterior_seed_equivalence_with_authors_sampler():
    oc = json.loads(
        (FIX / "semiparametric_bayes_seed_mc_Octave.json").read_text(encoding="utf-8")
    )
    py = json.loads(
        (FIX / "semiparametric_bayes_seed_mc_py.json").read_text(encoding="utf-8")
    )
    seeds = oc["design"]["seeds"]
    assert [r["seed"] for r in oc["runs"]] == seeds == [r["seed"] for r in py["runs"]]
    assert len(seeds) == 20
    m = oc["design"]["margins"]
    om, osd = (np.array([r[k] for r in oc["runs"]]) for k in ("mean", "sd"))
    pm, psd = (np.array([r[k] for r in py["runs"]]) for k in ("mean", "sd"))
    for j in range(2):
        margin = m["mean_over_ref_sd"] * osd[:, j].mean()
        assert _tost(pm[:, j], om[:, j], margin) < 0.05
        assert _tost(np.log(psd[:, j]), np.log(osd[:, j]), m["log_sd"]) < 0.05


def test_unknown_interest_is_refused(resistant):
    with pytest.raises(MethodIncompatibility, match="not a coefficient"):
        sp.semiparametric_bayes(
            "y ~ lagy + deminc", resistant, interest=["repinc"], draws=10, burnin=10
        )
