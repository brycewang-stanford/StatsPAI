"""Seed-replication study of Bayesian models that no package ships, StatsPAI
side (parity round 2 of 2026-12-20, line seed3).

    STATSPAI_SKIP_RUST=1 python _generate_bayescomp_py.py [case ...]

The reference side, ``_generate_bayescomp_R.R``, writes each posterior once
more in Stan from the documented likelihood and priors (``ppc`` and ``kfold``:
the packaged rstanarm).

Protocol, written before either side was run on these data:

* fixed committed data (``_generate_bayescomp_data.py``); K = 20 runs per
  side, seeds 1000 + 100000 k, k = 1..20. The pilot, which set the length
  of the runs and the starting values of the Stan side, used seeds 7 and 8;
* compared, per parameter: the run-level posterior mean and the run-level
  posterior standard deviation;
* margins: posterior means within 0.1 posterior standard deviations (the
  reference's average); posterior standard deviations within 5 percent (log
  ratio at most 0.05 in absolute value);
* ``ppc``: the posterior predictive p-value within 0.01, and the mean and the
  standard deviation of the replicated statistic within the margins above;
* ``kfold``: the log predictive density of every held-out fold and the total
  within 0.05 nats, its standard error within 1 percent;
* decision: two one-sided tests at 5 percent, Welch degrees of freedom, the
  runs of a side being independent replicates. Every parameter has to pass;
* a failure is investigated; the margins and the number of seeds are not
  touched.

Outcome of the first study: every case passed except ``nhlogit``, where the
bound on the log sd of ``alpha:c`` was 0.066. One of our chains had repeated a
point in the tail 343 times and reported an sd of 0.61 (0.388 by importance
sampling). The sampler now mixes in short steps. That case, and only that one,
was run again on both sides with new seeds (k = 21..40) and runs twice as
long; the fixtures hold the second study.

Outcome of the second study: ``nhlogit`` failed again, on the same quantity
only. The bound is 0.058 (gap 0.029, standard error 0.017): the tail of
``alpha:c`` is visited rarely and the sds of our runs scatter by 7 percent, so
20 runs of this length cannot settle a 5 percent margin. There is no third
study, and equivalence is not claimed for that function.

PyMC is needed for the ``bayes_*`` functions of :mod:`statspai.bayes`; the
other cases run without it.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
OUT = Path(os.environ.get("BAYESCOMP_OUT", HERE))
K = 20
SEEDS = [1000 + 100000 * k for k in range(1, K + 1)]
#: the second study of the one case whose sampler was changed
SEEDS_OF = {"nhlogit": [1000 + 100000 * k for k in range(K + 1, 2 * K + 1)]}
NUTS = dict(draws=4000, tune=1000, chains=1, progressbar=False)
U = (0.1, 0.5, 0.9)  # where the MTE curve is compared


def load(name):
    return pd.read_csv(HERE / f"bayescomp_{name}.csv", float_precision="round_trip")


def from_trace(fit, names):
    """Columns of draws from the PyMC trace: ``{reported: (variable, index)}``."""
    post = fit.trace.posterior
    out = {}
    for label, (var, at) in names.items():
        v = post[var].values
        out[label] = v.ravel() if at is None else v[..., at].ravel()
    return pd.DataFrame(out)


def moments(draws, extra=None):
    """``{name: (mean, sd)}`` of the draws, plus reported pairs."""
    out = {c: (draws[c].mean(), draws[c].std(ddof=1)) for c in draws}
    out.update(extra or {})
    return out


# ---- linear instrumental variables ------------------------------------------


IV_FIRST = {
    "pi_intercept": ("pi_intercept", None),
    "pi_z1": ("pi_Z", 0),
    "pi_x": ("pi_X", 0),
    "sigma_v": ("sigma_v", None),
    "alpha": ("alpha", None),
    "beta_x": ("beta_X", 0),
    "rho": ("rho_cf", None),
    "sigma_eps": ("sigma_eps", None),
}


def fit_iv(seed, **kw):
    """Default priors, two instruments."""
    return sp.bayes_iv(
        load("endogenous"),
        "y",
        "d",
        ["z1", "z2"],
        ["x"],
        random_state=seed,
        **{**NUTS, **kw},
    )


def fit_iv_prior(seed, **kw):
    """Every prior scale different and strong enough to move the posterior."""
    return sp.bayes_iv(
        load("endogenous"),
        "y",
        "d",
        "z1",
        ["x"],
        prior_late=(0.5, 0.15),
        prior_first_stage_sigma=0.3,
        prior_coef_sigma=0.4,
        prior_noise=0.2,
        random_state=seed,
        **{**NUTS, **kw},
    )


def iv_summary(fit):
    names = dict(IV_FIRST)
    if fit.model_info["n_instruments"] == 2:
        names["pi_z2"] = ("pi_Z", 1)
    return moments(
        from_trace(fit, names), {"late": (fit.posterior_mean, fit.posterior_sd)}
    )


def fit_hte(seed, **kw):
    return sp.bayes_hte_iv(
        load("endogenous"),
        "yh",
        "d",
        ["z1", "z2"],
        ["m"],
        ["x"],
        prior_late=(0.5, 0.3),
        prior_hte_sigma=0.1,
        prior_coef_sigma=0.8,
        prior_noise=0.4,
        random_state=seed,
        **{**NUTS, **kw},
    )


def hte_summary(fit):
    slope = fit.cate_slopes.iloc[0]
    return moments(
        from_trace(fit, {**IV_FIRST, "pi_z2": ("pi_Z", 1)}),
        {
            "late": (fit.posterior_mean, fit.posterior_sd),
            "slope_m": (slope["estimate"], slope["std_error"]),
        },
    )


# ---- difference in differences ----------------------------------------------


def fit_did(seed, **kw):
    """No unit or time effects, informative priors."""
    return sp.bayes_did(
        load("panel"),
        "y",
        "treat",
        "post",
        covariates=["x"],
        prior_ate=(0.2, 0.3),
        prior_covariate_sigma=0.8,
        prior_noise=0.5,
        random_state=seed,
        **{**NUTS, **kw},
    )


def did_summary(fit):
    names = {
        "intercept": ("intercept", None),
        "treat": ("beta_treat", None),
        "post": ("beta_post", None),
        "x": ("beta_cov", 0),
        "sigma": ("sigma", None),
    }
    return moments(
        from_trace(fit, names), {"att": (fit.posterior_mean, fit.posterior_sd)}
    )


def fit_did_panel(seed, **kw):
    """Unit and time effects, one effect per cohort. Longer chains: in the
    pilot the treatment dummy, nearly collinear with the unit effects, mixed
    slowly."""
    kw.setdefault("draws", 8000)
    return sp.bayes_did(
        load("panel"),
        "y",
        "treat",
        "post",
        unit="unit",
        time="time",
        covariates=["x"],
        cohort="cohort",
        prior_ate=(0.2, 0.6),
        prior_unit_sigma=0.5,
        prior_time_sigma=0.3,
        prior_covariate_sigma=1.5,
        prior_noise=2.0,
        random_state=seed,
        **{**NUTS, **kw},
    )


def did_panel_summary(fit):
    names = {
        "intercept": ("intercept", None),
        "treat": ("beta_treat", None),
        "x": ("beta_cov", 0),
        "sigma": ("sigma", None),
        "sigma_unit": ("sigma_unit", None),
        "sigma_time": ("sigma_time", None),
    }
    own = {
        f"tau[{g}]": (s["posterior_mean"], s["posterior_sd"])
        for g, s in fit.cohort_summaries.items()
    }
    own["att"] = (fit.posterior_mean, fit.posterior_sd)
    return moments(from_trace(fit, names), own)


# ---- fuzzy regression discontinuity -----------------------------------------


def fit_fuzzy(seed, **kw):
    """Default priors, local linear."""
    return sp.bayes_fuzzy_rd(
        load("fuzzy"),
        "y",
        "d",
        "x",
        bandwidth=0.8,
        random_state=seed,
        **{**NUTS, **kw},
    )


def fit_fuzzy_prior(seed, **kw):
    """Local quadratic, informative priors, the optional prior on the LATE."""
    return sp.bayes_fuzzy_rd(
        load("fuzzy"),
        "y",
        "d",
        "x",
        bandwidth=0.8,
        poly=2,
        regularize_late=True,
        prior_late=(0.8, 0.3),
        prior_slope_sigma=2.0,
        prior_noise=0.2,
        random_state=seed,
        **{**NUTS, **kw},
    )


def fuzzy_summary(fit):
    names = {
        "a_Y": ("a_Y", None),
        "itt_Y": ("itt_Y", None),
        "a_D": ("a_D", None),
        "lambda": ("lambda_YD", None),
        "sigma_Y": ("sigma_Y", None),
        "sigma_D": ("sigma_D", None),
    }
    for j in range(2 * fit.model_info["poly"]):
        names[f"poly_Y{j + 1}"] = ("beta_poly_Y", j)
        names[f"poly_D{j + 1}"] = ("beta_poly_D", j)
    own = {
        "late": (fit.posterior_mean, fit.posterior_sd),
        "itt_D": (
            fit.model_info["first_stage_mean"],
            fit.model_info["first_stage_sd"],
        ),
    }
    return moments(from_trace(fit, names), own)


# ---- marginal treatment effects ---------------------------------------------


def _mte(seed, kw, rows=None, **own):
    return sp.bayes_mte(
        load("selection").iloc[:rows],
        "y",
        "d",
        "z",
        ["x"],
        u_grid=np.array([0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95]),
        random_state=seed,
        **{**NUTS, **kw, **own},
    )


def fit_mte(seed, **kw):
    """Default mode: plug-in propensity, quadratic curve."""
    return _mte(seed, kw)


def fit_mte_joint(seed, **kw):
    return _mte(
        seed,
        kw,
        first_stage="joint",
        selection="normal",
        poly_u=1,
        prior_coef_sigma=1.5,
        prior_mte_sigma=0.8,
        prior_noise=0.5,
    )


def fit_mte_latent(seed, **kw):
    """The first 200 rows: the model has one latent variable per row."""
    return _mte(
        seed,
        kw,
        rows=200,
        first_stage="joint",
        mte_method="hv_latent",
        poly_u=1,
        prior_coef_sigma=2.0,
        prior_mte_sigma=1.0,
        prior_noise=0.5,
    )


def fit_mte_normal(seed, **kw):
    return _mte(
        seed,
        kw,
        first_stage="joint",
        mte_method="bivariate_normal",
        selection="normal",
        prior_coef_sigma=2.0,
        prior_mte_sigma=1.0,
        prior_noise=0.5,
    )


def mte_summary(fit):
    names = {
        "alpha": ("alpha", None),
        "beta_x": ("beta_X", 0),
        "sigma_eps": ("sigma_eps", None),
    }
    for j in range(fit.model_info["poly_u"] + 1):
        names[f"b{j}"] = ("b_mte", j)
    if fit.model_info["first_stage"] == "joint":
        names["pi_intercept"] = ("pi_intercept", None)
        names["pi_z"] = ("pi_Z", 0)
        names["pi_x"] = ("pi_X", 0)
    if fit.model_info["mte_method"] == "hv_latent":
        names["b_sel"] = ("b_sel", 0)
    if fit.model_info["mte_method"] == "bivariate_normal":
        names["sigma_0V"] = ("sigma_0V", None)
        names["sigma_1V"] = ("sigma_1V", None)
    own = {
        "ate": (fit.posterior_mean, fit.posterior_sd),
        "att": (fit.att, fit.att_sd),
        "atu": (fit.atu, fit.atu_sd),
    }
    curve = fit.mte_curve.set_index("u")
    for u in U:
        own[f"mte({u})"] = tuple(curve.loc[u, ["posterior_mean", "posterior_sd"]])
    return moments(from_trace(fit, names), own)


# ---- ARIMA ------------------------------------------------------------------


def fit_arma(seed, draws=20000, burnin=2000):
    return sp.bayes_arima(
        load("arma")["level"].to_numpy(),
        order=(1, 0, 1),
        mean_prior=(1.0, 0.5),
        sigma2_prior=(8.0, 4.0),
        horizon=3,
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_arima(seed, draws=20000, burnin=2000):
    return sp.bayes_arima(
        load("arma")["walk"].to_numpy(),
        order=(2, 1, 0),
        constant=True,
        mean_prior=(0.0, 0.1),
        sigma2_prior=(8.0, 4.0),
        horizon=3,
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def arima_summary(fit):
    f = fit.model_info["forecast"]
    own = {f"forecast[{h}]": tuple(f.loc[h, ["mean", "sd"]]) for h in f.index}
    return moments(fit.draws, own)


# ---- posterior predictive p-values and K-fold cross-validation --------------


PPC_STATS = ("prop_zero", "max", "sd", "skew")


def fit_ppc(seed, draws=8000, burnin=500):
    """Replicates of the Poisson and of the normal regression, rstanarm's
    default priors."""
    d = load("outcomes")
    out = {}
    for y, model in (("count", "poisson"), ("cont", "normal")):
        fit = sp.bayes_regress(
            f"{y} ~ x + g", d, model=model, draws=draws, burnin=burnin, seed=seed
        )
        for stat in PPC_STATS[0 if y == "count" else 1 :]:
            out[y, stat] = sp.ppc(fit, stat=stat, draws=None, seed=seed)
    return out


def ppc_summary(checks):
    out = {}
    for (y, stat), r in checks.items():
        rep = np.asarray(r.replicated)
        out[f"{y}:{stat}"] = (rep.mean(), rep.std(ddof=1))
        out[f"p({y}:{stat})"] = (r.p_value, np.nan)
    return out


def fit_kfold(seed, draws=16000, burnin=500):
    """Refits with rstanarm's default priors, rescaled in every training set."""
    d = load("outcomes")
    out = {}
    for y, model in (("bin", "logit"), ("cont", "normal")):
        fit = sp.bayes_regress(
            f"{y} ~ x + g", d, model=model, draws=draws, burnin=burnin, seed=seed
        )
        out[y] = sp.kfold(fit, folds=d["fold"].to_numpy())
    return out


def kfold_summary(results):
    out = {}
    for y, r in results.items():
        total = r.estimates.loc["elpd"]
        out[f"{y}:elpd"] = (total["estimate"], np.nan)
        out[f"{y}:se"] = (total["se"], np.nan)
        for f, v in r.pointwise.groupby("fold")["elpd"].sum().items():
            out[f"{y}:fold{f + 1}"] = (v, np.nan)
    return out


# ---- non-homothetic logit ---------------------------------------------------


def fit_nhlogit(seed, draws=12000, burnin=1000):
    return sp.bayes_nhlogit(
        load("brands"),
        "buy",
        "price",
        "income",
        chid="trip",
        alt="brand",
        prior_var=4.0,
        kappa_prior=(-0.5, 1.0),
        log_tau_prior=(0.5, 0.25),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def nhlogit_summary(fit):
    return moments(fit.draws)


CASES = {
    "iv": (fit_iv, iv_summary),
    "iv_prior": (fit_iv_prior, iv_summary),
    "hte": (fit_hte, hte_summary),
    "did": (fit_did, did_summary),
    "did_panel": (fit_did_panel, did_panel_summary),
    "fuzzy": (fit_fuzzy, fuzzy_summary),
    "fuzzy_prior": (fit_fuzzy_prior, fuzzy_summary),
    "mte": (fit_mte, mte_summary),
    "mte_joint": (fit_mte_joint, mte_summary),
    "mte_latent": (fit_mte_latent, mte_summary),
    "mte_normal": (fit_mte_normal, mte_summary),
    "arma": (fit_arma, arima_summary),
    "arima": (fit_arima, arima_summary),
    "ppc": (fit_ppc, ppc_summary),
    "kfold": (fit_kfold, kfold_summary),
    "nhlogit": (fit_nhlogit, nhlogit_summary),
}
NEEDS_PYMC = [c for c in CASES if c.split("_")[0] in ("iv", "hte", "did", "fuzzy")]
NEEDS_PYMC += [c for c in CASES if c.startswith("mte")]


def run(case, seeds):
    fit, summary = CASES[case]
    rows = []
    for seed in seeds:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows.append(summary(fit(seed)))
    versions = {"statspai": sp.__version__, "numpy": np.__version__}
    if case in NEEDS_PYMC:
        import pymc

        versions["pymc"] = pymc.__version__
    none = [[None if np.isnan(v[1]) else float(v[1]) for v in r.values()] for r in rows]
    return {
        "versions": versions,
        "design": {"K": len(seeds), "seeds": list(seeds)},
        "names": list(rows[0]),
        "mean": [[float(v[0]) for v in r.values()] for r in rows],
        "sd": none,
    }


def main(cases):
    pilot = [int(s) for s in os.environ.get("BAYESCOMP_SEEDS", "").split()]
    for case in cases:
        seeds = pilot or SEEDS_OF.get(case, SEEDS)
        (OUT / f"bayescomp_{case}_py.json").write_text(
            json.dumps(run(case, seeds), indent=1) + "\n", encoding="utf-8"
        )
        print(case, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CASES))
