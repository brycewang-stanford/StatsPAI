"""Seed-replication study of sp.causal_impact(method="bsts") against R bsts
with the model CausalImpact 1.4.1 builds, and Stata causalimpact
(2026-12-22). StatsPAI side:

    STATSPAI_SKIP_RUST=1 python _generate_causal_impact_bsts_py.py [case ...]

Protocol, written before either side was run on these data:

* data: the three committed series of ``_generate_causal_impact_bsts_data.py``
  (``ll`` no control series, ``reg2`` two, ``ss6`` six with selection active);
* K = 20 runs per side, seeds 1000 + 100000 k, k = 1..20; niter = 10000 per
  run; burn-in by ``SuggestBurn(0.1, .)`` on the StatsPAI and R sides (R:
  ``CausalImpact:::CompilePosteriorInferences`` on a ``bsts`` fit built as
  ``CausalImpact:::ConstructModel`` builds it, with the seed varied), by the
  documented default ``0.1 * niter`` on the Stata side;
* compared, per run: the Average row of the summary table (absolute effect:
  posterior mean, sd, lower and upper limits; relative effect: mean and sd;
  the tail-area probability p), the posterior mean and sd of sigma_obs and
  sigma_level and of every regression coefficient (model-averaged, zero when
  excluded, standardised scale, intercept excluded: bsts folds it into the
  level), and every covariate's posterior inclusion probability (``ss6``);
* Stata reports sigma_obs and sigma_level in the units of the response (checked
  on a toy series before the study: they scale with y, the coefficients do
  not) and only their posterior means; they are divided by the pre-period
  sample sd of y. Its coefficient means and sds are ``e(b)`` and the root of
  the diagonal of ``e(V)``, its inclusion probabilities ``e(inclusion)[., 1]``;
* margins: posterior means within 0.1 posterior standard deviations (the
  reference's average over runs); the interval limits within 0.1 times the
  posterior sd of the absolute effect; probabilities (p and the inclusion
  probabilities) are posterior means of an indicator, so within 0.1 times
  sqrt(q (1 - q)) with q the reference's average; log ratio of the posterior
  standard deviations within 0.1 in absolute value;
* decision: two one-sided tests at 5 percent, Welch degrees of freedom, the
  runs of a side being independent replicates. Every quantity of every case
  has to pass, separately against R and against Stata;
* a failure is investigated and reported; the margins, seeds and number of
  runs are not touched. At most one fresh study (new seeds 7 + 100000 k) after
  a sampler fix, with the first failure recorded.

Seasonal component (added 2026-12-24, same protocol, written before the runs):
cases ``sea7`` (``nseasons = 7``) and ``sea4d3`` (``nseasons = 4,
season.duration = 3``), with the posterior mean and sd of sigma_seasonal among
the quantities; against R only (Stata ``causalimpact`` was not run on them).

Outcome of the seasonal runs: every quantity passes except the posterior mean
of sigma_seasonal in ``sea7`` (gap 0.05 posterior sd, bound 0.146). The chain
mixes slowly in it on both sides (between-run sd 0.17 posterior sd), so 20 runs
of 10000 cannot settle a 0.1 margin. No rerun. The posterior itself, computed
by quadrature in test_causal_impact_bsts_seasonal.py, has mean 0.09212; the
averages are 0.0914 (StatsPAI) and 0.0934 (R), 0.5 and 0.9 standard errors
from it.

Not graded (S screen): one run of each side at the package defaults (R
``CausalImpact()`` itself, niter = 1000), reported in posterior sds.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
K = int(os.environ.get("CI_BSTS_K", "20"))
SEEDS = [
    int(os.environ.get("CI_BSTS_SEED0", "1000")) + 100000 * k for k in range(1, K + 1)
]
NITER = int(os.environ.get("CI_BSTS_NITER", "10000"))
CASES = {"ll": 61, "reg2": 71, "ss6": 71, "sea7": 85, "sea4d3": 73}
SEASON = {"sea7": (7, 1), "sea4d3": (4, 3)}


def load(case: str) -> pd.DataFrame:
    return pd.read_csv(HERE / f"ci_bsts_{case}.csv", float_precision="round_trip")


def fit(case: str, seed: int, niter: int = NITER):
    import statspai as sp

    d = load(case)
    cov = [c for c in d.columns if c not in ("t", "y")] or None
    s, dur = SEASON.get(case, (None, 1))
    return sp.causal_impact(
        d,
        y="y",
        time="t",
        intervention_time=CASES[case],
        covariates=cov,
        method="bsts",
        niter=niter,
        seed=seed,
        n_seasons=s,
        season_duration=dur,
    )


def quantities(res, case: str):
    """(name -> posterior mean, name -> posterior sd or None)."""
    mi = res.model_info
    s = mi["summary"].loc["Average"]
    mean = {
        "abs_effect": s["AbsEffect"],
        "abs_effect_lower": s["AbsEffect.lower"],
        "abs_effect_upper": s["AbsEffect.upper"],
        "rel_effect": s["RelEffect"],
        "p": s["p"],
    }
    sd = {"abs_effect": s["AbsEffect.sd"], "rel_effect": s["RelEffect.sd"]}
    burn = mi["burnin"]
    for k in ("sigma_obs", "sigma_level", "sigma_season"):
        if k not in mi["draws"]:
            continue
        v = np.asarray(mi["draws"][k])[burn:]
        mean[k], sd[k] = v.mean(), v.std(ddof=1)
    beta = np.asarray(mi["draws"]["beta"])[burn:]
    for j, name in enumerate(mi["draws"]["beta_names"]):
        if name == "(Intercept)":
            continue
        mean[f"beta[{name}]"] = beta[:, j].mean()
        sd[f"beta[{name}]"] = beta[:, j].std(ddof=1)
        if case == "ss6":
            mean[f"pip[{name}]"] = (beta[:, j] != 0).mean()
    return mean, sd


def main(argv) -> None:
    import warnings

    from statspai.exceptions import ConvergenceWarning

    want = argv or list(CASES)
    for case in want:
        means, sds = [], []
        for seed in SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m, s = quantities(fit(case, seed), case)
            means.append(m)
            sds.append(s)
        names = list(means[0])
        out = {
            "design": {"K": K, "seeds": SEEDS, "niter": NITER},
            "names": names,
            "mean": [[float(m[n]) for n in names] for m in means],
            "sd": [[float(s[n]) if n in s else None for n in names] for s in sds],
        }
        tag = os.environ.get("CI_BSTS_TAG", "")
        (HERE / f"ci_bsts_{case}{tag}_py.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8"
        )
        print(case, "done")


if __name__ == "__main__":
    main(sys.argv[1:])
