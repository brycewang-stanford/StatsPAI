"""Second seed-replication study, StatsPAI side (parity round 2026-12-20,
package bayes2): sp.bayes_mvprobit and sp.smc_filter, with the models and
priors of ``_generate_bayes2_seedmc2_R.R``. Seeds 1e5 apart.

    STATSPAI_SKIP_RUST=1 python _generate_bayes2_seedmc2_py.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
K = 20
SEEDS = [100000 * k + 7 for k in range(1, K + 1)]
KPF, NP = 600, 200


def _summ(m):
    m = np.asarray(m, dtype=float)
    return [float(v) for v in m.mean(axis=0)], [float(v) for v in m.std(axis=0, ddof=1)]


def fit_mvp(seed, draws=10000, burnin=1000):
    d = pd.read_csv(HERE / "bayes2_seedmc2_data.csv")
    # the default prior is bayesm's: N(0, 100 I), InvWishart(M + 3, (M + 3) I)
    return sp.bayes_mvprobit(
        ["y1 ~ x", "y2 ~ x"], d, draws=draws, burnin=burnin, seed=seed
    )


def pf_loglik(seed, n_particles=NP):
    y = pd.read_csv(HERE / "bayes2_seedmc2_data.csv")["obs"].to_numpy()[:100]
    out = sp.smc_filter(
        y,
        init=lambda rng, n: rng.normal(0, 0.5 / np.sqrt(1 - 0.64), n),
        transition=lambda rng, x, t: 0.8 * x + 0.5 * rng.normal(size=x.shape),
        log_obs=lambda y_t, x, t: -0.5 * np.log(2 * np.pi) - 0.5 * (y_t - x[:, 0]) ** 2,
        n_particles=n_particles,
        resampling="systematic",
        ess_threshold=1.0,
        seed=seed,
    )
    return float(out.log_likelihood)


def one(seed):
    warnings.simplefilter("ignore")
    f = fit_mvp(seed)
    return list(f.draws.columns), *_summ(f.draws)


def main():
    # one chain after the other: the machine is shared
    done = [one(seed) for seed in SEEDS]
    ll = [pf_loglik(100000 * k + 7) for k in range(1, KPF + 1)]
    out = {
        "versions": {"statspai": sp.__version__, "numpy": np.__version__},
        "design": {"K": K, "seeds": SEEDS},
        "mvp": {
            "names": done[0][0],
            "mean": [d[1] for d in done],
            "sd": [d[2] for d in done],
        },
        "pf": {"K": KPF, "n_particles": NP, "loglik": ll},
    }
    (HERE / "bayes2_seedmc2_py.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
