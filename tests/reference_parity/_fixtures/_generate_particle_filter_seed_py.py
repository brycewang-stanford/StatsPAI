"""StatsPAI side of the ``sp.particle_filter`` seed study, and its data.
Plan and margins: ``test_particle_filter_pomp_equivalence.py`` (written
before either side was run).

Writes ``particle_filter_design.json`` (the two streams, read by the R
script) and ``particle_filter_seed_py.json``: for every statistic and time
the mean and the SD over 600 runs, and the 600 log-likelihood estimates.

    python tests/reference_parity/_fixtures/_generate_particle_filter_seed_py.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

import statspai as sp

HERE = Path(__file__).resolve().parent
K, N_PART, T = 600, 500, 12


def design() -> dict:
    rng = np.random.default_rng(20261220)
    se = np.round(rng.uniform(0.2, 0.6, T), 3)
    walk = 0.4 + np.cumsum(rng.normal(0, 0.15, T))
    x, path = 0.7, []
    for _ in range(T):
        x = 0.9 * x + 0.5 * np.sin(x) + rng.normal(0, 0.3)
        path.append(x)
    return {
        "gauss": {
            "y": np.round(walk + se * rng.normal(size=T), 4).tolist(),
            "se": se.tolist(),
            "prior_mean": 0.0,
            "prior_var": 1.0,
            "process_sd": 0.15,
        },
        "nonlin": {
            "y": np.round(path + se * rng.standard_t(4, T), 4).tolist(),
            "se": se.tolist(),
        },
    }


def nonlinear() -> dict:
    return dict(
        prior_sampler=lambda rng, n: rng.lognormal(-0.5, 0.5, n),
        transition_sampler=lambda p, rng: (
            0.9 * p + 0.5 * np.sin(p) + rng.normal(0.0, 0.3, p.size)
        ),
        observation_log_pdf=lambda y, p, s: stats.t.logpdf((y - p) / s, 4) - np.log(s),
    )


def main() -> None:
    path = HERE / "particle_filter_design.json"
    path.write_text(json.dumps(design()) + "\n", encoding="utf-8")
    des = json.loads(path.read_text(encoding="utf-8"))
    out: dict = {"statspai": sp.__version__, "runs": K, "particles": N_PART}
    for model in ("gauss", "nonlin"):
        d = des[model]
        keys = ("prior_mean", "prior_var", "process_sd")
        kw = nonlinear() if model == "nonlin" else {k: d[k] for k in keys}
        out[model] = {}
        for setting, threshold in (("always", 1.0), ("default", 0.5)):
            fits = [
                sp.particle_filter(
                    d["y"],
                    d["se"],
                    n_particles=N_PART,
                    ess_resample_threshold=threshold,
                    random_state=1000 + 100_000 * k,
                    **kw,
                )
                for k in range(1, K + 1)
            ]
            parts = {
                "mean": np.array([f.posterior_mean for f in fits]),
                "sd": np.array([f.posterior_sd for f in fits]),
                "lower": np.array([f.posterior_ci[:, 0] for f in fits]),
                "upper": np.array([f.posterior_ci[:, 1] for f in fits]),
            }
            out[model][setting] = {
                name: [v.mean(axis=0).tolist(), v.std(axis=0, ddof=1).tolist()]
                for name, v in parts.items()
            }
            if setting == "always":
                out[model]["loglik"] = [f.diagnostics["log_likelihood"] for f in fits]
    (HERE / "particle_filter_seed_py.json").write_text(
        json.dumps(out) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
