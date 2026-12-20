"""StatsPAI side of the ``sp.importance_sampling`` seed study. Plan and
margins: ``test_importance_sampling_cubature_equivalence.py`` (written before
this script was run). 40 seeds ``1000 + 100000 k`` per posterior at the
function's defaults. Writes ``importance_seed_py.json``.

    python tests/reference_parity/_fixtures/_generate_importance_seed_py.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent


def normal_loglik(p, d):
    y = d["x1"].to_numpy()
    z = (y - p["mu"]) / p["sigma"]
    const = 0.5 * y.size * np.log(2 * np.pi)
    return float(-y.size * np.log(p["sigma"]) - 0.5 * z @ z - const)


def logit_loglik(p, d):
    eta = p["a"] + p["g"] * d["x2"].to_numpy()
    return float(d["b"].to_numpy() @ eta - np.logaddexp(0.0, eta).sum())


CASES = {
    "normal": dict(
        logpost=normal_loglik,
        init={"mu": 0.0, "sigma": 1.0},
        priors={"mu": "normal(0, sd=5)", "sigma": "half_cauchy(0, 2)"},
        rows=None,
        fn=lambda p: p["mu"] * p["sigma"],
    ),
    "logit": dict(
        logpost=logit_loglik,
        init={"a": 0.0, "g": 0.0},
        priors={"a": "cauchy(0, 2.5)", "g": "cauchy(0, 2.5)"},
        rows=25,
        fn=lambda p: 1.0 / (1.0 + np.exp(-p["a"] - p["g"])),
    ),
}


def run(case: str, seed: int) -> dict:
    c = CASES[case]
    data = pd.read_csv(HERE / "bayes2_seedmc_data.csv").iloc[: c["rows"]]
    fit = sp.importance_sampling(
        c["logpost"], c["init"], data=data, priors=c["priors"], seed=seed
    )
    cols = ("mean", "sd", "mcse", "lower", "median", "upper")
    row = {k: fit.table[k].tolist() for k in cols}
    row["log_marginal_likelihood"] = fit.log_marginal_likelihood
    row["log_integral_mcse"] = fit.log_integral_mcse
    row["expect"] = fit.expect(c["fn"])[0]
    return row


def main() -> None:
    out: dict = {"statspai": sp.__version__}
    for case in CASES:
        out[case] = [run(case, 1000 + 100_000 * k) for k in range(1, 41)]
        print(case, "done", flush=True)
    (HERE / "importance_seed_py.json").write_text(
        json.dumps(out) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
