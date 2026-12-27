"""The draws of sp.importance_sampling that R reweighs (see the .R generator)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import statspai as sp

HERE = Path(__file__).parent
PROPOSAL = {
    "mean": [0.4, 0.6, 0.9],
    "cov": [[0.02, 0.002, 0.0], [0.002, 0.02, 0.001], [0.0, 0.001, 0.01]],
}
CASES = {
    "plain": dict(adapt=0, dof=5.0, inflate=1.2, smooth=False),
    "smooth": dict(adapt=0, dof=7.0, inflate=0.8, smooth=True),
    "adapted": dict(adapt=1, dof=5.0, inflate=1.2, smooth=False),
}


def logpost(theta, data):
    a, b, s = theta["a"], theta["b"], theta["s"]
    return float(
        stats.norm.logpdf(data["y"], a + b * data["x"], s).sum()
        + stats.norm.logpdf([a, b], 0.0, 5.0).sum()
        - s / 2.0
    )


def run(data, name):
    return sp.importance_sampling(
        logpost,
        {"a": 0.4, "b": 0.6, "s": 0.9},
        data,
        bounds={"s": (0.0, np.inf)},
        proposal=PROPOSAL,
        draws=600,
        seed=3,
        **CASES[name],
    )


if __name__ == "__main__":
    frame = pd.read_csv(HERE / "opt27_bayes_closed.csv")
    out = {}
    for case, options in CASES.items():
        fit = run(frame, case)
        out[case] = dict(
            draws=fit.draws.to_numpy().tolist(),
            mean=np.asarray(fit.proposal["mean"]).tolist(),
            cov=np.asarray(fit.proposal["cov"]).tolist(),
            **options,
        )
    path = HERE / "opt27_bayes_closed_is.json"
    path.write_text(json.dumps(out) + "\n", encoding="utf-8")
