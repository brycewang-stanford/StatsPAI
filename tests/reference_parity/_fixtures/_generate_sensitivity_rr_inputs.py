"""Inputs of the sp.sensitivity_rr vs R HonestDiD fixture.

Step 1 of 2 (then ``Rscript _generate_sensitivity_rr_R.R``): writes
``sensitivity_rr_inputs.json`` with each case's event-study coefficients
(the omitted reference period excluded, HonestDiD's pre-then-post layout),
their joint covariance and the target weights ``l_vec``.

Cases:
  es80      sp.event_study on the panel of the sp.sensitivity_rr docstring
            (80 units, 8 periods, window (-4, 3)): 3 pre / 4 post, the
            covariance the estimator reports, target = mean of post periods
            (the ATT sp.event_study reports)
  es80_e0   the same event study, target = the on-impact period
  corr33    did_synth_honest_es.csv (3 pre / 3 post, correlated), mean target
  corr42    4 pre / 2 post, AR(1)-type covariance, mean target
"""

import json
import pathlib
import warnings

import numpy as np
import pandas as pd

import statspai as sp
from statspai.did._flci import event_study_moments

HERE = pathlib.Path(__file__).parent


def _es80():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        cohort = 4 if i < 40 else np.nan
        for t in range(8):
            post = i < 40 and t >= 4
            y = 0.3 * t + (2.0 if post else 0.0) + (i % 5) + rng.normal()
            rows.append((i, t, cohort, y))
    df = pd.DataFrame(rows, columns=["id", "t", "cohort", "y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = sp.event_study(
            df, y="y", treat_time="cohort", time="t", unit="id", window=(-4, 3)
        )
    b, S, times = event_study_moments(es)
    return b, S, times, float(es.estimate)


def _ar1(n, rho, sd):
    i = np.arange(n)
    return rho ** np.abs(i[:, None] - i[None, :]) * np.outer(sd, sd)


b80, S80, t80, att80 = _es80()
npre80 = int((t80 < 0).sum())
npost80 = int((t80 >= 0).sum())
assert np.isclose(att80, b80[t80 >= 0].mean(), rtol=1e-12)
es_csv = pd.read_csv(HERE / "did_synth_honest_es.csv")

cases = {
    "es80": dict(b=b80, S=S80, npre=npre80, npost=npost80,
                 l=np.full(npost80, 1.0 / npost80)),
    "es80_e0": dict(b=b80, S=S80, npre=npre80, npost=npost80,
                    l=np.r_[1.0, np.zeros(npost80 - 1)]),
    "corr33": dict(b=es_csv["betahat"].to_numpy(),
                   S=es_csv[[f"s{k}" for k in range(6)]].to_numpy(),
                   npre=3, npost=3, l=np.full(3, 1.0 / 3.0)),
    "corr42": dict(b=np.array([0.03, -0.01, 0.02, -0.015, 0.2, 0.25]),
                   S=_ar1(6, 0.5, np.array([.02, .02, .02, .02, .05, .06])),
                   npre=4, npost=2, l=np.array([0.5, 0.5])),
}
out = {
    k: {
        "betahat": np.asarray(c["b"], float).tolist(),
        "sigma": np.asarray(c["S"], float).tolist(),
        "npre": int(c["npre"]),
        "npost": int(c["npost"]),
        "l_vec": np.asarray(c["l"], float).tolist(),
    }
    for k, c in cases.items()
}
out["_provenance"] = {"statspai": sp.__version__, "es80_att": att80}
(HERE / "sensitivity_rr_inputs.json").write_text(
    json.dumps(out, indent=1), encoding="utf-8"
)
