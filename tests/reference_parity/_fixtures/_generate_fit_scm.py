"""dowhy.gcm on a linear and a nonlinear additive model, run as a black
box, for tests/reference_parity/test_fit_scm_dowhy_parity.py.

Needs dowhy. Writes fit_scm_dowhy.json beside this file.
"""

import json
import warnings
from importlib.metadata import version
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import gcm
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings("ignore")
gcm.config.disable_progress_bars()
gcm.util.general.set_random_seed(0)

rng = np.random.default_rng(3)
n = 400


def draw(shift, slope):
    z = rng.normal(size=n)
    x = 0.8 * z + rng.laplace(size=n) + shift
    m = slope * x + rng.normal(size=n)
    y = 2 * m - z + 0.7 * x + rng.standard_t(6, size=n)
    return pd.DataFrame({"z": z, "x": x, "m": m, "y": y}).round(4)


def fitted(data, regressor):
    g = nx.DiGraph([("z", "x"), ("x", "m"), ("m", "y"), ("z", "y"), ("x", "y")])
    c = gcm.InvertibleStructuralCausalModel(g)
    c.set_causal_mechanism("z", gcm.EmpiricalDistribution())
    for v in "xmy":
        c.set_causal_mechanism(
            v, gcm.AdditiveNoiseModel(gcm.ml.SklearnRegressionModel(regressor()))
        )
    gcm.fit(c, data)
    return c


old, new = draw(0.0, 0.5), draw(1.0, 1.2)
rows = old.iloc[:4].copy()
rows.iloc[0] = [0.0, 6.0, 3.0, 12.0]
square = lambda: make_pipeline(PolynomialFeatures(2), LinearRegression())  # noqa: E731
out = {
    "versions": {p: version(p) for p in ("dowhy", "scikit-learn")},
    "old": old.to_dict("list"),
    "new": new.to_dict("list"),
    "rows": rows.to_dict("list"),
    "counterfactual": {},
}
for name, reg in (("linear", LinearRegression), ("square", square)):
    c = fitted(old, reg)
    out["counterfactual"][name] = {
        "set": gcm.counterfactual_samples(
            c, {"x": lambda v: np.array(1.5)}, observed_data=rows
        ).to_dict("list"),
        "shift": gcm.counterfactual_samples(
            c,
            {"x": lambda v: v + 1, "m": lambda v: np.array(0.2)},
            observed_data=rows,
        ).to_dict("list"),
    }
c = fitted(old, LinearRegression)


def averaged(f, repeats):
    """Mean over calls of a Monte Carlo routine, and its standard error."""
    draws = [
        {str(k): np.asarray(v, float) for k, v in f().items()} for _ in range(repeats)
    ]
    return {
        k: {
            "mean": np.mean([d[k] for d in draws], axis=0).tolist(),
            "se": (
                np.std([d[k] for d in draws], axis=0, ddof=1) / repeats**0.5
            ).tolist(),
        }
        for k in draws[0]
    }


out["arrow_strength"] = averaged(
    lambda: {
        k[0]: v
        for k, v in gcm.arrow_strength(
            c, "y", difference_estimation_func=lambda a, b: np.var(b) - np.var(a)
        ).items()
    },
    10,
)
out["anomaly_scores"] = averaged(lambda: gcm.anomaly_scores(c, rows), 5)
out["attribute_anomalies"] = averaged(
    lambda: gcm.attribute_anomalies(
        c, "y", rows.iloc[:2], num_distribution_samples=5000
    ),
    10,
)
# distribution_change() first drops the mechanisms whose change is not
# significant; the version on two fitted graphs does not.
c_new = fitted(new, LinearRegression)
out["distribution_change"] = averaged(
    lambda: gcm.distribution_change_of_graphs(
        c,
        c_new,
        "y",
        difference_estimation_func=lambda a, b: np.mean(b) - np.mean(a),
        num_samples=5000,
    ),
    20,
)
Path(__file__).with_name("fit_scm_dowhy.json").write_text(
    json.dumps(out), encoding="utf-8"
)
