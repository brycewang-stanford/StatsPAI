"""CV+ intervals and class sets of MAPIE (BSD-3), for given folds.

Run outside the repository's environment:
    uvx --with mapie==1.6.0 --with pandas python _generate_cv_plus_mapie.py
Data: marginaleffects_data.csv (rows 1-60 fitted, 341-400 predicted). The
fold of each training row is stored, so that both sides leave out the same
rows; R marginaleffects' "conformal_cv+" centres the interval on the full
fit instead, which is not the CV+ of Barber et al. (2021).
"""

import json
from pathlib import Path

import mapie
import numpy as np
import pandas as pd
import sklearn
from mapie.classification import CrossConformalClassifier
from mapie.regression import CrossConformalRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import PredefinedSplit

here = Path(__file__).parent
d = pd.read_csv(here / "marginaleffects_data.csv")
train, new = d[:60], d[340:]
fold = np.random.default_rng(7).permutation(np.arange(60) % 6)
out = {
    "versions": {"mapie": mapie.__version__, "sklearn": sklearn.__version__},
    "fold": fold.tolist(),
}
X, Z = train[["x", "b"]], new[["x", "b"]]
for name, folds in (("folds6", fold), ("loo", np.arange(60))):
    reg = CrossConformalRegressor(
        LinearRegression(),
        confidence_level=0.8,
        method="plus",
        cv=PredefinedSplit(folds),
    ).fit_conformalize(X, train["yc"])
    _, ends = reg.predict_interval(Z)
    out[name] = {"low": ends[:, 0, 0].tolist(), "high": ends[:, 1, 0].tolist()}
clf = CrossConformalClassifier(
    LogisticRegression(C=1.0, tol=1e-12, max_iter=10000),
    confidence_level=0.8,
    conformity_score="lac",
    cv=PredefinedSplit(fold),
).fit_conformalize(train[["x", "z", "cnt"]], train["g"])
_, sets = clf.predict_set(new[["x", "z", "cnt"]], agg_scores="crossval")
out["sets"] = [" ".join(str(c) for c in np.flatnonzero(s)) for s in sets[:, :, 0]]
(here / "cv_plus_mapie.json").write_text(json.dumps(out), encoding="utf-8")
