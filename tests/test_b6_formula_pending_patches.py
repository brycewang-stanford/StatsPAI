"""Tests that pass once the logit_probit.py and _ldv_models.py patches of
the batch-6 "formula" report are applied (they fail on the tree without
them). Move into tests/ after applying the patches."""

from __future__ import annotations

import gc
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

FIX = Path(__file__).parent / "reference_parity" / "_fixtures"
DATA = pd.read_csv(FIX / "b6_formula_fit_state_data.csv")
R = json.loads((FIX / "b6_formula_fit_state_R.json").read_text(encoding="utf-8"))


def test_logit_poly_ns_predict_matches_r_glm():
    d = DATA.assign(hi=(DATA.mpg > DATA.mpg.median()).astype(int))
    fit = sp.logit("hi ~ poly(hp, 2) + ns(wt, df=3)", data=d.loc[d.train == 1].copy())
    gc.collect()
    # R glm(epsilon = 1e-14) and sp.logit's Newton both converge to the MLE;
    # 1e-7 covers sp.logit's stopping rule, not the design (exact)
    np.testing.assert_allclose(
        fit.params.to_numpy(), R["logit_poly_ns"]["coef"], rtol=1e-7
    )
    p = np.asarray(fit.predict(data=d.loc[d.train == 0]))
    np.testing.assert_allclose(p, R["logit_poly_ns"]["test"], rtol=1e-6)
    again = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(
        np.asarray(again.predict(data=d.loc[d.train == 0])), p
    )


def test_tobit_margins_at_counterfactual_center_equal_precentred():
    """center(x) evaluated with the estimation mean at at(x=2): the same as
    the model on a pre-centred column (identity)."""
    rng = np.random.default_rng(2)
    n = 400
    x = rng.normal(1, 1, n)
    z = rng.normal(size=n)
    d = pd.DataFrame(
        {"x": x, "z": z, "y": np.maximum(0.5 + x + 0.5 * z + rng.normal(size=n), 0)}
    )
    d["xc"] = d.x - d.x.mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.tobit("y ~ center(x) + z", data=d, ll=0)
        b = sp.tobit("y ~ xc + z", data=d, ll=0)
        ma = sp.margins(a, data=d, at={"x": 2.0}, predict="ystar(0,.)")
        mb = sp.margins(b, data=d, at={"xc": 2.0 - d.x.mean()}, predict="ystar(0,.)")
    np.testing.assert_allclose(
        ma["dy/dx"].to_numpy(), mb["dy/dx"].to_numpy(), rtol=1e-8
    )
    np.testing.assert_allclose(ma["se"].to_numpy(), mb["se"].to_numpy(), rtol=1e-6)
