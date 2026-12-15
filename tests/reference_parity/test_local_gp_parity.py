"""sp.local_gp against laGP::aGP on the same bytes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "local_gp_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "local_gp_R_data.csv")
NEW = pd.DataFrame(R["new"])


def _fit(**kwargs):
    return sp.local_gp(DATA, "y", ["a", "b"], scale=False, demean=False, **kwargs)


@pytest.mark.parametrize("case", ["alc", "nn", "alc_nugget", "nn_nugget"])
def test_local_designs_and_predictions(case):
    ref = R[case]
    fit = _fit(
        design=ref["method"],
        end=ref["end"],
        nugget="estimate" if case.endswith("nugget") else 1e-4,
    )
    design = np.sort(fit.local_design(NEW), axis=1) + 1
    assert np.array_equal(design, np.array(ref["design"]))
    got = fit.predict_table(NEW)
    # laGP stops its search for the mode at a step of sqrt(machine epsilon) and
    # alternates between d and g, so its parameters are good to about five
    # digits; at equal parameters the predictions agree to rounding (below).
    np.testing.assert_allclose(got["lengthscale"], ref["d"], rtol=3e-5)
    np.testing.assert_allclose(got["nugget"], ref["g"], rtol=3e-5)
    np.testing.assert_allclose(got["prediction"], ref["mean"], rtol=1e-6)
    np.testing.assert_allclose(got["sd"] ** 2, ref["var"], rtol=3e-6)


def test_predictions_at_equal_parameters():
    from statspai.ml.local_gp import _Local

    X, z = DATA[["a", "b"]].to_numpy(), DATA["y"].to_numpy()
    for case in ("alc", "alc_nugget"):
        ref = R[case]
        for i, at in enumerate(NEW.to_numpy()):
            rows = np.array(ref["design"][i]) - 1
            d, g = ref["d"][i], ref["g"][i]
            _, a, phi = _Local(X[rows], z[rows]).solve(d, g)
            k = np.exp(-((X[rows] - at) ** 2).sum(axis=1) / d)
            np.testing.assert_allclose(k @ a, ref["mean"][i], rtol=1e-9)


def test_priors_are_those_of_darg_and_garg():
    fit = _fit(nugget="estimate")
    for mine, ref in (
        (fit.lengthscale, R["lengthscale"]),
        (fit.nugget, R["nugget"]),
    ):
        for a, b in (("start", "start"), ("min", "min"), ("max", "max")):
            np.testing.assert_allclose(mine[a], ref[b], rtol=1e-12)
        np.testing.assert_allclose(
            [mine["prior_shape"], mine["prior_rate"]], ref["ab"], rtol=1e-10
        )
