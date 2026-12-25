"""``sp.front_door`` with a continuous mediator: the exact integral.

The reference is the front-door formula in base R ``lm`` and ``glm``
(``_fixtures/_generate_front_door_continuous_R.R``) on the same bytes. The
integral over the mediator was simulated before 1.64.0.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "front_door_continuous_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FX / "front_door_continuous.csv")


@pytest.mark.parametrize("integrate_by", ["marginal", "conditional"])
@pytest.mark.parametrize("model", ["by_arm", "additive"])
@pytest.mark.parametrize(
    "key,covariates", [("none", None), ("x", ["x"]), ("xw", ["x", "w"])]
)
def test_front_door_continuous_mediator(data, key, covariates, model, integrate_by):
    fit = sp.front_door(
        data,
        y="y",
        treat="d",
        mediator="m",
        covariates=covariates,
        outcome_model=model,
        integrate_by=integrate_by,
        n_boot=2,
    )
    assert fit.estimate == pytest.approx(R[f"{key}_{model}"], rel=1e-9)


def test_estimate_does_not_depend_on_the_seed(data):
    kw = dict(y="y", treat="d", mediator="m", covariates=["x"], n_boot=2)
    a, b = (sp.front_door(data, seed=s, **kw).estimate for s in (1, 2))
    assert a == b


def test_n_mc_is_deprecated(data):
    kw = dict(y="y", treat="d", mediator="m", n_boot=2, seed=0)
    with pytest.warns(DeprecationWarning, match="n_mc"):
        old = sp.front_door(data, n_mc=50, **kw)
    assert old.estimate == sp.front_door(data, **kw).estimate
