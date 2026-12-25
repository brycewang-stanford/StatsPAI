"""Options that only fixed-effects forests read are refused elsewhere.

They used to be ignored: ``sp.rate(forest, cluster=...)`` on an ordinary
forest returned the unclustered standard error without a word.
"""

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def forest():
    rng = np.random.default_rng(42)
    n = 400
    X = rng.normal(size=(n, 3))
    T = rng.binomial(1, 0.5, size=n)
    Y = X[:, 1] + (1.0 + X[:, 0]) * T + rng.normal(scale=0.5, size=n)
    return sp.causal_forest(Y=Y, T=T, X=X, n_estimators=50, random_state=0)


@pytest.mark.parametrize(
    "function, options, named",
    [
        ("rate", {"cluster": np.arange(400) % 20}, "cluster="),
        ("rate", {"members": np.zeros((400, 2))}, "members="),
        ("rate", {"variance": "forest"}, "variance="),
        ("rate", {"covariates": "auto"}, "covariates="),
        ("rate_split", {"cluster": np.arange(400) % 20}, "cluster="),
        ("rate_split", {"variance": "forest"}, "variance="),
        ("average_treatment_effect", {"variance": "bjs"}, "variance="),
        ("average_treatment_effect", {"covariates": "auto"}, "covariates="),
    ],
)
def test_an_option_the_forest_cannot_read_is_refused(forest, function, options, named):
    with pytest.raises(MethodIncompatibility, match=named):
        getattr(sp, function)(forest, **options)


def test_the_defaults_written_out_change_nothing(forest):
    plain = sp.average_treatment_effect(forest)
    spelled = sp.average_treatment_effect(forest, variance="forest", covariates="none")
    assert spelled["estimate"] == plain["estimate"]
    assert spelled["se"] == plain["se"]
