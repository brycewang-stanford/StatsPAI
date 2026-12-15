"""``vcov=`` and ``cluster=`` that ask for different variances are refused.

The fit took ``vcov=`` and dropped the clustering without a word. R fixest
refuses the pair: "You cannot use the argument 'vcov' in combination with
'cluster'".
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "id": np.repeat(range(40), 10),
            "t": [*range(10)] * 40,
        }
    )
    d["y"] = d.x + rng.normal(size=40)[d.id] + rng.normal(size=n)
    d["k"] = rng.poisson(np.exp(0.2 * d.x))
    d["b"] = (d.y > 0).astype(int)
    return d


FITS = {
    "feols": lambda d, **kw: sp.feols("y ~ x | t", d, **kw),
    "fepois": lambda d, **kw: sp.fepois("k ~ x | t", d, **kw),
    "feglm": lambda d, **kw: sp.feglm("b ~ x", d, family="logit", **kw),
}


@pytest.mark.parametrize("name", list(FITS))
@pytest.mark.parametrize("vcov", ["iid", "hetero", {"CRV1": "t"}])
def test_conflicting_pair_is_refused(df, name, vcov):
    with pytest.raises(MethodIncompatibility, match="both given"):
        FITS[name](df, vcov=vcov, cluster="id")


@pytest.mark.parametrize("name", list(FITS))
def test_a_vcov_that_names_the_same_cluster_is_kept(df, name):
    fit = FITS[name]
    alone = fit(df, cluster="id").std_errors["x"]
    assert fit(df, vcov={"CRV1": "id"}, cluster="id").std_errors["x"] == alone
    assert alone != fit(df, vcov="iid").std_errors["x"]


def test_hac_and_cluster(df):
    kw = {"vcov_kwargs": {"time_id": "t", "panel_id": "id", "lag": 1}}
    with pytest.raises(MethodIncompatibility, match="both given"):
        sp.feols("y ~ x", df, vcov="DK", cluster="id", **kw)
