"""What the pyfixest backend reports, whichever pyfixest is installed.

pyfixest 0.60 is the newest version for Python 3.10. Its first stage was
clustered on the first variable only, and its ``feglm`` takes no weights.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def data():
    # six decimals, so that the file read by R holds the same numbers
    rng, n = np.random.default_rng(3), 600
    d = pd.DataFrame({"g": rng.integers(0, 30, n), "t": rng.integers(0, 20, n)})
    d["z"], d["z2"], e = rng.normal(size=(3, n)).round(6)
    u = e + rng.normal(size=30).round(6)[d["g"]] + rng.normal(size=20).round(6)[d["t"]]
    d["x"] = (d["z"] + 0.5 * d["z2"] + u).round(6)
    d["y"] = (d["x"] + u + rng.normal(size=n)).round(6)
    d["b"] = (d["y"] > 0).astype(int)
    d["w"] = 1 + d["t"] / 4
    return d


def _first_f(data, instruments, cluster, backend):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.feols(
            f"y ~ 1 | g | x ~ {instruments}",
            data,
            vcov={"CRV1": cluster},
            backend=backend,
        )
    return fit.diagnostics["First-stage F (x)"]


#: R fixest 0.14.0 on ``data``:
#: m <- feols(y ~ 1 | g | x ~ z, d, cluster = ~g + t); fitstat(m, "ivwald1")
FIXEST = {
    ("z", "g"): 307.629392717928,
    ("z", "g+t"): 1278.18718533257,
    ("z + z2", "g"): 188.97666664942,
    ("z + z2", "g+t"): 797.254429171373,
}


@pytest.mark.parametrize("backend", ["native", "pyfixest"])
@pytest.mark.parametrize("instruments, cluster", list(FIXEST))
def test_first_stage_f_matches_fixest(data, instruments, cluster, backend):
    got = _first_f(data, instruments, cluster, backend)
    assert got == pytest.approx(FIXEST[instruments, cluster], rel=1e-8)


@pytest.mark.parametrize("backend", ["auto", "pyfixest"])
def test_feglm_says_what_is_wrong_with_the_weights(data, backend):
    call = dict(family="logit", weights="w", backend=backend)
    with pytest.raises(MethodIncompatibility, match="1 negative"):
        bad = data.assign(w=data["w"].where(data.index != 3, -1.0))
        sp.feglm("b ~ x | g", bad, **call)
    with pytest.raises(DataInsufficient, match="no weight is positive"):
        sp.feglm("b ~ x | g", data.assign(w=0.0), **call)


@pytest.mark.parametrize("backend", ["auto", "pyfixest"])
@pytest.mark.parametrize("name", ["feols", "fepois"])
def test_so_do_feols_and_fepois(data, name, backend):
    call = dict(weights="w", backend=backend)
    with pytest.raises(MethodIncompatibility, match="1 negative"):
        bad = data.assign(w=data["w"].where(data.index != 3, -1.0))
        getattr(sp, name)("b ~ x | g", bad, **call)
    with pytest.raises(DataInsufficient, match="no weight is positive"):
        getattr(sp, name)("b ~ x | g", data.assign(w=0.0), **call)


def test_a_pyfixest_without_glm_weights_is_named(data, monkeypatch):
    import pyfixest

    fit = pyfixest.feglm

    def old(fml, data, family, vcov=None, **kwargs):
        return fit(fml=fml, data=data, family=family, vcov=vcov, **kwargs)

    monkeypatch.setattr(pyfixest, "feglm", old)
    with pytest.raises(MethodIncompatibility, match="cannot fit a weighted GLM"):
        sp.feglm("b ~ x", data, family="logit", weights="w", backend="pyfixest")


def test_super_learner_refuses_weights_that_are_all_zero(data):
    X = data[["x", "z"]].to_numpy()
    with pytest.raises(DataInsufficient, match="no sample_weight is positive"):
        sp.SuperLearner(n_folds=2).fit(X, data["y"], sample_weight=np.zeros(600))


@pytest.mark.parametrize("name", ["feols", "fepois", "feglm"])
def test_bad_weights_are_named_before_a_missing_pyfixest(data, name, monkeypatch):
    import statspai.fixest.wrapper as wrapper

    def absent():
        raise ImportError("pyfixest is not installed")

    monkeypatch.setattr(wrapper, "_check_pyfixest", absent)
    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: False)
    extra = {"family": "logit"} if name == "feglm" else {}
    with pytest.raises(DataInsufficient, match="no weight is positive"):
        getattr(sp, name)("b ~ x | g", data.assign(w=0.0), weights="w", **extra)
