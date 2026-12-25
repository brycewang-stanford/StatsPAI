"""Count models against Stata 18: distributions, links, variances, weights.

``sp.count_reg``, ``sp.gpoisson``, ``sp.gnbreg``, ``sp.cpoisson`` and
``sp.bivariate_count`` for option values that no earlier comparison used.
``_fixtures/_generate_option_values_counts_Stata.do`` runs ``gnbreg`` and
``cpoisson``; the other likelihoods are written there from the published
probability functions, maximised by ``ml`` and finished with Newton steps.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "option_values_counts_Stata.csv", skipinitialspace=True)
X = "x1 + x2"
VARIANCES = {
    "oim": {},
    "opg": {"vce": "opg"},
    "robust": {"vce": "robust"},
    "cluster": {"vce": "cluster id"},
    "fw": {"weights": "fw", "weights_as": "frequency"},
    "pw": {"weights": "pw", "weights_as": "sampling"},
}
# ancillary parameters: the generator's /a1 and /a2
ANCILLARY = {
    "poisson": [],
    "nb2": ["lnalpha"],
    "nb1": ["lndelta"],
    "nbp": ["P", "lntheta"],
    "gpoisson": ["atanhdelta"],
    "pig": ["lnalpha"],
    "famoye": ["lnphim1", "lntheta"],
    "waring": ["lnrhom2", "lnk"],
}
DISTS = list(ANCILLARY)
MEAN = {"mean": "", "inflate": "inflate:"}


def _data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "b7_count_data.csv")
    n = np.arange(1, len(d) + 1)
    return d.assign(fw=1 + n % 3, pw=0.5 + (n % 7) / 4)


def _outcome(dist: str) -> str:
    return {"famoye": "yf", "waring": "yw", "poisson": "b1"}.get(dist, "yg")


def _compare(fit, key: str, eqs: dict, *dists: str) -> None:
    """``eqs`` gives our prefix for each of Stata's equations."""
    ref = STATA[STATA["key"] == key].set_index("coef")
    assert "ERROR" not in ref.index and len(ref) > 0
    ll = ref["b"]["ll"]
    ref = ref.drop(index="ll")
    names = {"/dep": "atanhrho"}
    if "shock:x1" not in ref.index:
        names["shock:_cons"] = "lnshock"
    if len(dists) == 1:
        names.update({f"/a{j}": a for j, a in enumerate(ANCILLARY[dists[0]], 1)})
    for i, dist in enumerate(dists, 1):
        for j, a in enumerate(ANCILLARY[dist], 1):
            names[f"/m{i}a{j}"] = eqs.get(f"mean{i}", "") + a
    ours = []
    for name in ref.index:
        eq, _, term = name.rpartition(":")
        term = term.replace("_cons", "Intercept")
        ours.append(names[name] if name in names else eqs[eq] + term)
    assert sorted(ours) == sorted(fit.params.index)
    params, errors = fit.params[ours].to_numpy(), fit.std_errors[ours]
    scale = np.maximum(ref["b"].abs(), ref["se"]).to_numpy()
    gap = (params - ref["b"].to_numpy()) / scale
    np.testing.assert_allclose(gap, 0, atol=1e-6)
    np.testing.assert_allclose(errors, ref["se"], rtol=1e-6)
    stats = fit.diagnostics
    ours_ll = stats.get("Log-Likelihood", stats.get("log_likelihood"))
    assert ours_ll == pytest.approx(ll, rel=1e-10)


@pytest.mark.parametrize("vce", list(VARIANCES))
def test_gpoisson(vce):
    _compare(
        sp.gpoisson(f"y ~ {X}", data=_data(), **VARIANCES[vce]),
        f"gp_{vce}",
        MEAN,
        "gpoisson",
    )


@pytest.mark.parametrize("vce", ["oim", "opg", "robust", "cluster", "fw"])
def test_gnbreg(vce):
    fit = sp.gnbreg(f"yg ~ {X}", data=_data(), lnalpha=["z1"], **VARIANCES[vce])
    _compare(fit, f"gn_{vce}", {"yg": "", "lnalpha": "lnalpha:"})


@pytest.mark.parametrize("vce", list(VARIANCES))
def test_cpoisson(vce):
    fit = sp.cpoisson(f"y ~ {X}", data=_data(), ul=5, **VARIANCES[vce])
    _compare(fit, f"cp_{vce}", {"y": "", **MEAN})


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog", "loglog"])
@pytest.mark.parametrize("key,dist", [("zg", "gpoisson"), ("zn", "nb2")])
def test_inflation_links(key, dist, link):
    fit = sp.count_reg(
        f"yz ~ {X}", data=_data(), dist=dist, inflate=["z1"], inflate_link=link
    )
    _compare(fit, f"{key}_{link}", MEAN, dist)


@pytest.mark.parametrize("vce", ["oim", "robust", "fw"])
@pytest.mark.parametrize("dist", DISTS[1:])
def test_right_censored_counts(dist, vce):
    fit = sp.count_reg(
        f"{_outcome(dist)} ~ {X}",
        data=_data(),
        dist=dist,
        censor=(None, 15 if dist == "famoye" else 6),
        **VARIANCES[vce],
    )
    _compare(fit, f"ce_{dist}" + ("" if vce == "oim" else f"_{vce}"), MEAN, dist)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("dist", ["poisson", "nb2"])
def test_heaping_in_an_interval(dist, width):
    fit = sp.count_reg(
        f"yh ~ {X}",
        data=_data(),
        dist=dist,
        heap=[5],
        heap_method="interval",
        heap_width=[width],
    )
    _compare(fit, f"he_{dist}_{width}", MEAN, dist)


@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("place", [1, 2])
def test_copula_margins(place, dist):
    y = [f"{_outcome(dist)} ~ {X}", f"b2 ~ {X}"]
    margins = [dist, "poisson"]
    if place == 2:
        y, margins = y[::-1], margins[::-1]
    fit = sp.bivariate_count(
        *y, data=_data(), model="copula", dist1=margins[0], dist2=margins[1]
    )
    eqs = {f"mean{i + 1}": y[i].split()[0] + ":" for i in (0, 1)}
    _compare(fit, f"c{place}_{dist}", eqs, *margins)


@pytest.mark.parametrize("vce", ["opg", "robust", "cluster", "fw", "pw"])
def test_copula_variances(vce):
    fit = sp.bivariate_count(
        f"yg ~ {X}",
        f"b2 ~ {X}",
        data=_data(),
        model="copula",
        copula="normal",
        dist1="nb1",
        dist2="poisson",
        **VARIANCES[vce],
    )
    _compare(fit, f"co_{vce}", {"mean1": "yg:", "mean2": "b2:"}, "nb1", "poisson")


SHOCK = {
    **VARIANCES,
    "lnshock": {"lnshock": ["x1"]},
    "offset": {"offset1": "z1", "offset2": "x2"},
    "exposure": {"exposure1": "expo", "exposure2": "expo"},
}


@pytest.mark.parametrize("case", list(SHOCK))
def test_common_shock(case):
    fit = sp.bivariate_count(
        f"b1 ~ {X}", f"b2 ~ {X}", data=_data(), model="common_shock", **SHOCK[case]
    )
    _compare(fit, f"sh_{case}", {"mean1": "b1:", "mean2": "b2:", "shock": "lnshock:"})
