"""Options of the kernel tests, the semiparametric estimators and the shape
constraints that no comparison had used, against R.

R ``np`` 0.70-5, ``sandwich``, ``quadprog``, ``isotone`` and ``graphics::hist``.
The data have ties, missing values, unequal clusters and categorical regressors
with gaps in their values. Statistics np does not print are composed from its
fits, hat matrices and leave-one-out kernel sums; the generator marks them.
Reference values: ``_fixtures/_generate_opt27_np.R``.

``npregbw`` stops early; the generator starts it again from its own result until
nothing moves, which leaves about 5e-8 in the bandwidths.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.nonparametric._np_semi_common import Regressors, Smoother

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "opt27_np_R.json").read_text(encoding="utf-8"))
X = {"cont": ["a", "w"], "mixed": ["z", "u", "o"]}
NULL = {"cont": "y ~ a + w", "mixed": "y ~ z + C(u) + o"}
RULE = {"cv.ls": "cv", "cv.aic": "aicc", "rot": "rot"}
MIXED = {"unordered": ["u"], "ordered": ["o"]}


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(HERE / "opt27_np.csv")


def close(got, want, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol, atol
    )


# -- specification tests ----------------------------------------------------
@pytest.mark.parametrize("case", sorted(R["cms"]))
def test_npcmstest_bandwidth_rules_and_categories(d, case):
    """The statistic at the bandwidth npcmstest chose, and that bandwidth."""
    which, rule, reg = case.split("_")
    want, names = R["cms"][case], X[which]
    kw = dict(x=names, degree=int(reg == "ll"), n_boot=0)
    kw.update(MIXED if which == "mixed" else {})
    r = sp.npspec_test(d, NULL[which], bandwidth=want["bw"], **kw)
    n = want["n"]  # npcmstest divides by n^2 where the U-statistic has n (n - 1)
    assert r.n_obs == n
    close(r.statistic * np.sqrt((n - 1) / n), want["Jn"])
    # np makes the kernel of an unordered variable add up to one over the three
    # categories: a factor of In that cancels in Jn
    size = 1 + 2 * want["bw"][1] if which == "mixed" else 1.0
    close(r.raw * (n - 1) / n / size, want["In"])

    r = sp.npspec_test(d, NULL[which], bandwidth=RULE[rule], **kw)
    got = np.array([r.bandwidth[v] for v in names])
    q = d.dropna(subset=["y", *names]).reset_index(drop=True)
    regs = Regressors(q, names, "test", kw.get("unordered", ()), kw.get("ordered", ()))
    f = Smoother(regs, q["y"].to_numpy(), kw["degree"]).fit
    at = f.criterion(np.array(want["best"]), RULE[rule], False)[0]
    assert at == pytest.approx(want["value"], rel=1e-9)
    if case == "mixed_cv.ls_ll":
        # np stays at a local minimum, 1.5% above the one found here
        ours = f.criterion(got, "cv", False)[0]
        assert ours < 0.99 * want["value"]
        return
    assert f.criterion(got, RULE[rule], False)[0] <= at + 1e-8 * abs(at)
    finite = np.array(want["best"]) < 100
    assert np.all(got[~finite] > 100)
    close(got[finite], np.array(want["best"])[finite], 1e-6)


@pytest.mark.parametrize("case", sorted(R["sig"]))
def test_npsigtest_bandwidth_rules(d, case):
    rule, reg = case.split("_")
    for v, want in zip("aw", R["sig"][case]["In"]):
        kw = dict(degree=int(reg == "ll"), pivot=False, n_boot=9)
        r = sp.npsig_test(d, "y", ["a", "w"], v, bandwidth=RULE[rule], **kw)
        close([r.bandwidth["a"], r.bandwidth["w"]], R["sig"][case]["bw"], 1e-7)
        close(r.raw, want, 1e-7)


@pytest.mark.parametrize("case", sorted(R["het"]))
def test_homoskedasticity(d, case):
    which, *rule, last = case.split("_")
    kw = dict(n_boot=0, degree=int(last == "ll"))
    if which == "cont":
        kw.update(bandwidth=RULE[rule[0]])
    else:
        kw.update(bandwidth=[0.6, 0.3, 0.4], **MIXED)
        if last == "lm":
            kw.update(mean=NULL["mixed"])
    r = sp.nphet_test(d, "y", X[which], **kw)
    size = 1.6 if which == "mixed" else 1.0  # as above
    got = [r.statistic, r.raw / size, r.details["sigma2"]]
    close(got, R["het"][case][:3], 1e-6)
    if which == "cont":
        close([r.bandwidth["a"], r.bandwidth["w"]], R["het"][case][3:], 1e-6)


@pytest.fixture(scope="module")
def models(d):
    q = d.dropna(subset=["y", "a", "w", "z"])
    return q, {
        "ols": "y ~ a + w + z",
        "semipar": sp.semipar(q, "y", ["a", "w"], "z", degree=0, bandwidth=0.4),
        "smooth_coef": sp.smooth_coef(q, "y", ["a", "w"], "z", bandwidth=0.4),
        "additive": sp.npadditive(
            q, "y", ["a", "w", "z"], bandwidth=[0.5, 0.6, 0.4], degree=0
        ),
    }


@pytest.mark.parametrize("name", ["ols", "semipar", "smooth_coef", "additive"])
def test_semiparametric_null(models, name):
    q, fits = models
    h = {"a": 0.6, "w": 0.7, "z": 0.5}
    given = {"data": q} if name == "ols" else {}
    x = ["a", "w", "z"]
    r = sp.npspec_test(null=fits[name], x=x, bandwidth=h, n_boot=0, **given)
    # the additive fit is iterated on both sides, to about 1e-12
    close([r.statistic, r.raw], R["null"][name], 1e-9)


def test_single_index_null(d):
    """The model is estimated on both sides, so the tolerance is that of the
    two searches."""
    fit = sp.single_index(d.dropna(subset=["g"]), "s", ["a", "w", "z"], n_starts=8)
    h = {"a": 0.6, "w": 0.7, "z": 0.5}
    r = sp.npspec_test(null=fit, x=["a", "w", "z"], bandwidth=h, n_boot=0)
    close([r.statistic, r.raw], R["index"]["a"]["zheng"], 1e-6)


@pytest.mark.parametrize("pair", sorted(R["alternative"]))
def test_semiparametric_alternative(models, pair):
    q, fits = models
    null, alternative = pair.split("_", 1)
    x = ["a", "w", "z"]
    got = [
        sp.npspec_test(
            q, fits[null], x=x, alternative=fits[alternative], method=m, n_boot=9
        ).statistic
        for m in ("ullah", "horowitz-hardle")
    ]
    close(got, R["alternative"][pair])


def test_a_missing_cluster_is_not_a_cluster(d):
    """It was: the rows without a label shared one bootstrap weight, and text
    labels stopped with a TypeError."""
    kw = dict(cluster="g", n_boot=19)
    got = sp.npspec_test(d, "y ~ a + w", **kw)
    want = sp.npspec_test(d.dropna(subset=["g"]), "y ~ a + w", **kw)
    close(got.boot_statistics, want.boot_statistics, 1e-12)
    text = d.assign(g=d["g"].map(lambda v: None if np.isnan(v) else f"c{v:02.0f}"))
    same = sp.npspec_test(text, "y ~ a + w", **kw)
    close(same.boot_statistics, want.boot_statistics, 1e-12)
    fit = sp.semipar(d, "y", ["a", "w"], "z", bandwidth=0.4)
    with pytest.raises(DataInsufficient, match="missing in 1 rows"):
        sp.npspec_test(d, fit, **kw)


# -- partially linear, additive, single index ---------------------------------
@pytest.mark.parametrize("vce", ["nonrobust", "robust", "hc0", "hc2", "hc3", "cluster"])
@pytest.mark.parametrize("case", sorted(R["trim"]))
def test_trimmed_partially_linear_model(d, case, vce):
    which, reg, trim = case.split("_")
    want = R["trim"][case]
    q = d.dropna(subset=["y", "a", "w", "z", "g"])
    r = sp.semipar(
        q,
        "y",
        ["a", "w"],
        ["z", "s"] if which == "two" else "z",
        degree=int(reg == "ll"),
        bandwidth={"one": 0.4, "rot": "rot", "two": [0.5, 1.5]}[which],
        trim=float(trim),
        vce=vce,
        cluster="g" if vce == "cluster" else None,
    )
    close(r.params, want["b"])
    close(r.std_errors, want[vce])


@pytest.mark.parametrize("reg", ["lc", "ll"])
def test_additive_model_with_categories(d, reg):
    names = ["a", "z", "u", "o"]
    kw = dict(bandwidth="rot", degree=int(reg == "ll"), **MIXED)
    r = sp.npadditive(d, "y", names, **kw)
    # both sides iterate Gauss-Seidel steps to about 1e-12
    close(r.components, R["additive"][reg], 1e-9, 1e-11)


def test_rule_of_thumb_of_both_stages(d):
    """``"rot"`` is ``1.06 sd n^(-1/5)`` for a component and ``n^(-1/(4 + q))``
    for the joint first stage; at given numbers both methods are compared with
    R in ``test_option_values_np_R_parity.py``."""
    q = d.dropna(subset=["y", "a", "z"])
    sd, n = q[["a", "z"]].std().to_numpy(), len(q)
    second, first = 1.06 * sd * n ** (-1 / 5), 1.06 * sd * n ** (-1 / 6)
    for method, degree in (("two-step", 1), ("integration", 0)):
        kw = dict(method=method, degree=degree)
        r = sp.npadditive(q, "y", ["a", "z"], bandwidth="rot", **kw)
        close(r.bandwidths, second, 1e-12)
        close(r.bandwidths_first, first, 1e-12)
        kw.update(bandwidth=second, bandwidth_first=first)
        want = sp.npadditive(q, "y", ["a", "z"], **kw)
        close(r.components, want.components, 1e-12, 1e-14)


@pytest.mark.parametrize("vce", ["robust", "nonrobust", "cluster"])
@pytest.mark.parametrize("base", ["a", "w"])
def test_single_index_base_and_variances(d, base, vce):
    want = R["index"][base]
    q = d.dropna(subset=["g"])
    group = {"cluster": "g"} if vce == "cluster" else {}
    r = sp.single_index(
        q, "s", ["a", "w", "z"], base=base, vce=vce, n_starts=8, **group
    )
    assert r.diagnostics["Criterion"] <= want["value"] * (1 + 1e-12)
    close([*r.params, r.bandwidth], [*want["beta"], want["bw"]], 1e-6)
    close(r.vcov(), want[vce], 1e-6)
    if vce == "robust":  # np's own covariance, with a zero row for the base
        close(r.vcov(), np.array(want["vcov"])[1:, 1:], 1e-6)


@pytest.mark.parametrize("data", ["opt27_index", "opt27_np"])
def test_single_index_with_the_epanechnikov_kernel(data):
    """On ``opt27_index.csv`` every search that began well was lost: a line
    search stepped to a bandwidth at which a row has no neighbour, where the
    gradient is set to zero, and the answer was (-60915, 40903).

    The minimum lies on a kink of the criterion (a pair of rows is within
    1e-13 of the edge of the kernel), and both programs stop at one of
    several: the criterion agrees to 1e-8, the parameters to 1e-4 (observed
    7e-6). The slope of the link jumps there: a step of 1e-11 moves np's own
    variance by 1%. It is compared at the point of np, to 1e-9."""
    from statspai.nonparametric.single_index import _Index, _index_covariance

    want, q = R["epan"][data], pd.read_csv(HERE / f"{data}.csv")
    vcov = np.array(want["vcov"])[1:, 1:]
    for kernel, unit in (("epan", 1.0), ("epanechnikov", np.sqrt(5.0))):
        r = sp.single_index(q, "s", ["a", "w", "z"], kernel=kernel)
        close(r.diagnostics["Criterion"], want["value"], 1e-8)
        close([*r.params, r.bandwidth / unit], [*want["beta"], want["bw"]], 1e-4)
        close(r.vcov(), vcov, 0.03)
    q = q.dropna(subset=["s", "a", "w", "z"])
    y, x = q["s"].to_numpy(), q[["a", "w", "z"]].to_numpy()
    e, b, h = _Index(y, x, "epan", False), np.array(want["beta"]), want["bw"]
    close(e.criterion(b, np.log(h))[0], want["value"], 1e-12)
    v = e.index(b)
    g, slope, weights = e.fit_at(v, v, h, y)
    at = (x[:, 1:], slope, weights, g, y - g, False, "robust", None)
    close(_index_covariance(*at), vcov, 1e-9)


def test_a_row_without_neighbours_is_not_predicted_to_be_zero():
    """np predicts zero for a row with no neighbour within the bandwidth. On
    ``s`` its optimum isolates a row and has a bandwidth of 0.231; on
    ``s + 10``, where a prediction of zero is costly, it is the optimum found
    here, 0.572. Ours asks for a neighbour for every row and is the same for
    both outcomes."""
    from statspai.nonparametric.single_index import _Index

    want = json.loads((HERE / "opt27_index_gap_R.json").read_text(encoding="utf-8"))
    q, far, near = pd.read_csv(HERE / "opt27_index_gap.csv"), *(
        want[k] for k in ("plus10", "plus0")
    )
    for up in (0, 10):
        r = sp.single_index(
            q.assign(s=q["s"] + up), "s", ["a", "w", "z"], kernel="epan"
        )
        # a minimum on a kink: tolerances as in the test above
        close(r.diagnostics["Criterion"], far["value"], 1e-8)
        close([*r.params, r.bandwidth], [*far["beta"], far["bw"]], 1e-4)
    y, h = q["s"].to_numpy(), near["bw"]
    e = _Index(y, q[["a", "w", "z"]].to_numpy(), "epan", False)
    b = np.array(near["beta"])
    assert e.criterion(b, np.log(h))[0] == np.inf
    K = e._kernel(e.index(b), h)[0]
    np.fill_diagonal(K, 0.0)
    alone = K.sum(axis=1) == 0
    assert alone.sum() == 1
    fit = np.where(alone, 0.0, K @ y / np.where(alone, 1.0, K.sum(axis=1)))
    close(np.mean((y - fit) ** 2), near["value"], 1e-12)


def test_rule_of_thumb_of_the_smooth_coefficients(d):
    """``1.06 sd n^(-1/(4 + q))``; at given numbers the fit is compared with
    ``npscoef`` in ``test_option_values_np_R_parity.py``."""
    q = d.dropna(subset=["y", "a", "w", "z", "s"])
    for z in (["z"], ["z", "s"]):
        h = 1.06 * q[z].std().to_numpy() * len(q) ** (-1 / (4 + len(z)))
        r = sp.smooth_coef(d, "y", ["a", "w"], z, bandwidth="rot")
        close(r.bandwidths, h, 1e-12)
        same = sp.smooth_coef(d, "y", ["a", "w"], z, bandwidth=list(h))
        close(r.fitted, same.fitted, 1e-12)


# -- shape constraints ------------------------------------------------------------
UP = {"a": "increasing"}
KW = {"bandwidth": [0.45, 0.3, 0.4], **MIXED}
SHAPES = {
    "mixed_lc": (["a", "u", "o"], UP, {**KW, "degree": 0}),
    "mixed_ll": (["a", "u", "o"], UP, {**KW, "degree": 1}),
    "two": (
        ["a", "z"],
        {**UP, "z": ["increasing", "concave"]},
        {"bandwidth": [0.5, 0.45], "degree": 0},
    ),
    "quadratic": ("z", "increasing", {"bandwidth": 0.5, "degree": 2, "points": 40}),
    "rot": ("z", "increasing", {"bandwidth": "rot", "points": 40}),
    "bounds": (
        "z",
        None,
        {"bandwidth": 0.4, "lower": 0.75, "upper": 1.6, "points": 40},
    ),
}


@pytest.mark.parametrize("how", ["weights", "response"])
@pytest.mark.parametrize("case", sorted(SHAPES))
def test_shape_constraints(d, case, how):
    x, shape, kw = SHAPES[case]
    q = d.dropna(subset=["m", "a", "z", "u", "o"])
    r = sp.npshape(q, "m", x, shape, adjust=how, **kw)
    want = R["shape"][case]
    assert r.n_violated > 0
    close(r.unconstrained, want["free"], 1e-9)
    # the slopes are differences of the fit on both sides, with other steps
    close(r.fitted, want[how], 1e-7)
    if how == "weights":
        close(r.distance, want["distance"], 1e-7)


def test_shape_with_the_corrected_aic_bandwidth(d):
    q = d.dropna(subset=["m", "a", "z", "u", "o"])
    r = sp.npshape(q, "m", "z", "increasing", bandwidth="aicc", degree=0)
    close(r.bandwidths, R["shape"]["aicc"][0], 1e-6)


def test_uniform_kernel_has_no_slope(d):
    """The curve fell by up to 0.09 between the points of a constraint that
    was reported as met; the index model blamed a flat link."""
    for shape in ("increasing", "concave"):
        with pytest.raises(MethodIncompatibility, match="uniform") as err:
            sp.npshape(d, "m", "z", shape, kernel="uniform", bandwidth=0.5)
        assert "gaussian" in err.value.recovery_hint
    r = sp.npshape(d, "m", "z", None, lower=0.75, kernel="uniform", bandwidth=0.5)
    assert r.fitted.min() >= 0.75 - 1e-9
    with pytest.raises(MethodIncompatibility, match="uniform") as err:
        sp.single_index(d, "s", ["a", "w", "z"], kernel="uniform")
    assert "gaussian" in err.value.recovery_hint


def test_bandwidths_of_a_stage_that_is_not_there_are_refused(d):
    """They were ignored without a word."""
    with pytest.raises(MethodIncompatibility, match="bandwidth_null") as err:
        sp.npsig_test(d, "y", ["a", "w"], "a", bandwidth_null=0.5, n_boot=9)
    assert "lavergne-vuong" in err.value.recovery_hint
    with pytest.raises(MethodIncompatibility, match="bandwidth_first") as err:
        sp.npadditive(d, "y", ["a", "z"], bandwidth_first=[0.5, 0.4])
    assert "two-step" in err.value.recovery_hint
    with pytest.raises(MethodIncompatibility, match="'stata'"):
        sp.semipar(d, "y", ["a"], "z", bandwidth="lpoly")


# -- isotonic regression, histogram, modes -----------------------------------------
@pytest.mark.parametrize("way", ["up", "down"])
@pytest.mark.parametrize("weights", [None, "wt"])
def test_isotonic_weights_and_ties(d, weights, way):
    want = R["isotonic"][f"{'weighted' if weights else 'plain'}_{way}"]
    q = d.dropna(subset=["m", "a", "wt"])
    r = sp.isotonic(q, "m", "a", increasing=way == "up", weights=weights)
    close(r.fitted, want["x"], 1e-12)
    close(r.fitted, want["qp"], 1e-9)
    if weights:
        # gpava(ties = "secondary") with weights is not the minimum
        assert want["sse_ties"] > r.sse * 1.0005
        sse = np.sum(q["wt"] * (q["m"] - np.array(want["ties"])) ** 2)
        assert sse == pytest.approx(want["sse_ties"], rel=1e-10)
    else:
        assert want["sse_ties"] == pytest.approx(r.sse, rel=1e-12)


@pytest.mark.parametrize("v", ["a", "o", "z"])
def test_histogram_closed_on_the_left(d, v):
    h, want = sp.histogram(d[v], closed="left"), R["hist"][v]
    close(h.edges, want["breaks"], 1e-13, 1e-13)
    assert h.counts.tolist() == want["counts"]
    close(h.density, want["density"], 1e-12)


def test_hall_york_calibration(d):
    """Equation (4.1) and Table 2 of Hall and York (2001), Statistica Sinica
    11: ``lambda = (a1 p^3 + a2 p^2 + a3 p + a4) / (p^3 + a5 p^2 + a6 p + a7)``.
    The corrected p-value solves ``P(modes at lambda_p h > 1) = p``."""
    from statspai.nonparametric.tests_modality import _count_modes, _hall_york, _nodes

    a = (0.94029, -1.59914, 0.17695, 0.48971, -1.77793, 0.36162, 0.42423)
    for p in (0.01, 0.05, 0.2, 0.7):
        top = a[0] * p**3 + a[1] * p**2 + a[2] * p + a[3]
        close(_hall_york(p), top / (p**3 + a[4] * p**2 + a[5] * p + a[6]), 1e-13)
    v = d["a"].dropna().to_numpy()
    plain = sp.silverman_test(v, n_boot=99, seed=3)
    fit = sp.silverman_test(v, calibration="hall-york", n_boot=99, seed=3)
    assert fit.statistic == plain.statistic
    assert fit.details["p_uncalibrated"] == plain.pvalue
    # the same resamples, drawn again
    h, rng, draws = fit.statistic, np.random.default_rng(3), []
    shrink = 1 / np.sqrt(1 + h**2 / v.var(ddof=1))
    for _ in range(99):
        s = v[rng.integers(0, v.size, v.size)]
        noise = h * rng.standard_normal(v.size)
        draws.append(v.mean() + shrink * (s - v.mean() + noise))

    def share(p):
        k = _hall_york(p) * h
        more = sum(_count_modes(x, k, None, _nodes(x, k, None)) > 1 for x in draws)
        return (1 + more) / 100

    step = 1e-3  # to which the equation is solved
    assert share(fit.pvalue) <= fit.pvalue
    assert share(fit.pvalue - step) > fit.pvalue - step


def test_number_of_starts(d):
    """More starts never end higher, and the default finds what twelve find.
    One start can stay at a local minimum (0.486 against 0.429 here)."""
    fits = {
        "npregress": lambda k: sp.npregress(d, "y", ["a", "w", "z"], nstart=k),
        "npdensity": lambda k: sp.npdensity(d, ["a", "z"], nstart=k),
        "npcdensity": lambda k: sp.npcdensity(d, "y", ["a", "z"], nstart=k),
    }
    for name, fit in fits.items():
        one, default, many = fit(1), fit(4), fit(12)
        gain = -1 if name == "npregress" else 1  # a loss or a likelihood
        assert gain * many.criterion >= gain * one.criterion - 1e-12, name
        close(default.criterion, many.criterion, 1e-10)
        close(default.bandwidths, many.bandwidths, 1e-6)
