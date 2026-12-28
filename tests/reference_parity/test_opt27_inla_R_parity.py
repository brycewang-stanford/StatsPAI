"""Options of ``sp.inla`` that the R-INLA fixture does not pass: weights, a
prior mean, the full grid, the central composite design and the Laplace
approximation of every latent variable.

References (``_fixtures/_generate_opt27_inla.R`` and
``_generate_opt27_inla_ccd.R``): exact posteriors composed from base R,
conjugate given the precisions and integrated over them on a fine mesh. R-INLA
itself is an approximation; its distance to the same exact posteriors is the
yardstick for ours.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_inla_R.json").read_text(encoding="utf-8"))
CCD = json.loads((FX / "opt27_inla_ccd_R.json").read_text(encoding="utf-8"))
PRIOR = ("gamma", 1, 0.05)
CASES = {
    "plain": {},
    "weights": {"weights": "w"},
    "prior_mean": {"prior_mean": 1.5, "prior_var": 0.02},
}


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "opt27_inla.csv")


@pytest.mark.parametrize("name", list(CASES))
def test_gaussian_posterior_on_the_grid(d, name):
    """The rule over the precisions converges with the square of its step:
    two steps extrapolate to the exact integral."""

    def take(step):
        f = sp.inla(
            "y ~ x",
            d,
            effects={"g": {"model": "iid", "prior": PRIOR}},
            family_prior=PRIOR,
            intercept_prior_var=1000.0,
            integration="grid",
            step=step,
            cutoff=30.0,
            **{"prior_var": 1000.0, **CASES[name]},
        )
        assert f.model_info["integration"] == "grid"
        return np.r_[f.log_marginal_likelihood, f.params, f.std_errors]

    ref = np.r_[R[name]["log_ml"], R[name]["mean"], R[name]["sd"]]
    got = (4 * take(0.1) - take(0.2)) / 3
    np.testing.assert_allclose(got, ref, rtol=1e-6)


def test_laplace_effects_against_exact_integration(d):
    """Poisson groups. What is left is the error of the approximation, so the
    test asks that it shrinks with the better one."""

    def errors(strategy, every):
        f = sp.inla(
            "count ~ 1",
            d,
            effects={"g": {"model": "iid", "prior": ("half_normal", 1.0)}},
            family="poisson",
            intercept_prior_var=10.0,
            strategy=strategy,
            laplace_effects=every,
            step=0.25,
            cutoff=25.0,
        )
        e, ref = f.effects["g"], R["poisson"]
        sd = np.asarray(ref["sd"])
        return (
            np.abs((e["mean"] - ref["mean"]) / sd).max(),
            np.abs(e["sd"] / sd - 1).max(),
        )

    crude, fixed_only = errors("gaussian", False), errors("laplace", False)
    full = errors("laplace", True)
    assert crude[0] > 0.1 and crude[1] > 0.055
    assert full[0] < 0.025 and full[1] < 0.017
    assert full[1] < 0.6 * fixed_only[1]
    # R-INLA with strategy = "laplace" on a grid is 0.018 and 0.052 away
    assert full[1] < 0.5 * CCD["poisson"]["sd"]


def _groups(seed):
    rng = np.random.default_rng(seed)
    n = 60
    g, h, q = (rng.integers(0, k, n) for k in (6, 5, 7))
    y = 1 + rng.normal(size=6)[g] * 0.8 + rng.normal(size=5)[h] * 0.5
    y += rng.normal(size=7)[q] * 0.3 + rng.normal(size=n)
    x = rng.normal(size=n)
    return pd.DataFrame({"y": y + 0.3 * x, "x": x, "g": g, "h": h})


@pytest.mark.parametrize("seed, size", [(1, 1), (1, 2)])
def test_central_composite_design_weighs_its_points_by_volume(seed, size):
    """The design stretches the two halves of each axis by different factors.
    Its weights must hold those volumes: without them the mean of a skewed
    posterior was off by up to 0.29 posterior standard deviations."""
    pc = ("pc", 1, 0.01)
    kw = {
        "effects": {k: {"model": "iid", "prior": pc} for k in ("g", "h")[:size]},
    }
    df = _groups(seed)
    exact = sp.inla("y ~ x", df, integration="grid", cutoff=11.0, step=0.6, **kw)
    ccd = sp.inla("y ~ x", df, integration="ccd", **kw)
    assert ccd.model_info["integration"] == "ccd"

    def field(f, col):
        return np.r_[f.table[col], f.effects["g"][col]]

    sd = field(exact, "sd")
    gap = np.abs(field(ccd, "mean") - field(exact, "mean")) / sd
    bound = {1: 0.13, 2: 0.17}[size]
    assert gap.max() < bound  # 0.294 and 0.231 without the volumes
    assert np.abs(field(ccd, "sd") / sd - 1).max() < 0.09  # 0.196 and 0.128


@pytest.mark.parametrize("name", list(CCD["sets"]))
def test_default_design_with_four_hyperparameters(name):
    """Four variances, integrated exactly by the R script: the default design
    is an approximation, closer to the exact posterior than R-INLA's own."""
    ref = CCD["sets"][name]
    assert ref["step_error"] < 0.006
    both = pd.read_csv(FX / "opt27_inla_ccd.csv")
    df = both[both["set"] == int(name)].reset_index(drop=True)
    pc = ("pc", 1, 0.01)
    fit = sp.inla(
        "y ~ x",
        df,
        effects={k: {"model": "iid", "prior": pc} for k in "ghq"},
        family_prior=pc,
    )
    assert fit.model_info["integration"] == "ccd"
    parts = (fit.table, fit.effects["g"], fit.effects["h"])
    exact = {k: np.asarray(v) for k, v in ref["exact"].items()}

    def gaps(mean, sd):
        return (
            np.abs((np.asarray(mean) - exact["mean"]) / exact["sd"]).max(),
            np.abs(np.asarray(sd) / exact["sd"] - 1).max(),
        )

    ours = gaps(*(np.concatenate([p[c] for p in parts]) for c in ("mean", "sd")))
    theirs = gaps(ref["rinla"]["mean"], ref["rinla"]["sd"])
    assert ours[0] < 0.75 * theirs[0] and ours[1] < 0.75 * theirs[1]
    # without the volumes: 0.26 and 0.19 in the first set, 0.32 and 0.14 in
    # the third
    bound = {"1": (0.15, 0.1), "3": (0.24, 0.1)}.get(name, (0.14, 0.03))
    assert ours[0] < bound[0] and ours[1] < bound[1]
