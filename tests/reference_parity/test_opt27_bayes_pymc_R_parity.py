"""The PyMC models of statspai.bayes against densities composed in R.

A posterior is fixed by its log joint density. For every model the test
builds the PyMC model that the public function hands to its sampler, reads
its log joint density at a stated parameter value and compares it with the
sum of R's ``dnorm``, ``dbinom``, ``extraDistr::dhnorm`` and
``extraDistr::ddirichlet``. Every prior is set away from its default, so a
scale that missed the model, or entered with another parametrisation, moves
the number. No draw is taken.

Fixtures: ``_fixtures/_generate_opt27_bayes_pymc.R``.
"""

import importlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
REF = json.loads((HERE / "opt27_bayes_pymc_R.json").read_text(encoding="utf-8"))
MODULES = ("did", "its", "rd", "fuzzy_rd", "iv", "hte_iv", "mte", "synth")
# Densities of 40 to 180 terms in double precision on both sides.
RTOL = 1e-9


class _Built(Exception):
    """Carries the model out of the public function before any draw."""


@pytest.fixture()
def data():
    pytest.importorskip("pymc")
    return pd.read_csv(HERE / "opt27_bayes_pymc.csv")


@pytest.fixture()
def build(monkeypatch):
    pytest.importorskip("pymc")

    def stop(model, **kwargs):
        raise _Built(model)

    for name in MODULES:
        module = importlib.import_module(f"statspai.bayes.{name}")
        monkeypatch.setattr(module, "_sample_model", stop)

    def run(function, *args, **kwargs):
        with pytest.raises(_Built) as caught:
            getattr(sp, function)(*args, **kwargs)
        return caught.value.args[0]

    return run


def _logp(model, at):
    values = {}
    for rv in model.free_RVs:
        values[rv.name] = np.asarray(at[rv.name], dtype=float)
    assert set(values) == set(at)
    shapes = {v.name: v.ndim for v in model.value_vars}
    # The density of the parameters themselves, without the Jacobian of the
    # sampler's unconstrained scale.
    total = model.logp(jacobian=False, sum=True)
    point = {}
    for rv in model.free_RVs:
        value = model.rvs_to_values[rv]
        transform = model.rvs_to_transforms[rv]
        x = values[rv.name]
        if transform is not None:
            x = transform.forward(x, *rv.owner.inputs).eval()
        point[value.name] = np.asarray(x, dtype=float).reshape(
            np.shape(x) if shapes[value.name] else ()
        )
    return float(total.eval({v: point[v.name] for v in model.value_vars}))


def test_did_priors(build, data):
    ref = REF["did_plain"]
    priors = dict(
        prior_ate=(0.3, 2.1),
        prior_noise=6.1,
        prior_covariate_sigma=7.1,
    )
    model = build("bayes_did", data, "y", "treat", "post", covariates=["x"], **priors)
    assert _logp(model, ref["at"]) == pytest.approx(ref["logp"], rel=RTOL)

    ref = REF["did_panel"]
    model = build(
        "bayes_did",
        data,
        "y",
        "treat",
        "post",
        unit="id",
        time="t",
        cohort="cohort",
        prior_unit_sigma=3.1,
        prior_time_sigma=4.1,
        **priors,
    )
    assert _logp(model, ref["at"]) == pytest.approx(ref["logp"], rel=RTOL)


def test_its_priors(build, data):
    ref = REF["its"]
    model = build(
        "bayes_its",
        data,
        "y",
        "clock",
        30,
        prior_level=(0.2, 3.1),
        prior_slope_sigma=2.1,
        prior_trend_sigma=4.1,
        prior_noise=6.1,
    )
    assert _logp(model, ref["at"]) == pytest.approx(ref["logp"], rel=RTOL)


def test_discontinuity_priors(build, data):
    window = dict(cutoff=0.1, bandwidth=0.8, poly=2)
    scales = dict(prior_slope_sigma=4.1, prior_noise=6.1)
    ref = REF["rd"]
    model = build(
        "bayes_rd", data, "y", "run", prior_tau=(0.2, 3.1), **window, **scales
    )
    at = dict(ref["at"])
    at["beta_poly"] = at.pop("k")
    assert _logp(model, at) == pytest.approx(ref["logp"], rel=RTOL)

    for name, extra in (
        ("fuzzy", {}),
        ("fuzzy_late", dict(regularize_late=True, prior_late=(0.8, 0.3))),
    ):
        ref = REF[name]
        model = build(
            "bayes_fuzzy_rd", data, "y", "up", "run", **window, **scales, **extra
        )
        at = dict(ref["at"])
        at["beta_poly_Y"], at["beta_poly_D"] = at.pop("k"), at.pop("k2")
        assert _logp(model, at) == pytest.approx(ref["logp"], rel=RTOL), name


def test_a_prior_on_the_late_that_would_not_enter_is_refused(data):
    from statspai.exceptions import MethodIncompatibility

    with pytest.raises(MethodIncompatibility, match="regularize_late") as caught:
        sp.bayes_fuzzy_rd(data, "y", "up", "run", prior_late=(0.8, 0.3))
    assert "regularize_late=True" in caught.value.recovery_hint


def test_instrument_priors(build, data):
    ref = REF["iv"]
    kwargs = dict(
        covariates=["x"],
        prior_late=(0.3, 2.1),
        prior_first_stage_sigma=3.1,
        prior_coef_sigma=7.1,
        prior_noise=6.1,
    )
    model = build("bayes_iv", data, "y", "c", ["z", "z2"], **kwargs)
    assert _logp(model, ref["at"]) == pytest.approx(ref["logp"], rel=RTOL)

    ref = REF["hte_iv"]
    kwargs.pop("prior_first_stage_sigma")
    model = build(
        "bayes_hte_iv", data, "y", "c", "z", ["z2"], prior_hte_sigma=1.6, **kwargs
    )
    assert _logp(model, ref["at"]) == pytest.approx(ref["logp"], rel=RTOL)


@pytest.mark.parametrize(
    "name, options",
    [
        ("mte_plugin", dict(first_stage="plugin", poly_u=3)),
        ("mte_joint_normal", dict(first_stage="joint", selection="normal", poly_u=2)),
        (
            "mte_bivariate",
            dict(
                first_stage="joint",
                selection="normal",
                mte_method="bivariate_normal",
                poly_u=1,
            ),
        ),
        (
            "mte_latent_uniform",
            dict(first_stage="joint", mte_method="hv_latent", poly_u=2),
        ),
        (
            "mte_latent_normal",
            dict(
                first_stage="joint",
                mte_method="hv_latent",
                selection="normal",
                poly_u=2,
            ),
        ),
    ],
)
def test_marginal_treatment_effect_models(build, data, name, options):
    ref = REF[name]
    model = build(
        "bayes_mte",
        data,
        "y",
        "D",
        "z",
        covariates=["x"],
        prior_coef_sigma=7.1,
        prior_mte_sigma=2.1,
        prior_noise=6.1,
        **options,
    )
    # the plug-in propensity is a maximum-likelihood fit on each side
    rtol = 1e-7 if name == "mte_plugin" else RTOL
    assert _logp(model, ref["at"]) == pytest.approx(ref["logp"], rel=rtol)


def test_synthetic_control_priors(build, data):
    ref = REF["synth"]
    model = build(
        "bayes_synth",
        data,
        "y",
        "id",
        "t",
        1,
        4,
        donors=[2, 5, 9],
        prior_weights_alpha=0.6,
        prior_noise=6.1,
    )
    assert _logp(model, ref["at"]) == pytest.approx(ref["logp"], rel=RTOL)


def test_interval_and_rope_of_stated_draws():
    pytest.importorskip("pymc")
    az = pytest.importorskip("arviz")
    from statspai.bayes._base import _summarise_posterior

    draws = pd.read_csv(HERE / "opt27_bayes_draws.csv")["draw"].to_numpy()
    trace = az.from_dict(posterior={"b": draws[None, :]})
    ref = REF["hdi"]
    for level in ("0.8", "0.95"):
        out = _summarise_posterior(trace, "b", hdi_prob=float(level), rope=(-0.2, 1.3))
        np.testing.assert_allclose(
            [out["hdi_lower"], out["hdi_upper"]], ref[level], rtol=1e-12
        )
        assert out["prob_rope"] == pytest.approx(ref["rope"], rel=1e-12)
        assert out["posterior_mean"] == pytest.approx(ref["mean"], rel=1e-12)
        assert out["posterior_sd"] == pytest.approx(ref["sd"], rel=1e-12)


HEADLINE = {
    "bayes_did": (("y", "treat", "post"), {}, {"tau": ()}),
    "bayes_did cohort": (
        ("y", "treat", "post"),
        {"unit": "id", "time": "t", "cohort": "cohort"},
        {"tau_cohort": (3,)},
    ),
    "bayes_its": (
        ("y", "clock", 30),
        {},
        {"tau_level": (), "tau_slope": (), "alpha": (), "beta_trend": ()},
    ),
    "bayes_rd": (("y", "run"), {}, {"tau": ()}),
    "bayes_fuzzy_rd": (
        ("y", "up", "run"),
        {"bandwidth": 0.8},
        {"late": (), "itt_D": ()},
    ),
    "bayes_iv": (("y", "c", "z"), {}, {"late": ()}),
    "bayes_hte_iv": (("y", "c", "z", ["x"]), {}, {"tau_0": (), "tau_hte": (1,)}),
    "bayes_mte": (("y", "D", "z"), {"poly_u": 0}, {"b_mte": (1,)}),
    "bayes_synth": (
        ("y", "id", "t", 1, 4),
        {"donors": [2, 5]},
        {"att": (), "w": (2,), "sigma": ()},
    ),
}


@pytest.mark.parametrize("name", list(HEADLINE))
def test_interval_and_rope_options_of_every_function(data, monkeypatch, name):
    """The stated draws stand in for the sampler: ``hdi_prob=`` and ``rope=``
    of the public function lead to the numbers of R."""
    az = pytest.importorskip("arviz")
    args, options, shapes = HEADLINE[name]
    function = name.split()[0]
    draws = pd.read_csv(HERE / "opt27_bayes_draws.csv")["draw"].to_numpy()
    posterior = {
        k: np.broadcast_to(draws.reshape((1, -1) + (1,) * len(s)), (1, len(draws)) + s)
        for k, s in shapes.items()
    }
    module = function.removeprefix("bayes_")
    monkeypatch.setattr(
        f"statspai.bayes.{module}._sample_model",
        lambda model, **kw: az.from_dict(posterior=posterior),
    )
    ref = REF["hdi"]
    for level in ("0.8", "0.95"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = getattr(sp, function)(
                data, *args, hdi_prob=float(level), rope=(-0.2, 1.3), **options
            )
        np.testing.assert_allclose(
            [out.hdi_lower, out.hdi_upper], ref[level], rtol=1e-12
        )
        assert out.prob_rope == pytest.approx(ref["rope"], rel=1e-12)
        assert out.posterior_mean == pytest.approx(ref["mean"], rel=1e-12)


def test_random_effect_scales_without_the_random_effect_are_refused(data):
    from statspai.exceptions import MethodIncompatibility

    for option, home in (("prior_unit_sigma", "unit="), ("prior_time_sigma", "time=")):
        with pytest.raises(MethodIncompatibility, match=option) as caught:
            sp.bayes_did(data, "y", "treat", "post", **{option: 2.0})
        assert home in caught.value.recovery_hint


def test_each_instrument_alone_is_the_model_with_one_instrument(
    build, data, monkeypatch
):
    az = pytest.importorskip("arviz")
    single = [
        build("bayes_iv", data, "y", "c", z, prior_late=(0.3, 2.1)) for z in ("z", "z2")
    ]
    seen = []

    def record(model, **kwargs):
        seen.append(model)
        return az.from_dict(posterior={"late": np.linspace(0, 1, 200).reshape(2, 100)})

    monkeypatch.setattr("statspai.bayes.iv._sample_model", record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the stand-in draws do not mix
        out = sp.bayes_iv(
            data, "y", "c", ["z", "z2"], per_instrument=True, prior_late=(0.3, 2.1)
        )
    assert list(out.instrument_summaries) == ["z", "z2"]
    assert len(seen) == 3  # the pooled model, then one per instrument
    at = {
        "pi_intercept": 0.1,
        "pi_Z": [0.7],
        "sigma_v": 0.9,
        "alpha": 0.8,
        "late": 0.45,
        "rho_cf": -0.2,
        "sigma_eps": 1.05,
    }
    for sub, alone in zip(seen[1:], single):
        at_sub = dict(at)
        if np.ndim(sub["pi_Z"].eval()) == 0:
            at_sub["pi_Z"] = 0.7
        assert _logp(sub, at_sub) == _logp(alone, at_sub)


@pytest.mark.parametrize("selection", ["uniform", "normal"])
def test_curve_on_a_stated_grid(data, monkeypatch, selection):
    # the curve is a function of the draws of its coefficients alone
    az = pytest.importorskip("arviz")
    draws = np.random.default_rng(1).normal([0.5, -0.3, 0.2], 0.1, size=(2, 100, 3))
    monkeypatch.setattr(
        "statspai.bayes.mte._sample_model",
        lambda model, **kw: az.from_dict(posterior={"b_mte": draws}),
    )
    grid = np.array([0.1, 0.4, 0.9])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.bayes_mte(
            data, "y", "D", "z", poly_u=2, u_grid=grid, selection=selection
        )
    a = grid if selection == "uniform" else stats.norm.ppf(grid)
    flat = draws.reshape(-1, 3)
    want = flat @ np.stack([np.ones(3), a, a**2])
    np.testing.assert_allclose(out.mte_curve["u"], grid)
    np.testing.assert_allclose(
        out.mte_curve["posterior_mean"], want.mean(axis=0), rtol=1e-12
    )
    np.testing.assert_allclose(
        out.mte_curve["posterior_sd"], want.std(axis=0, ddof=1), rtol=1e-12
    )
    # the effect reported next to it is the mean height over the grid
    area = np.sum(0.5 * (want[:, 1:] + want[:, :-1]) * np.diff(grid), axis=1)
    assert out.posterior_mean == pytest.approx(area.mean() / 0.8, rel=1e-12)
