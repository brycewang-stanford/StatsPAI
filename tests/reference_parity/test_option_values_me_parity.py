"""Mixed models outside the logit: covariances, slopes, crossed, clustered.

``sp.meprobit``, ``sp.mecloglog``, ``sp.mepoisson``, ``sp.menbreg``,
``sp.megamma``, ``sp.meologit``, ``sp.meoprobit`` and ``sp.meglm`` for the
values of ``cov_type=``, ``x_random=``, ``noconstant=``, ``crossed=``,
``trials=`` and ``vce=`` that no earlier comparison used. glmmTMB is the
reference of the Laplace approximation and Stata 18 of the ordered outcomes
and the clustered variances (``_fixtures/_generate_option_values_me_*``).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "option_values_me_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "option_values_me_Stata.csv", skipinitialspace=True)
OUTCOME = {
    "meprobit": "ybin",
    "mecloglog": "ybin",
    "mepoisson": "ycnt",
    "menbreg": "ynbs",
    "megamma": "ygam",
}
FAMILY = {
    "meprobit": ("binomial", "probit"),
    "mecloglog": ("binomial", "cloglog"),
    "mepoisson": ("poisson", "log"),
    "menbreg": ("nbinomial", "log"),
    "megamma": ("gamma", "log"),
}
SLOPE = {
    "identity": {"x_random": ["x"], "cov_type": "identity"},
    "independent": {"x_random": ["x"], "cov_type": "diagonal"},
    "unstructured": {"x_random": ["x"], "cov_type": "unstructured"},
    "slope": {"x_random": ["x"], "noconstant": True},
}


def _data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "glmm_multilevel_data.csv")
    by_rater = 1 + d["rater"] % 3
    count = np.floor(5 * d["ygam"])
    return d.assign(
        ys=np.minimum(d["ycnt"], 6),
        m=6,
        ynbs=count,
        ynbr=count * by_rater,
        ygr=d["ygam"] * by_rater,
    )


def _close(ours, theirs, scale=None) -> None:
    ours, theirs = np.ravel(ours).astype(float), np.ravel(theirs).astype(float)
    scale = np.abs(theirs) if scale is None else np.maximum(np.abs(theirs), scale)
    np.testing.assert_allclose((ours - theirs) / scale, 0, atol=1e-6)


def _match_tmb(fit, ref) -> None:
    names = ["_cons" if n == "(Intercept)" else n for n in ref["names"]]
    assert fit.log_likelihood == pytest.approx(ref["ll"], rel=1e-10)
    _close(fit.params[names], ref["b"], np.array(ref["se"]))
    _close(fit.std_errors[names], ref["se"])
    comp, comp_se = fit.variance_components, fit.variance_components_se
    var = [n for n in comp if n.startswith("var(")]
    # one variance for all effects under "identity"
    size = len(var)
    _close([comp[n] for n in var], np.broadcast_to(ref["var"], size))
    _close([comp_se[n] for n in var], np.broadcast_to(ref["se_var"], size))
    if "cov" in ref:
        _close(comp["cov(_cons,x)"], ref["cov"], ref["se_cov"])
        _close(comp_se["cov(_cons,x)"], ref["se_cov"])
    if "disp" in ref:
        # glmmTMB: log size (nbinom2) and log shape (Gamma)
        name = [n for n in comp if n.startswith("dispersion")][0]
        value = np.exp(-ref["disp"])
        _close(comp[name], value)
        _close(comp_se[name], value * ref["se_disp"])


@pytest.mark.parametrize("command", list(OUTCOME))
@pytest.mark.parametrize("structure", list(SLOPE))
def test_random_slopes(structure, command):
    fit = getattr(sp, command)(
        _data(), OUTCOME[command], ["x", "grp"], "cl", tol=1e-12, **SLOPE[structure]
    )
    _match_tmb(fit, R[f"{structure}_{command}"])


@pytest.mark.parametrize("command", list(OUTCOME))
def test_crossed_factors(command):
    y = {"menbreg": "ynbr", "megamma": "ygr"}.get(command, OUTCOME[command])
    fit = getattr(sp, command)(
        _data(), y, ["x", "grp"], ["rater", "cl"], crossed=True, tol=1e-12
    )
    _match_tmb(fit, R[f"crossed_{command}"])


@pytest.mark.parametrize("command", ["meprobit", "mecloglog", "melogit"])
def test_binomial_denominators(command):
    fit = getattr(sp, command)(_data(), "ys", ["x", "grp"], "cl", trials="m", tol=1e-12)
    _match_tmb(fit, R[f"trials_{command}"])


@pytest.mark.parametrize("command", list(OUTCOME))
def test_meglm_is_the_named_command(command):
    """Same estimates, so the comparisons above are also those of the
    ``family=`` and ``link=`` values."""
    family, link = FAMILY[command]
    args = (_data(), OUTCOME[command], ["x", "grp"], "cl")
    named = getattr(sp, command)(*args)
    for options in ({"family": family, "link": link},):
        fit = sp.meglm(*args, **options)
        np.testing.assert_array_equal(fit.params, named.params)
        np.testing.assert_array_equal(fit.std_errors, named.std_errors)


def _match_stata(fit, key: str) -> None:
    ref = STATA[STATA["key"] == key].set_index("coef")
    assert "ERROR" not in ref.index and len(ref) > 0
    assert fit.log_likelihood == pytest.approx(ref["b"]["ll"], rel=1e-10)
    comp, comp_se = fit.variance_components, fit.variance_components_se
    seen = 0
    for name, b, se in ref.drop(index="ll")[["b", "se"]].itertuples():
        seen += 1
        eq, _, term = name.rpartition(":")
        if eq:
            ours, ours_se = fit.params[term], fit.std_errors[term]
        elif name.startswith("/cut"):
            j = int(name[4:]) - 1
            ours, ours_se = fit.thresholds.iloc[j], fit.thresholds_se.iloc[j]
        elif name == "/lnalpha":
            alpha = comp["dispersion(alpha)"]
            ours, ours_se = np.log(alpha), comp_se["dispersion(alpha)"] / alpha
        elif name == "/logs":  # Stata: half the log dispersion
            phi = comp["dispersion(phi)"]
            ours, ours_se = np.log(phi) / 2, comp_se["dispersion(phi)"] / phi / 2
        else:
            label = {
                "/var(x[cl])": ("var(x)", "var(x|cl)"),
                "/var(_cons[cl])": ("var(_cons)", "var(_cons|cl)"),
                "/cov(x[cl],_cons[cl])": ("cov(_cons,x)",),
                "/var(e.ycon)": ("var(Residual)", "dispersion(sigma2)"),
            }[name]
            label = [n for n in label if n in comp][0]
            ours, ours_se = comp[label], comp_se[label]
        _close(ours, b, se)
        _close(ours_se, se)
    assert seen >= 4


# 13 points integrate the random effects closely enough: Stata, which holds the
# nodes fixed within a Newton step, then stops at the same maximum
@pytest.mark.parametrize("command", ["meologit", "meoprobit"])
@pytest.mark.parametrize("structure", list(SLOPE))
def test_ordered_random_slopes(structure, command):
    fit = getattr(sp, command)(
        _data(),
        "yord",
        ["x", "grp"],
        "cl",
        nAGQ=13,
        tol=1e-12,
        **SLOPE[structure],
    )
    _match_stata(fit, f"{structure}_{command}")


CLUSTERED = {
    **OUTCOME,
    "menbreg": "ycnt",
    "meologit": "yord",
    "meoprobit": "yop",
}


@pytest.mark.parametrize("command", list(CLUSTERED))
def test_clustered_above_the_group(command):
    fit = getattr(sp, command)(
        _data(),
        CLUSTERED[command],
        ["x", "grp"],
        "cl",
        nAGQ=13,
        vce="cluster",
        cluster="reg",
        tol=1e-12,
    )
    _match_stata(fit, f"cluster_{command}")


def test_gaussian_identity():
    fit = sp.meglm(
        _data(),
        "ycon",
        ["x", "grp"],
        "cl",
        family="gaussian",
        link="identity",
        nAGQ=13,
        vce="cluster",
        cluster="reg",
        tol=1e-12,
    )
    _match_stata(fit, "gauss_meglm")
