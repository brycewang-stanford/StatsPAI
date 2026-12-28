"""Options of the mediation estimators against R.

``_generate_opt27_mediation.R`` wrote both fixtures. cmedR 0.1.1 gives the
weighted regression, inverse-probability and multiply robust estimates and
the cross-fitted ones. It has no option for the other cells (standard errors
of the weighting estimators, clusters, a logit outcome, targeted fits,
bounded probabilities, learners for interventional effects), so those are
composed in R from ``glm``, ``lm`` and ``geex::m_estimate``; the script stops
if a composed function does not return cmedR's number where cmedR has one,
or medshift's for the shifted mean.

The data have non-integer weights, integer weights with zeros, 12 clusters
of unequal size with non-consecutive ids, a binary and a continuous mediator
and a binary treatment-induced confounder.

Tolerance. cmedR leaves R's ``glm`` at its default stopping rule (a deviance
change of 1e-8), which moves a logit-based estimate by about 1e-8 of its
size. Composed cells run ``glm`` to convergence: 1e-9.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_mediation_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FX / "opt27_mediation.csv")
C, TWO, N = ["x1", "x2"], ["m1", "m2"], len(D)
G = D["g"].nunique()
NAT = ("TE", "NDE", "NIE")
PATHS = ("total", "direct", "via_M2", "via_M1")
INT = ("OE", "IDE", "IIE")
CENS = dict(censor=(0.01, 0.99), censor_quantile="linear")


def _logit():
    return LogisticRegression(C=np.inf, tol=1e-12, max_iter=5000, solver="newton-cg")


def _table(result, names, column="estimate"):
    return result.detail.set_index("effect").loc[list(names), column].to_numpy()


# --------------------------------------------------------- estimates of cmedR


@pytest.mark.parametrize(
    "cell, mediators, names, options",
    [
        ("lin_nat", "m2", NAT, dict(effect="natural", m=1)),
        (
            "lin_joint_x",
            TWO,
            NAT,
            dict(
                m=[1, 0.5],
                treat_by_covariates=True,
                mediator_by_covariates=True,
                at="means",
            ),
        ),
        (
            "lin_paths_x",
            TWO,
            PATHS,
            dict(
                effect="paths",
                treat_by_covariates=True,
                mediator_by_covariates=True,
                at="means",
            ),
        ),
        ("rwr", "m2", INT, dict(effect="interventional", post_confounders=["lb"])),
    ],
)
def test_weighted_linear_models(cell, mediators, names, options):
    r = sp.mediate_linear(D, "y", "trt", mediators, C, weights="w", **options)
    want = R[cell][: len(names)]
    np.testing.assert_allclose(_table(r, names), want, rtol=1e-10)


@pytest.mark.parametrize("tag", ["none", "cens"])
@pytest.mark.parametrize(
    "cell, mediators, names, options",
    [
        ("ipw_nat", TWO, NAT, dict(effect="natural")),
        ("ipw_paths", TWO, PATHS, dict(effect="paths")),
        ("ipw_cde", "m1", ("CDE",), dict(effect="cde", m=1)),
        ("ipw_vent", "m1", INT, dict(effect="interventional", post_confounders=["lb"])),
    ],
)
def test_weighted_ipw(cell, tag, mediators, names, options):
    kw = dict(options, weights="w", n_boot=2, **(CENS if tag == "cens" else {}))
    r = sp.mediate_ipw(D, "y", "trt", mediators, C, **kw)
    want = np.atleast_1d(R[f"{cell}_{tag}"])
    np.testing.assert_allclose(_table(r, names), want, rtol=1e-7)


@pytest.mark.parametrize("med, m", [("m1", 1), ("m2", 0.5)])
def test_weights_from_the_mediator_density(med, m):
    """A logit model with weights, a normal one without."""
    kw = dict(weights="w") if med == "m1" else {}
    r = sp.mediate_ipw(
        D, "y", "trt", med, C, effect="natural", density="mediator", n_boot=2, **kw
    )
    np.testing.assert_allclose(_table(r, NAT), R[f"wd_{med}"], rtol=1e-9)
    kw.update(effect="cde", interaction=False, n_boot=2)
    a = sp.mediate_ipw(D, "y", "trt", med, C, m=m, **kw)
    np.testing.assert_allclose(a.estimate, R[f"wcde_{med}"], rtol=1e-9)
    # without the product the effect does not depend on the mediator's level
    b = sp.mediate_ipw(D, "y", "trt", med, C, m=m + 3, **kw)
    assert a.estimate == b.estimate


@pytest.mark.parametrize("wt", ["w", "fw"])
def test_normal_mediator_density_with_weights(wt):
    """``fw`` holds zeros. ``lm`` does not count those rows in its residual
    standard error; they used to enter ours, and with it the ratio of the
    densities."""
    kw = dict(density="mediator", n_boot=2, weights=wt)
    r = sp.mediate_ipw(D, "y", "trt", "m2", C, effect="natural", **kw)
    np.testing.assert_allclose(_table(r, NAT), R[f"wd_m2_{wt}"], rtol=1e-9)
    if wt == "fw":
        a, b = (
            sp.mediate_ipw(
                d, "y", "trt", "m2", C, effect="cde", m=0.5, interaction=False,
                n_boot=2, weights=wt,
            ).estimate
            for d in (D, D[D[wt] > 0])
        )  # fmt: skip
        np.testing.assert_allclose([a, b], R["wcde_m2_fw"], rtol=1e-9)


def test_multiply_robust_estimates_of_cmedr():
    """Integer weights are cmedR on the repeated rows (zeros: left out)."""
    a = sp.mediate_mr(D, "y", "trt", "m2", C, effect="natural", weights="fw")
    np.testing.assert_allclose(_table(a, NAT), R["mr_fw"], rtol=1e-7)
    a = sp.mediate_mr(D, "y", "trt", TWO, C, effect="paths", weights="fw")
    np.testing.assert_allclose(_table(a, PATHS), R["mrpath_fw"], rtol=1e-7)
    a = sp.mediate_mr(D, "y", "trt", "m2", C, interaction=False)
    np.testing.assert_allclose(_table(a, NAT), R["mr_noint"], rtol=1e-7)


@pytest.mark.parametrize("treat_learner", [None, _logit()], ids=["default", "learner"])
def test_cross_fitted_effects_of_cmedr(treat_learner):
    """``dmlmed`` with least squares and logit learners, on its own folds.

    Its standard error is ``sd / sqrt(n)`` with the ``n - 1`` variance.
    """
    kw = dict(
        outcome_learner=LinearRegression(),
        treat_learner=treat_learner,
        fold_indices=D["fold"],
        nested_folds=1,
    )
    a = sp.mediate_mr(D, "y", "trt", "m2", C, **kw)
    b = sp.mediate_mr(D, "y", "trt", "m2", C, cluster="g", **kw)
    want = [R["dml"]["est"][k] for k in ("ATE", "NDE", "NIE")]
    np.testing.assert_allclose(_table(a, NAT), want, rtol=1e-7)
    se = _table(a, NAT, "se") * np.sqrt(N / (N - 1))
    np.testing.assert_allclose(se, R["dml"]["se"], rtol=1e-7)
    np.testing.assert_allclose(_table(b, NAT, "se"), R["dml"]["cluster_se"], rtol=1e-7)


# ------------------------------------------------------------- composed cells


def _check(call, cell, rtol=1e-9):
    names = list(cell)
    a, b = call(), call(cluster="g")
    want = np.array([cell[k] for k in names])
    np.testing.assert_allclose(_table(a, names), want[:, 0], rtol=rtol)
    np.testing.assert_allclose(_table(a, names, "se"), want[:, 1], rtol=rtol)
    np.testing.assert_allclose(_table(b, names, "se"), want[:, 2], rtol=rtol)
    np.testing.assert_array_equal(_table(a, names), _table(b, names))


MR = {
    "c_w": dict(weights="w"),
    "c_logit": dict(outcome_model="logit"),
    "c_logit_w": dict(outcome_model="logit", weights="w"),
    "c_tmle": dict(estimator="tmle"),
    "c_tmle_logit_w": dict(estimator="tmle", outcome_model="logit", weights="w"),
    "c_bounds": dict(propensity_bounds=(0.3, 0.7)),
    "c_normalize": dict(normalize=True),
    "c_normalize_w": dict(normalize=True, weights="w"),
}


@pytest.mark.parametrize("cell", sorted(MR))
def test_multiply_robust_options(cell):
    y = "yb" if "logit" in cell else "y"

    def call(**kw):
        return sp.mediate_mr(D, y, "trt", TWO, C, **MR[cell], **kw)

    _check(call, R[cell])


CF = {
    "cf_nat_flat": dict(nested_learner=DummyRegressor(), weights="w"),
    "cf_int": dict(),
    "cf_int_w": dict(weights="w", effect="interventional"),
    "cf_int_flat": dict(weights="w", nested_learner=DummyRegressor()),
}


@pytest.mark.parametrize("cell", sorted(CF))
def test_cross_fitted_learners(cell):
    """Interventional effects with a learner of the confounder, and a nested
    learner that is not the outcome learner (a constant)."""
    kw = dict(
        CF[cell],
        outcome_learner=LinearRegression(),
        fold_indices=D["fold"],
        nested_folds=1,
    )
    if "int" in cell:
        kw.update(post_confounders=["lb"], confounder_learner=_logit())

    def call(**more):
        return sp.mediate_mr(D, "y", "trt", "m2", C, **kw, **more)

    # sklearn's logit stops at a gradient of 1e-12: about 1e-9 on the effects
    _check(call, R[cell], 1e-7)


def test_learners_without_a_regression_to_fit_are_refused():
    with pytest.raises(MethodIncompatibility, match="nested_learner needs"):
        sp.mediate_mr(D, "y", "trt", "m2", C, nested_learner=LinearRegression())
    with pytest.raises(MethodIncompatibility, match="confounder_learner has nothing"):
        sp.mediate_mr(D, "y", "trt", "m2", C, confounder_learner=_logit())


@pytest.mark.parametrize(
    "function, options, named",
    [
        ("mediate_mr", dict(outcome_learner=1, interaction=False), "interaction"),
        ("mediate_mr", dict(outcome_learner=1, treat_by_covariates=True), "treat_by"),
        ("mediate_shift", dict(outcome_learner=1, interaction=False), "interaction"),
        ("mediate_shift", dict(nested_learner=1), "nested_learner"),
        ("mediate_ipw", dict(interaction=False), "interaction"),
        ("mediate_ipw", dict(mediator_model="linear"), "mediator_model"),
        ("mediate_ipw", dict(treat_by_covariates=True), "treat_by_covariates"),
        ("mediate_ipw", dict(m=1), "m would"),
        ("mediate_linear", dict(confounder_models="logit"), "confounder_models"),
    ],
)
def test_options_the_estimate_would_not_read_are_refused(function, options, named):
    """All of them used to be accepted and to change nothing."""
    kw = {k: LinearRegression() if "learner" in k else v for k, v in options.items()}
    with pytest.raises(MethodIncompatibility, match="would not be used") as err:
        getattr(sp, function)(D, "y", "trt", "m2", C, **kw)
    assert named in str(err.value)


SHIFT = {
    "sh_logit": (2, dict(outcome_model="logit")),
    "sh_mxc": (2, dict(mediator_by_covariates=True)),
    "sh_w": (0.4, dict(weights="w", fold_indices=D["fold"], normalize=True)),
    "sh_all": (
        3,
        dict(
            outcome_model="logit",
            mediator_by_covariates=True,
            weights="w",
            fold_indices=D["fold"],
        ),
    ),
    "sh_arms": (
        2,
        dict(
            outcome_learner=LinearRegression(),
            treat_learner=_logit(),
            fold_indices=D["fold"],
            nested_folds=1,
            weights="w",
        ),
    ),
    "sh_flat": (
        2,
        dict(
            outcome_learner=LinearRegression(),
            nested_learner=DummyRegressor(),
            fold_indices=D["fold"],
            nested_folds=1,
            normalize=True,
            weights="w",
        ),
    ),
}


@pytest.mark.parametrize("cell", sorted(SHIFT))
def test_incremental_shift_options(cell):
    delta, options = SHIFT[cell]
    y = "yb" if "outcome_model" in options else "y"

    def call(**kw):
        return sp.mediate_shift(D, y, "trt", TWO, C, delta=delta, **options, **kw)

    rtol = 1e-7 if cell == "sh_arms" else 1e-9
    _check(call, {k: R[cell][k] for k in ("direct", "indirect", "total")}, rtol)
    means = call().model_info["means"].iloc[0]
    got = means[["mediators_observed", "mediators_respond"]].astype(float)
    want = [R[cell]["fixed"][0], R[cell]["both"][0]]
    np.testing.assert_allclose(got, want, rtol=rtol)
    got = means[["se_mediators_observed", "se_mediators_respond"]].astype(float)
    want = [R[cell]["fixed"][1], R[cell]["both"][1]]
    np.testing.assert_allclose(got, want, rtol=rtol)


@pytest.mark.parametrize("cell", ["se_plain", "se_w", "se_w_cluster"])
@pytest.mark.parametrize("effect", ["natural", "paths"])
def test_ipw_robust_standard_errors(cell, effect):
    """``inference='robust'`` is the stacked sandwich of geex; with clusters
    ours has the factor G / (G - 1), which geex leaves out."""
    kw = {}
    if cell != "se_plain":
        kw["weights"] = "w"
    if cell == "se_w_cluster":
        kw["cluster"] = "g"
        assert R[cell]["G"] == G
    r = sp.mediate_ipw(D, "y", "trt", TWO, C, effect=effect, inference="robust", **kw)
    names = NAT if effect == "natural" else PATHS[1:]
    factor = np.sqrt((G - 1) / G) if "cluster" in kw else 1.0
    est, se = R[cell]["est"], R[cell]["se"]
    np.testing.assert_allclose(_table(r, names), [est[k] for k in names], rtol=1e-9)
    got = _table(r, names, "se") * factor
    np.testing.assert_allclose(got, [se[k] for k in names], rtol=1e-9)


@pytest.mark.parametrize("cell", ["lin_logit_plain", "lin_logit_w_cluster", "lin_w"])
def test_linear_interventional_standard_errors(cell):
    kw = {}
    if "logit" in cell:
        kw["confounder_models"] = "logit" if "plain" in cell else {"lb": "logit"}
    if "w" in cell.split("_"):
        kw["weights"] = "w"
    if "cluster" in cell:
        kw["cluster"] = "g"
    r = sp.mediate_linear(
        D, "y", "trt", "m2", C, effect="interventional", post_confounders=["lb"], **kw
    )
    factor = np.sqrt((G - 1) / G) if "cluster" in kw else 1.0
    est, se = R[cell]["est"], R[cell]["se"]
    np.testing.assert_allclose(_table(r, INT), [est[k] for k in INT], rtol=1e-9)
    got = _table(r, INT, "se") * factor
    np.testing.assert_allclose(got, [se[k] for k in INT], rtol=1e-9)
