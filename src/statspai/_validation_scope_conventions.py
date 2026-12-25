"""The ``convention`` dimension of the validation-scope maps.

Several estimators keep a default that differs from R or Stata by a
documented convention and take an argument that returns the reference's own
number (``regress(cluster_df="per_term")``, ``etwfe(ssc="stata")``,
``nbreg(information="expected")``, ...). This module, registered after every
other map, adds one dimension to those maps: ``"default"`` for the default of
the function and one value per setting that was compared. Existing rows
describe the default; the rows added here describe the switch.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_RP = "tests/reference_parity/"
SWITCHES = _RP + "test_convention_switches_parity.py"
JACOBIAN = _RP + "test_etwfe_jacobian_parity.py"
ETWFE_W = "tests/test_etwfe_weights_reference.py"
ETWFE_OPT = _RP + "test_etwfe_options_parity.py"
DML = _RP + "test_dml_options_doubleml_parity.py"
XTABOND = _RP + "test_xtabond_options_parity.py"
LDV2 = _RP + "test_ldv2_options_parity.py"
POST = _RP + "test_scope_post_parity.py"
FE_DELTA = "tests/test_margins_fe_delta.py"
IV_TWOWAY = _RP + "test_iv_twoway_conventions_parity.py"
IV_GMM_TWOWAY = _RP + "test_iv_gmm_twoway_parity.py"
DID2 = _RP + "test_scope_did2_options_parity.py"

INT_LDV = _RP + "test_intervals_ldv_parity.py"
INT_DID = _RP + "test_intervals_did_parity.py"
INT_MISC = _RP + "test_intervals_misc_parity.py"
INT_MARGINS = _RP + "test_intervals_margins_parity.py"

EST_SE = ("estimate", "se")
EST_SE_CI = ("estimate", "se", "interval")
_Config = Dict[str, Tuple[str, ...]]
_New = Tuple[str, _Config, Tuple[str, ...], str, str]


def _info(result: Any) -> Dict[str, Any]:
    return dict(getattr(result, "model_info", None) or {})


def _reader(
    key: str, values: Mapping[Any, str], other: str = "default"
) -> Callable[[Any], str]:
    """The convention recorded by a fit under ``model_info[key]``."""

    def read(result: Any) -> str:
        return values.get(_info(result).get(key), other)

    return read


def _regress(result: Any) -> str:
    info = _info(result)
    if info.get("cluster_df") == "per_term":
        return "per_term"
    return str(info.get("convention") or "default")


def _by_name(_: Any) -> Optional[str]:  # pragma: no cover - by-name maps
    return None


def register(vs: Any) -> None:
    """Extend the maps in ``vs.SCOPES`` with their ``convention`` dimension."""
    scopes, Row = vs.SCOPES, vs._Row

    def extend(
        function: str,
        values: Sequence[str],
        read: Callable[[Any], Optional[str]],
        rows: Sequence[_New],
        invariant: Tuple[str, ...] = ("estimate",),
        existing: Callable[[Any], str] = lambda row: "default",
    ) -> Any:
        scope = scopes[function]
        base = scope.extract

        def extract(result: Any) -> Dict[str, Optional[str]]:
            return {**base(result), "convention": read(result)}

        old: List[Any] = [
            dataclasses.replace(
                row,
                config={**row.config, "convention": frozenset({existing(row)})},
            )
            for row in scope.rows
        ]
        new = [
            Row(
                "T2",
                artifact,
                {dim: frozenset(vals) for dim, vals in config.items()},
                outputs,
                compares,
                call,
            )
            for artifact, config, outputs, compares, call in rows
        ]
        reasons = dict(scope.invariant)
        if invariant:
            reasons["convention"] = (
                invariant,
                (
                    "it sets the variance only"
                    if "se" not in invariant
                    else "it sets the reference distribution only"
                ),
            )
        scopes[function] = dataclasses.replace(
            scope,
            domains={**scope.domains, "convention": ("default", *values)},
            extract=extract,
            rows=(*old, *new),
            invariant=reasons,
            defaults={**scope.defaults, "convention": "default"},
        )
        return scopes[function]

    extend(
        "regress",
        ("stata", "clubsandwich", "per_term"),
        _regress,
        [
            (
                SWITCHES,
                {"vce": ("cr3",), "weights": ("none",), "convention": ("stata",)},
                EST_SE,
                "vce='jackknife', convention='stata' vs Stata regress, "
                "vce(jackknife, cluster(g) mse), 5e-7 (single-precision "
                "replicates in Stata)",
                "sp.regress(data, vce='jackknife', cluster=..., convention='stata')",
            ),
            (
                SWITCHES,
                {
                    "vce": ("cr2",),
                    "weights": ("set",),
                    "convention": ("clubsandwich",),
                },
                EST_SE,
                "weighted CR2 with convention='clubsandwich' vs "
                "clubSandwich::vcovCR(inverse_var = TRUE), 1e-10",
                "sp.regress(data, vce='cr2', weights=..., convention='clubsandwich')",
            ),
            (
                SWITCHES,
                {
                    "vce": ("cluster_multiway",),
                    "weights": ("none", "set"),
                    "convention": ("per_term",),
                },
                EST_SE,
                "cluster_df='per_term' vs Stata 18 regress, vce(cluster a b), "
                "unweighted and [aw=], 1e-10",
                "sp.regress(data, cluster=[a, b], cluster_df='per_term')",
            ),
        ],
    )

    scopes["ivreg"] = extend(
        "iv",
        ("raw_twoway",),
        _reader("psd_correct", {False: "raw_twoway"}),
        [
            (
                SWITCHES,
                {
                    "estimator": ("2sls", "liml", "fuller"),
                    "vce": ("cluster_multiway",),
                    "identification": ("just", "over"),
                    "absorb": ("none",),
                    "small": ("true",),
                    "convention": ("raw_twoway",),
                },
                EST_SE,
                "psd_correct=False vs Stata ivreg2, cluster(g yr) small, for "
                "2SLS, LIML and Fuller(1), 1e-10",
                "sp.iv(data, method=..., cluster=[a, b], psd_correct=False)",
            ),
            (
                IV_TWOWAY,
                {
                    "estimator": ("2sls", "liml", "fuller"),
                    "vce": ("cluster_multiway",),
                    "identification": ("over",),
                    "absorb": ("none",),
                    "small": ("true", "false"),
                    "convention": ("raw_twoway",),
                },
                EST_SE,
                "Stata ivreg2, cluster(g yr) with and without small: SEs, "
                "p-values and limits from sp.iv and sp.ivreg, 1e-9",
                "sp.ivreg(F, data, cluster=[a, b], psd_correct=False, small=False)",
            ),
            (
                IV_TWOWAY,
                {
                    "estimator": ("2sls", "liml"),
                    "vce": ("cluster_multiway",),
                    "identification": ("over",),
                    "absorb": ("set",),
                    "small": ("true",),
                    "convention": ("raw_twoway",),
                },
                EST_SE,
                "Stata ivreghdfe, absorb() cluster(g yr): SEs, p-values and "
                "limits, 1e-9",
                "sp.iv(F, data, cluster=[a, b], absorb=..., psd_correct=False)",
            ),
            (
                IV_TWOWAY,
                {
                    "estimator": ("2sls",),
                    "vce": ("cluster_multiway",),
                    "identification": ("over",),
                    "absorb": ("none", "set"),
                    "small": ("true",),
                    "convention": ("default",),
                },
                EST_SE,
                "R fixest IV, cluster = ~g + yr, with and without fixed "
                "effects: SEs, p-values and limits, 1e-9",
                "sp.iv(F, data, cluster=[a, b], absorb=...)",
            ),
            (
                IV_GMM_TWOWAY,
                {
                    "estimator": ("gmm",),
                    "vce": ("cluster_multiway",),
                    "identification": ("over",),
                    "absorb": ("none",),
                    "small": ("true", "false"),
                    "convention": ("default",),
                },
                EST_SE,
                "Stata ivreg2, gmm2s cluster(g t), with and without small: "
                "coefficients, SEs, p-values, limits and J, 1e-9",
                "sp.iv(F, data, method='gmm', cluster=[a, b])",
            ),
        ],
        existing=lambda row: (
            "raw_twoway" if "the raw two-way matrix" in row.compares else "default"
        ),
    )

    expected = _reader("information", {"expected": "expected"})
    drop = {"perfect_prediction": ("drop",), "convention": ("expected",)}
    extend(
        "probit",
        ("expected",),
        expected,
        [
            (
                SWITCHES,
                {"vce": ("classical",), "weights": ("none",), **drop},
                EST_SE,
                "information='expected' vs R glm(binomial(probit)), 1e-6",
                "sp.probit(formula, data, information='expected')",
            ),
            (
                SWITCHES,
                {"vce": ("hc0", "hc1"), "weights": ("none", "set"), **drop},
                EST_SE,
                "information='expected' vs R sandwich::vcovHC on glm, 1e-7",
                "sp.probit(formula, data, robust=..., information='expected')",
            ),
        ],
    )
    extend(
        "nbreg",
        ("expected",),
        expected,
        [
            (
                SWITCHES,
                {
                    "vce": ("classical",),
                    "weights": ("none", "set"),
                    "dispersion": ("nb2",),
                    "convention": ("expected",),
                },
                EST_SE,
                "information='expected' (conditional on the dispersion) vs R "
                "MASS::glm.nb, 1e-8; HC0 / HC1 vs sandwich::vcovHC likewise",
                "sp.nbreg(formula, data, information='expected')",
            ),
        ],
    )

    stata_ssc = _reader("ssc_convention", {"stata": "stata"})
    linear: _Config = {
        "family": ("linear",),
        "panel": ("true",),
        "cgroup": ("notyet", "nevertreated"),
        "controls": ("none",),
        "xvar": ("none",),
        "agg_weights": ("estimation",),
        "convention": ("stata",),
    }
    glm: _Config = {
        "family": ("poisson", "logit"),
        "cgroup": ("notyet", "nevertreated"),
        "fe": ("cohort",),
        "hettype": ("timecohort",),
        "scale": ("response",),
        "response_se": ("unconditional",),
        "controls": ("none",),
        "xvar": ("none",),
        "weights": ("none",),
        "convention": ("stata",),
    }
    richardson = (
        "every aggregation vs etwfe::emfx with a Richardson Jacobian: estimates "
        "1e-9, SEs 1e-7"
    )
    plain: _Config = {
        **linear,
        "convention": ("default",),
        "weights": ("none",),
    }
    extend(
        "etwfe",
        ("stata",),
        stata_ssc,
        [
            (
                ETWFE_W,
                {**linear, "weights": ("none", "set")},
                EST_SE,
                "ssc='stata' vs Stata jwdid + estat, two panels, weighted and "
                "not, every aggregation, 1e-9",
                "sp.etwfe(data, ssc='stata')",
            ),
            (JACOBIAN, plain, EST_SE, richardson, "sp.etwfe(data)"),
            (
                JACOBIAN,
                {**plain, "panel": ("false",), "cgroup": ("notyet",)},
                EST_SE,
                richardson,
                "sp.etwfe(data, panel=False)",
            ),
            (
                JACOBIAN,
                {**plain, "panel": ("false",), "cgroup": ("notyet",)},
                EST_SE,
                "Stata jwdid without ivar() + estat, every aggregation, 1e-9",
                "sp.etwfe(data, panel=False)",
            ),
            (
                JACOBIAN,
                {**plain, "weights": ("set",), "agg_weights": ("unit",)},
                EST_SE,
                richardson,
                "sp.etwfe(data, weights=...)",
            ),
        ],
    )
    extend(
        "etwfe_glm",
        ("stata",),
        stata_ssc,
        [
            (
                ETWFE_OPT,
                glm,
                EST_SE,
                "ssc='stata' vs Stata jwdid, method(poisson | logit) + estat, "
                "vce(unconditional), every aggregation, 1e-9",
                "sp.etwfe(panel, ssc='stata')",
            ),
        ],
    )

    ports = {"doubleml_r": "doubleml_r", "doubleml_py": "doubleml_py"}
    repeated: _Config = {
        "learners": ("linear",),
        "n_folds": ("5",),
        "n_rep": (">1",),
    }
    plr = {**repeated, "model": ("plr",), "ipw": ("n/a",)}
    extend(
        "dml",
        tuple(ports),
        _reader("se_aggregation", ports),
        [
            (
                DML,
                {
                    **plr,
                    "score": ("partialling out", "iv-type"),
                    "convention": ("doubleml_py",),
                },
                EST_SE,
                "se_aggregation='doubleml_py' vs Python DoubleML, n_rep = 3",
                "sp.dml(df, n_rep=3, se_aggregation='doubleml_py')",
            ),
            (
                DML,
                {
                    **repeated,
                    "model": ("irm",),
                    "score": ("ate",),
                    "ipw": ("trim0.01",),
                    "convention": ("doubleml_py",),
                },
                EST_SE,
                "se_aggregation='doubleml_py' vs Python DoubleML, n_rep = 3",
                "sp.dml(df, n_rep=3, se_aggregation='doubleml_py')",
            ),
            (
                DML,
                {**plr, "score": _R_SCORES, "convention": ("doubleml_r",)},
                EST_SE,
                "se_aggregation='doubleml_r' vs R DoubleML, n_rep = 3",
                "sp.dml(df, n_rep=3, se_aggregation='doubleml_r')",
            ),
        ],
    )

    dynamic: _Config = {
        "steps": ("onestep",),
        "cluster": ("unit",),
        "collapse": ("false",),
        "gmm_window": ("default",),
        "regressors": ("x",),
        "lags": ("1",),
        "panel": ("gap_free",),
        "convention": ("xtabond2",),
    }
    gmm = (*EST_SE, "diagnostic")
    text = (
        "sigma2_divisor='n' vs xtabond2: coefficients and SEs 1e-8, Sargan "
        "statistic 1e-9"
    )
    difference = {**dynamic, "model": ("difference",), "robust": ("false",)}
    system = {**dynamic, "model": ("system_h3_iv_both",), "robust": ("false",)}
    divisor = _reader("sigma2_divisor", {"n": "xtabond2"})
    call = "sp.xtabond(data, sigma2_divisor='n')"
    system_row = (XTABOND, {**system, "transform": ("fd",)}, gmm, text, call)
    extend(
        "xtabond",
        ("xtabond2",),
        divisor,
        [
            (XTABOND, {**difference, "transform": ("fd", "fod")}, gmm, text, call),
            system_row,
        ],
    )
    extend("xtdpdsys", ("xtabond2",), divisor, [system_row])

    extend(
        "hurdle",
        ("stata",),
        _reader("ssc", {"stata": "stata"}),
        [
            (
                LDV2,
                {
                    "vce": ("robust", "cluster"),
                    "count_model": ("poisson", "negbin", "nb1"),
                    "dispersion": ("interior",),
                    "convention": ("stata",),
                },
                (*EST_SE, "interval"),
                "ssc='stata': the count part vs Stata tpoisson / tnbreg on the "
                "positives, SEs, p-values and limits",
                "sp.hurdle(formula, data, ssc='stata')",
            ),
        ],
    )

    extend(
        "ddd",
        ("n", "n-1"),
        _reader("ssc", {"n": "n", "n-1": "n-1"}),
        [
            (
                DID2,
                {
                    "method": ("dr", "reg", "ipw"),
                    "vce": ("analytic",),
                    "covariates": ("none", "set"),
                    "weights": ("none",),
                    "crit_dist": ("normal",),
                    "convention": ("n-1",),
                },
                EST_SE_CI,
                "ssc='n-1' vs R triplediff::ddd with two periods, with and "
                "without covariates, 1e-6",
                "sp.ddd(data, method='dr', id=..., ssc='n-1')",
            ),
        ],
    )

    extend(
        "lincom",
        ("residual",),
        _by_name,
        [
            (
                POST,
                {
                    "fit": ("ols",),
                    "vce": ("twoway_per_term", "cr2"),
                    "weights": ("none",),
                    "level": ("95", "90"),
                    "convention": ("residual",),
                },
                (*EST_SE, "interval"),
                "crit_dist='residual' vs Stata 18 lincom, which uses t(N - K) "
                "after these variances: p-value and limits, 1e-6",
                "sp.lincom(fit, expression, crit_dist='residual')",
            ),
        ],
        invariant=EST_SE,
    )

    cell: _Config = {
        "fit": ("fepois",),
        "offset": ("none",),
        "slope": ("dydx",),
        "method": ("ame",),
        "at": ("none",),
        "term": ("continuous",),
        "predict": ("default",),
        "variance": ("delta",),
        "subset": ("none",),
        "level": ("95",),
        "convention": ("poisson_ssc",),
    }
    extend(
        "margins",
        ("poisson_ssc", "normal"),
        _by_name,
        [
            *(
                (
                    FE_DELTA,
                    {**cell, "vce": vce, "weights": weights},
                    EST_SE,
                    "after sp.fepois(ssc=sp.ssc('poisson')) vs Stata 18 poisson + "
                    "margins, 1e-8 (vce(robust) as a cluster on the row)",
                    "sp.margins(fit, data=data)",
                )
                for vce, weights in (
                    (("classical", "robust", "cluster"), ("none",)),
                    (("cluster",), ("sampling",)),
                )
            ),
            *(
                (
                    POST,
                    {
                        **cell,
                        "fit": (fit,),
                        "vce": vce,
                        "weights": ("none",),
                        "convention": ("normal",),
                    },
                    EST_SE_CI,
                    "crit_dist='normal' vs Stata 18 margins without df(), which "
                    "uses z after ivregress small, xtreg fe and reghdfe: p-value "
                    "and limits, 1e-6",
                    "sp.margins(fit, data, crit_dist='normal')",
                )
                for fit, vce in (
                    ("iv", ("classical", "robust", "cluster")),
                    ("panel_fe", ("classical", "cluster")),
                    ("feols", ("classical", "robust", "cluster")),
                )
            ),
        ],
    )

    # crit_dist= of the functions whose default is one program's reference
    # distribution and whose switch is the other's: estimates and SEs as before
    def crit(function: str, value: str, rows: Sequence[_New]) -> None:
        def read(result: Any) -> str:
            from ._validation_scope_tsml import _call_options

            return (
                value if _call_options(result).get("crit_dist") == value else "default"
            )

        extend(function, (value,), read, rows, invariant=("estimate", "se"))

    one = ("none",)
    crit(
        "tobit",
        "t",
        [
            (
                INT_LDV,
                {
                    "method": ("mle",),
                    "censoring": ("left", "right", "two_sided"),
                    "vce": vce,
                    "weights": weights,
                    "convention": ("t",),
                },
                EST_SE_CI,
                "crit_dist='t' vs Stata tobit: t(N - number of slopes), "
                "clustered or not, 1e-6",
                "sp.tobit(..., crit_dist='t')",
            )
            for vce, weights in (
                (("classical", "robust", "cluster"), one),
                (("robust", "cluster"), ("set",)),
            )
        ],
    )
    crit(
        "heckman",
        "t",
        [
            (
                INT_LDV,
                {
                    "method": ("twostep", "ml"),
                    "vce": ("classical",),
                    "weights": one,
                    "convention": ("t",),
                },
                EST_SE_CI,
                "crit_dist='t' vs R sampleSelection: t(N - parameters), 1e-6",
                "sp.heckman(..., crit_dist='t')",
            )
        ],
    )
    crit(
        "glm",
        "t",
        [
            (
                INT_LDV,
                {
                    "family_link": families,
                    "vce": ("classical",),
                    "weights": one,
                    "information": (information,),
                    "convention": ("t",),
                },
                EST_SE_CI,
                "crit_dist='t' vs R summary.glm, families with an estimated "
                "dispersion: t(N - K), 1e-6",
                "sp.glm(..., crit_dist='t')",
            )
            for families, information in (
                (("gamma_log", "inverse_gaussian_log"), "expected"),
                (("gaussian_identity",), "observed"),
            )
        ],
    )
    crit(
        "gardner_did",
        "t",
        [
            (
                INT_DID,
                {
                    "vce": ("analytic",),
                    "weights": one,
                    "covariates": one,
                    "event_study": (events,),
                    "form": (form,),
                    "convention": ("t",),
                },
                EST_SE_CI,
                "crit_dist='t' vs R did2s: t with the residual degrees of freedom "
                "of the second stage, 1e-6",
                "sp.gardner_did(..., crit_dist='t')",
            )
            for events, form in (("off", "first_treat"), ("on", "general"))
        ],
    )
    extend(
        "contrast",
        ("normal",),
        _by_name,
        [
            (
                INT_MARGINS,
                {
                    "fit": ("iv",),
                    "vce": ("cluster",),
                    "weights": one,
                    "offset": one,
                    "operator": ("reference",),
                    "effect": ("difference",),
                    "within": one,
                    "subset": one,
                    "level": ("95", "90"),
                    "convention": ("normal",),
                },
                EST_SE_CI,
                "crit_dist='normal' vs Stata 18 margins r.g after ivregress, small",
                "sp.contrast(f, d, 'g', crit_dist='normal')",
            )
        ],
        invariant=EST_SE,
    )
    extend(
        "kaplan_meier",
        ("normal",),
        lambda r: (
            "normal"
            if (getattr(r, "model_info", None) or {}).get("se_method")
            == "survey_linearization"
            and r.model_info.get("crit_dist") == "normal"
            else "default"
        ),
        [
            (
                INT_MISC,
                {
                    "vce": ("survey",),
                    "conf_type": ("log",),
                    "entry": one,
                    "weights": one,
                    "cluster": one,
                    "convention": ("normal",),
                },
                EST_SE_CI,
                "crit_dist='normal' vs R confint of a svykm object holding the "
                "product-limit curve and its svyrecvar variance, 1e-10",
                "sp.kaplan_meier(..., conf_type='log', crit_dist='normal')",
            )
        ],
        invariant=EST_SE,
    )
    crit(
        "cox",
        "normal",
        [
            (
                INT_MISC,
                {
                    "ties": ("efron",),
                    "strata": one,
                    "entry": one,
                    "vce": ("survey",),
                    "ssc": one,
                    "weights": one,
                    "tvc": one,
                    "convention": ("normal",),
                },
                EST_SE_CI,
                "design=, crit_dist='normal' vs R survey::svycoxph, 1e-6",
                "sp.cox(..., crit_dist='normal')",
            )
        ],
    )


#: Scores of the repeated-split fits R DoubleML ran.
_R_SCORES = ("partialling out", "iv-type")
