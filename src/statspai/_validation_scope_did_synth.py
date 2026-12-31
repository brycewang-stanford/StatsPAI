"""Validation-scope maps for the DiD family's second line and its neighbours.

``sp.metalearner``, ``sp.lp_did``, ``sp.bacon_decomposition``, ``sp.drdid``,
``sp.ddd``, ``sp.stacked_did``, ``sp.gsynth``, ``sp.augsynth``,
``sp.rdbwselect``, ``sp.mccrary_test`` and ``sp.cic``.

Same contract as :mod:`statspai.validation_scope`: each row lists the
configurations its artifact runs and the outputs it compares, never more.
``tests/test_validation_scope_did_synth.py`` refits a sample of the rows and
asserts cells that must stay ``not_covered``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

_Labels = Dict[str, Optional[str]]

RP = "tests/reference_parity/"
R = "tests/r_parity/"
SCOPE = RP + "test_scope_did2_options_parity.py"

EST = ("estimate",)
EST_SE = ("estimate", "se")
EST_SE_CI = ("estimate", "se", "interval")

_FLAG: Dict[Any, str] = {True: "true", False: "false"}

SELECTORS = (
    "mserd",
    "msetwo",
    "msesum",
    "msecomb1",
    "msecomb2",
    "cerrd",
    "certwo",
    "cersum",
    "cercomb1",
    "cercomb2",
)


def register(add: Callable[[Any], None], vs: Any) -> None:
    """Add the eleven maps."""
    for build in (
        _metalearner,
        _lp_did,
        _bacon,
        _drdid,
        _ddd,
        _stacked_did,
        _gsynth,
        _augsynth,
        _rdbwselect,
        _mccrary,
        _cic,
    ):
        add(build(vs))


def _rows(vs: Any, base: Dict[str, List[str]]) -> Callable[..., Any]:
    """A row builder whose unnamed dimensions take the values in ``base``."""

    def row(
        kind: str,
        artifact: str,
        outputs: Any,
        compares: str,
        entry_point: str,
        **dims: List[str],
    ) -> Any:
        unknown = set(dims) - set(base)
        if unknown:  # pragma: no cover - a typo in this file
            raise KeyError(sorted(unknown))
        config = {k: vs._vals(*v) for k, v in {**base, **dims}.items()}
        return vs._Row(kind, artifact, config, outputs, compares, entry_point)

    return row


# --------------------------------------------------------------------------- #
#  sp.metalearner
# --------------------------------------------------------------------------- #


def _metalearner(vs: Any) -> Any:
    short = {"S": "s", "T": "t", "X": "x", "R": "r", "DR": "dr"}

    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        used = mi.get("nuisance_learners")
        treatment = mi.get("treatment_type")
        nuisance: Optional[str] = None
        if used is not None:
            pair = (used["outcome"], used["propensity"])
            parametric = ("linear", "logit" if treatment == "binary" else "linear")
            if pair == parametric:
                nuisance = "linear"
            elif pair == ("default", "default"):
                nuisance = "default"
            else:
                nuisance = "other"
        partition = mi.get("cross_fit_partition")
        return {
            "learner": short.get(str(mi.get("learner")).split("-")[0]),
            "treatment": treatment,
            "nuisance": nuisance,
            "folds": (
                None
                if partition is None
                else ("supplied" if partition == "fold_indices" else "default")
            ),
            "weights": vs._set(mi.get("weights")),
            "vce": "iid" if mi.get("cluster") is None else "cluster",
        }

    row = _rows(
        vs,
        dict(
            learner=["s", "t", "x", "r", "dr"],
            treatment=["binary"],
            nuisance=["linear"],
            folds=["default", "supplied"],
            weights=["none", "set"],
            vce=["iid", "cluster"],
        ),
    )
    call = "sp.metalearner("
    return vs._Scope(
        "metalearner",
        {
            "learner": ("s", "t", "x", "r", "dr"),
            "treatment": ("binary", "continuous"),
            "nuisance": ("default", "linear", "other"),
            "folds": ("default", "supplied"),
            "weights": ("none", "set"),
            "vce": ("iid", "cluster"),
        },
        extract,
        (
            row(
                "T2",
                SCOPE,
                EST_SE,
                "the cross-fitted AIPW average and its SE with least-squares and "
                "logit nuisances, five folds (the default partition and supplied "
                "ones), unweighted and weighted, iid and clustered, vs R lm / glm "
                "with sandwich::vcovHC / vcovCL, to 1e-6",
                call,
            ),
            row(
                "T2",
                SCOPE,
                EST_SE,
                "the R-learner's partially linear coefficient for a continuous "
                "treatment on the same folds, vs R lm with vcovHC / vcovCL",
                call,
                learner=["r"],
                treatment=["continuous"],
            ),
        ),
        note="nuisance 'linear' is LinearRegression for the outcome and an "
        "unpenalized LogisticRegression for a binary treatment "
        "(LinearRegression for a continuous one). 'default' (gradient boosting) "
        "and every other learner have no cross-language row; scikit-learn's "
        "LogisticRegression() is penalized and reads as 'other'. No R package "
        "takes these five learners with user folds, so the reference is a "
        "script of standard R commands, not a package's own estimator. The "
        "effect function is not an output of this map: it is compared on the "
        "same fits (test_scope_did2_options_parity.py) and with econml "
        "(test_metalearner_tools_parity.py).",
    )


# --------------------------------------------------------------------------- #
#  sp.lp_did
# --------------------------------------------------------------------------- #


def _lp_did(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        spells, first = mi.get("nonabsorbing") is not None, mi.get("first_treatment")
        if mi.get("one_off"):
            design = "one_off"
        elif spells:
            design = "spells_first" if first else "spells"
        else:
            design = "first" if first else "absorbing"
        lags = mi.get("y_lags") or mi.get("dy_lags")
        kinds = [
            name
            for name, on in (
                ("controls", mi.get("controls")),
                ("lags", lags),
                ("absorb", mi.get("absorb")),
            )
            if on
        ]
        pre_mean = mi.get("pre_mean")
        cluster, unit = mi.get("cluster_var"), mi.get("unit_var")
        return {
            "design": design,
            "clean_controls": mi.get("clean_controls"),
            "covariates": (
                "none" if not kinds else kinds[0] if len(kinds) == 1 else "mixed"
            ),
            "reweight": _FLAG.get(mi.get("reweight")),
            "weights": vs._set(mi.get("weights")),
            "baseline": "last" if pre_mean in (None, 1) else "mean",
            "fixed_sample": _FLAG.get(mi.get("fixed_sample")),
            "cluster": (
                None if unit is None else "unit" if cluster in (None, unit) else "other"
            ),
            "time_fe": _FLAG.get(mi.get("time_fe")),
            "inference": "analytic" if mi.get("n_boot") is None else "bootstrap",
            "crit_dist": (mi.get("conventions") or {}).get("crit_dist"),
        }

    row = _rows(
        vs,
        dict(
            design=["absorbing"],
            clean_controls=["not_yet_treated"],
            covariates=["none"],
            reweight=["false"],
            weights=["none"],
            baseline=["last"],
            fixed_sample=["false"],
            cluster=["unit"],
            time_fe=["true"],
            inference=["analytic"],
            crit_dist=["t", "normal", "bootstrap"],
        ),
    )
    call = "sp.lp_did("
    NON = RP + "test_lp_did_nonabsorbing_stata.py"
    COV = RP + "test_lp_did_covariates_stata.py"
    FIXED = RP + "test_lp_did_fixed_sample_stata.py"
    PMD = RP + "test_lp_did_pre_mean_stata.py"
    RW = RP + "test_lp_did_reweight_stata.py"
    BOOT = RP + "test_lp_did_bootstrap_stata.py"
    es = "every lead, lag and the two pooled windows vs Stata lpdid: "
    stab, notyet, never = ["stabilized"], ["not_yet_treated"], ["never_treated"]
    limits = "p-values and limits of every lead, lag and pooled window vs Stata lpdid"
    everything = {
        "design": ["absorbing", "spells", "spells_first", "first", "one_off"],
    }
    rows = [
        row(
            "T2",
            R + "83_lpdid.py",
            EST_SE,
            "event-time ATTs and SEs vs Stata lpdid",
            call,
        ),
        row(
            "T2",
            R + "92_lpdid_nonabsorbing.py",
            EST_SE,
            "treatment that switches off, stabilization window: event-time ATTs "
            "and SEs vs Stata lpdid",
            call,
            design=["spells"],
            clean_controls=stab,
        ),
        row(
            "T2",
            NON,
            EST_SE,
            es + "stabilization windows, the three control rules",
            call,
            design=["spells"],
            clean_controls=stab + notyet + never,
        ),
        row(
            "T2",
            NON,
            EST_SE,
            es + "effects of the first entry",
            call,
            design=["first"],
            clean_controls=notyet + never,
        ),
        row(
            "T2",
            NON,
            EST_SE,
            es + "first entry with a stabilization window",
            call,
            design=["spells_first"],
            clean_controls=stab,
        ),
        row(
            "T2",
            NON,
            EST_SE,
            es + "clustered above the unit",
            call,
            design=["spells"],
            clean_controls=stab,
            cluster=["other"],
        ),
    ]
    everywhere, both = ("absorbing", "spells", "first"), ("spells", "first")
    for option, designs, dims in (
        ("controls()", everywhere, dict(covariates=["controls"])),
        ("ylags() / dylags()", everywhere, dict(covariates=["lags"])),
        ("absorb()", everywhere, dict(covariates=["absorb"])),
        ("controls, lags and absorb()", everywhere, dict(covariates=["mixed"])),
        (
            "rw with ylags()",
            everywhere,
            dict(covariates=["lags"], reweight=["true"]),
        ),
        (
            "rw with absorb()",
            everywhere,
            dict(covariates=["absorb"], reweight=["true"]),
        ),
        (
            "rw with absorb() and controls()",
            everywhere,
            dict(covariates=["mixed"], reweight=["true"]),
        ),
        (
            "pmd() with ylags()",
            ("spells",),
            dict(covariates=["lags"], baseline=["mean"]),
        ),
        ("weights()", both, dict(weights=["set"])),
        (
            "weights() with controls()",
            both,
            dict(weights=["set"], covariates=["controls"]),
        ),
        (
            "weights(), controls() and rw",
            both,
            dict(weights=["set"], covariates=["controls"], reweight=["true"]),
        ),
    ):
        for design in designs:
            rows.append(
                row(
                    "T2",
                    COV,
                    EST_SE,
                    es + option,
                    call,
                    design=[design],
                    clean_controls=stab if design == "spells" else notyet,
                    **dims,
                )
            )
    for design, rules in (
        ("absorbing", notyet + never),
        ("first", notyet + never),
        ("spells_first", stab),
        ("one_off", stab + notyet + never),
    ):
        rows.append(
            row(
                "T2",
                FIXED,
                EST_SE,
                es + "nocomp (one sample for every horizon)",
                call,
                design=[design],
                clean_controls=rules,
                fixed_sample=["true"],
            )
        )
    for design, rule in (
        ("absorbing", notyet),
        ("spells", stab),
        ("first", notyet),
        ("one_off", stab + notyet),
    ):
        rows.append(
            row(
                "T2",
                PMD,
                EST_SE,
                es + "pmd() (mean of the pre-periods as the baseline)",
                call,
                design=[design],
                clean_controls=rule,
                baseline=["mean"],
            )
        )
    for dims in (
        dict(design=["absorbing"], clean_controls=notyet + never),
        dict(covariates=["controls"]),
        dict(design=["spells"], clean_controls=stab, cluster=["unit", "other"]),
        dict(design=["first"]),
        dict(design=["one_off"], clean_controls=stab),
    ):
        rows.append(
            row(
                "T2",
                RW,
                EST_SE,
                es + "rw (equally weighted effect), to 5e-7",
                call,
                reweight=["true"],
                **dims,
            )
        )
    rows.append(
        row(
            "T2",
            RP + "test_lp_did_one_off_stata.py",
            EST_SE,
            es + "oneoff treatment",
            call,
            design=["one_off"],
            clean_controls=stab + notyet + never,
        )
    )
    for dims in (
        dict(clean_controls=notyet + never),
        dict(cluster=["other"]),
        dict(weights=["set"]),
        dict(design=["first"]),
        dict(
            design=["spells"],
            clean_controls=stab,
            covariates=["controls"],
            cluster=["other"],
        ),
        dict(reweight=["true"]),
        dict(reweight=["true"], covariates=["controls"], cluster=["unit", "other"]),
    ):
        adjusted = "reweight" in dims and "covariates" in dims
        rows.append(
            row(
                "T2",
                SCOPE,
                EST_SE,
                es + "control rule, weights, cluster, rw",
                call,
                **dims,
            )
        )
        rows.append(
            row(
                "T2",
                SCOPE,
                ("interval",),
                limits + (", normal there" if adjusted else ", t(G - 1)"),
                call,
                crit_dist=["normal" if adjusted else "t"],
                **dims,
            )
        )
    for dims in (
        {},
        dict(weights=["set"]),
        dict(covariates=["lags"]),
        dict(reweight=["true"]),
        dict(design=["first"], clean_controls=notyet),
    ):
        rows.append(
            row(
                "S",
                BOOT,
                ("interval",),
                "wild cluster bootstrap p-values and limits (9,999 draws, one "
                "seed) vs lpdid, bootstrap()",
                call,
                **{
                    "design": ["spells"],
                    "clean_controls": stab,
                    "cluster": ["other"],
                    "inference": ["bootstrap"],
                    **dims,
                },
            )
        )
    return vs._Scope(
        "lp_did",
        {
            **{k: tuple(v) for k, v in everything.items()},
            "clean_controls": ("not_yet_treated", "never_treated", "stabilized"),
            "covariates": ("none", "controls", "lags", "absorb", "mixed"),
            "reweight": ("false", "true"),
            "weights": ("none", "set"),
            "baseline": ("last", "mean"),
            "fixed_sample": ("false", "true"),
            "cluster": ("unit", "other"),
            "time_fe": ("true", "false"),
            "inference": ("analytic", "bootstrap"),
            "crit_dist": ("t", "normal", "bootstrap"),
        },
        extract,
        tuple(rows),
        invariant={
            "inference": (
                EST_SE,
                "the wild bootstrap replaces the p-values and limits only "
                "(asserted in test_lp_did_bootstrap_stata.py)",
            )
        },
        note="design 'spells' is nonabsorbing=L, 'first' is "
        "first_treatment=True, 'spells_first' both, 'one_off' one_off=True. "
        "covariates 'lags' is y_lags= or dy_lags=, 'mixed' more than one kind. "
        "crit_dist is the distribution behind p-values and limits: t(G - 1) by "
        "default, normal for reweight=True with covariates, as in lpdid; the "
        "other choice of each pair has no reference. time_fe=False has no "
        "reference: lpdid always keeps the period effects.",
    )


# --------------------------------------------------------------------------- #
#  sp.bacon_decomposition
# --------------------------------------------------------------------------- #


def _bacon(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        if "balance" not in r:
            return {}
        rule = r["balance"]
        if rule != "observed_rows":
            rule = "drop_units" if len(r["dropped_units"]) else "balanced"
        return {
            "panel": rule,
            "covariates": vs._set(r.get("covariates")),
            "weights": vs._set(r.get("weights")),
        }

    row = _rows(vs, dict(panel=["balanced"], covariates=["none"], weights=["none"]))
    call = "sp.bacon_decomposition("
    return vs._Scope(
        "bacon_decomposition",
        {
            "panel": ("balanced", "drop_units", "observed_rows"),
            "covariates": ("none", "set"),
            "weights": ("none", "set"),
        },
        extract,
        (
            row(
                "T2",
                R + "20_bacon.py",
                EST,
                "the TWFE coefficient and the weighted sum of the 2x2 estimates "
                "vs R and Stata bacondecomp",
                call,
            ),
            row(
                "T2",
                RP + "test_bacon_controls_R_parity.py",
                EST,
                "covariates=: within and between parts, 2x2 estimates and weights "
                "vs R bacondecomp",
                call,
                covariates=["set"],
            ),
            row(
                "T2",
                RP + "test_bacon_weights_Stata_parity.py",
                EST,
                "weights= without and with covariates vs Stata bacondecomp [aw=], "
                "to 1e-7",
                call,
                covariates=["none", "set"],
                weights=["set"],
            ),
            row(
                "T2",
                RP + "test_bacon_ddtiming_Stata_parity.py",
                EST,
                "balance='observed_rows' on unbalanced panels vs Stata ddtiming",
                call,
                panel=["observed_rows"],
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "balance='drop_units' with always-treated units: all twelve 2x2 "
                "estimates, weights and types vs R bacondecomp on the balanced "
                "subpanel",
                call,
                panel=["drop_units"],
            ),
        ),
        primary=EST,
        note="The estimate is the TWFE coefficient with its 2x2 components and "
        "weights; the function reports no SE. 'drop_units' means units were "
        "dropped; the same option on a balanced panel reads as 'balanced'.",
    )


# --------------------------------------------------------------------------- #
#  sp.drdid
# --------------------------------------------------------------------------- #


def _drdid(vs: Any) -> Any:
    panel = {
        "drdid_panel": "dr_trad",
        "drdid_imp_panel": "dr_imp",
        "std_ipw_did_panel": "ipw_std",
        "ipw_did_panel": "ipw",
        "reg_did_panel": "reg",
        "twfe_did_panel": "twfe",
    }
    rc = {
        "drdid_rc": "dr_trad",
        "drdid_imp_rc": "dr_imp",
        "drdid_rc1": "dr_trad_1",
        "drdid_imp_rc1": "dr_imp_1",
        "std_ipw_did_rc": "ipw_std",
        "ipw_did_rc": "ipw",
        "reg_did_rc": "reg",
        "twfe_did_rc": "twfe",
    }

    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        engine = str(mi.get("engine"))
        if mi.get("est_method") == "ipw_cells":
            estimator: Optional[str] = "ipw_cells"
        else:
            estimator = {**panel, **rc}.get(engine)
        trim = mi.get("trim_level")
        return {
            "estimator": estimator,
            "data": "panel" if mi.get("panel") else "rc",
            "covariates": vs._set(mi.get("covariates")),
            "weights": vs._set(mi.get("weights")),
            "vce": "cluster" if mi.get("cluster") is not None else "influence",
            "variance_convention": mi.get("variance_convention") or "none",
            "trimming": (
                None if trim is None else "default" if trim == 0.995 else "other"
            ),
        }

    everything = sorted(set(panel.values()))
    row = _rows(
        vs,
        dict(
            estimator=everything,
            data=["panel"],
            covariates=["set"],
            weights=["none"],
            vce=["influence"],
            variance_convention=["none"],
            trimming=["default"],
        ),
    )
    call = "sp.drdid("
    FAMILY = RP + "test_drdid_family_parity.py"
    CLUSTER = RP + "test_drdid_cluster_parity.py"
    smooth = ["dr_imp", "dr_imp_1", "ipw", "ipw_std", "reg", "twfe"]
    trad = ["dr_trad", "dr_trad_1"]
    drop_twfe = [e for e in everything if e != "twfe"]
    options = "weights= and no covariates: ATT and SE vs "
    return vs._Scope(
        "drdid",
        {
            "estimator": (
                "dr_imp",
                "dr_trad",
                "dr_imp_1",
                "dr_trad_1",
                "ipw_std",
                "ipw",
                "ipw_cells",
                "reg",
                "twfe",
            ),
            "data": ("panel", "rc"),
            "covariates": ("none", "set"),
            "weights": ("none", "set"),
            "vce": ("influence", "cluster"),
            "variance_convention": ("none", "delta", "reference"),
            "trimming": ("default", "other"),
        },
        extract,
        (
            row(
                "T2",
                R + "38_drdid.py",
                EST_SE_CI,
                "the improved doubly robust panel estimator: ATT, SE and limits "
                "vs R DRDID::drdid_imp_panel and Stata drdid, drimp",
                call,
                estimator=["dr_imp"],
            ),
            row(
                "T2",
                FAMILY,
                EST_SE,
                "panel estimators with covariates vs R DRDID",
                call,
            ),
            row(
                "T2",
                FAMILY,
                EST_SE,
                "repeated cross-section estimators with covariates vs R DRDID",
                call,
                estimator=smooth,
                data=["rc"],
            ),
            row(
                "T2",
                FAMILY,
                EST_SE,
                "traditional doubly robust, repeated cross-sections, with "
                "variance_convention='reference', vs R DRDID",
                call,
                estimator=trad,
                data=["rc"],
                variance_convention=["reference"],
            ),
            row(
                "T2",
                SCOPE,
                EST_SE,
                options + "R DRDID, panel estimators",
                call,
                covariates=["none", "set"],
                weights=["none", "set"],
                estimator=drop_twfe,
            ),
            row(
                "T2",
                SCOPE,
                EST_SE,
                "weights= with covariates: ATT and SE vs R DRDID::twfe_did_panel",
                call,
                weights=["none", "set"],
                estimator=["twfe"],
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "TWFE without covariates: the ATT vs R DRDID::twfe_did_panel",
                call,
                covariates=["none"],
                weights=["none", "set"],
                estimator=["twfe"],
            ),
            row(
                "T4",
                SCOPE,
                ("se",),
                "TWFE without covariates: DRDID switches to the unit-clustered SE "
                "in this one case; sp.drdid keeps the row-level one and equals "
                "DRDID with cluster=id",
                call,
                covariates=["none"],
                weights=["none", "set"],
                estimator=["twfe"],
            ),
            row(
                "T2",
                SCOPE,
                EST_SE,
                "TWFE without covariates, cluster=unit, vs R DRDID::twfe_did_panel",
                call,
                covariates=["none"],
                weights=["none", "set"],
                estimator=["twfe"],
                vce=["cluster"],
            ),
            row(
                "T2",
                SCOPE,
                EST_SE,
                options + "R DRDID, repeated cross-sections",
                call,
                covariates=["none", "set"],
                weights=["none", "set"],
                estimator=smooth,
                data=["rc"],
            ),
            row(
                "T2",
                SCOPE,
                EST_SE,
                options + "R DRDID, traditional doubly robust, repeated "
                "cross-sections, variance_convention='reference'",
                call,
                covariates=["none", "set"],
                weights=["none", "set"],
                estimator=trad,
                data=["rc"],
                variance_convention=["reference"],
            ),
            row(
                "T2",
                CLUSTER,
                EST_SE,
                "panel, without and with cluster=, vs Stata drdid",
                call,
                estimator=["dr_imp", "dr_trad", "ipw", "ipw_std", "reg"],
                vce=["influence", "cluster"],
            ),
            row(
                "T2",
                CLUSTER,
                EST_SE,
                "repeated cross-sections, without and with cluster=, vs Stata " "drdid",
                call,
                estimator=["dr_imp", "ipw", "ipw_std", "reg"],
                data=["rc"],
                vce=["influence", "cluster"],
            ),
            row(
                "T2",
                CLUSTER,
                EST_SE,
                "traditional doubly robust, repeated cross-sections, without and "
                "with cluster=, variance_convention='reference', vs Stata drdid",
                call,
                estimator=["dr_trad"],
                data=["rc"],
                vce=["influence", "cluster"],
                variance_convention=["reference"],
            ),
            row(
                "T2",
                CLUSTER,
                EST,
                "one propensity model per cell, four trimming levels, vs R "
                "causalweight::didweight",
                call,
                estimator=["ipw_cells"],
                data=["rc"],
                trimming=["other"],
            ),
            row(
                "T2",
                CLUSTER,
                EST,
                "one propensity model per cell, no covariates, vs R "
                "causalweight::didweight",
                call,
                estimator=["ipw_cells"],
                data=["rc"],
                covariates=["none"],
            ),
            row(
                "S",
                CLUSTER,
                ("se",),
                "one propensity model per cell: the influence-function SE within "
                "10% of didweight's bootstrap SE",
                call,
                estimator=["ipw_cells"],
                data=["rc"],
                vce=["influence", "cluster"],
                trimming=["other"],
            ),
        ),
        note="estimator is the DRDID function behind the fit: 'dr_imp' "
        "drdid_imp_*, 'dr_trad' drdid_*, the '_1' forms the repeated "
        "cross-section estimators that are not locally efficient (drdid_rc1, "
        "drdid_imp_rc1), 'ipw_cells' causalweight::didweight. "
        "variance_convention applies to 'dr_trad' on repeated cross-sections "
        "only and reads 'none' elsewhere; its default there ('delta') is not "
        "the variance DRDID prints. DRDID's limits use 1.96, not the normal "
        "quantile (5e-6 relative on the half-width).",
    )


# --------------------------------------------------------------------------- #
#  sp.ddd
# --------------------------------------------------------------------------- #


def _ddd(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        method = mi.get("ddd_method")
        if method == "3wfe":
            if mi.get("cluster") is not None:
                vce: Optional[str] = "cluster"
            else:
                vce = "hc1" if mi.get("robust_se") else "classical"
        else:
            vce = mi.get("se_method")
        if method != "3wfe":
            crit = "normal"
        else:
            df = (mi.get("conventions") or {}).get("crit_df")
            g = mi.get("n_clusters")
            crit = "t_cluster" if g is not None and df == g - 1 else "t_resid"
        return {
            "crit_dist": crit,
            "method": method,
            "vce": vce,
            "covariates": vs._set(mi.get("covariates")),
            "weights": vs._set(mi.get("weights")),
        }

    row = _rows(
        vs,
        dict(
            method=["3wfe"],
            vce=["classical", "hc1"],
            covariates=["none", "set"],
            weights=["none", "set"],
            crit_dist=["t_resid"],
        ),
    )
    call = "sp.ddd("
    delegated = ["dr", "ipw", "reg"]
    return vs._Scope(
        "ddd",
        {
            "method": ("3wfe", "dr", "reg", "ipw"),
            "vce": ("classical", "hc1", "cluster", "analytic", "bootstrap"),
            "covariates": ("none", "set"),
            "weights": ("none", "set"),
            "crit_dist": ("t_resid", "t_cluster", "normal"),
        },
        extract,
        (
            row(
                "T2",
                RP + "test_did2x2_ddd_weighted_robust_parity.py",
                EST_SE,
                "analytic weights with robust=True vs Stata regress [aw=w], robust",
                call,
                vce=["hc1"],
                covariates=["none"],
                weights=["set"],
            ),
            row(
                "T2",
                SCOPE,
                EST_SE_CI,
                "the triple interaction: estimate, SE, p-value and limits vs R "
                "fixest::feols, iid and hetero",
                call,
            ),
            row(
                "T2",
                SCOPE,
                EST_SE,
                "cluster=: estimate and SE vs R fixest::feols and Stata regress, "
                "vce(cluster)",
                call,
                vce=["cluster"],
                crit_dist=["t_cluster", "t_resid"],
            ),
            row(
                "T2",
                SCOPE,
                ("interval",),
                "cluster=: p-value and limits, t(G - 1), vs R fixest::feols and "
                "Stata regress, vce(cluster)",
                call,
                vce=["cluster"],
                crit_dist=["t_cluster"],
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "two periods, covariates: the ATT vs R triplediff::ddd",
                call,
                method=delegated,
                crit_dist=["normal"],
                vce=["analytic"],
                covariates=["set"],
                weights=["none"],
            ),
            row(
                "T4",
                SCOPE,
                ("se",),
                "two periods, covariates: triplediff divides the variance by "
                "n - 1 here and by n with more periods, sp.ddd by n; ssc='n-1' "
                "reports the first",
                call,
                method=delegated,
                crit_dist=["normal"],
                vce=["analytic"],
                covariates=["set"],
                weights=["none"],
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "two periods, no covariates: the ATT vs R triplediff::ddd (the "
                "SE is a bootstrap one, triplediff's analytic)",
                call,
                method=delegated,
                crit_dist=["normal"],
                vce=["bootstrap"],
                covariates=["none"],
                weights=["none"],
            ),
        ),
        note="method='3wfe' is the triple-interaction regression; 'dr', 'reg' "
        "and 'ipw' run sp.ddd_heterogeneous. crit_dist 't_cluster' is "
        "t(G - 1), the default under cluster=; 't_resid' there is "
        "crit_dist='residual' (the default through 1.61), which neither "
        "program reports.",
    )


# --------------------------------------------------------------------------- #
#  sp.stacked_did
# --------------------------------------------------------------------------- #


def _stacked_did(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        if mi.get("events"):
            stack = "events"
        else:
            stack = "prebuilt" if mi.get("prebuilt_stack") else "cohorts"
        rule = mi.get("control_group")
        cluster = mi.get("cluster_var")
        unit = mi.get("unit_var")
        dist = (mi.get("conventions") or {}).get("crit_dist")
        return {
            "stack": stack,
            "control_group": "none" if stack != "cohorts" else rule,
            "spec": mi.get("spec"),
            "family": mi.get("family"),
            "controls": vs._set(mi.get("controls")),
            "absorb": vs._set(mi.get("absorb")),
            "weights": vs._set(mi.get("weights")),
            "cluster": (
                None
                if unit is None
                else (
                    ("stack_x_" if mi.get("cluster_stack") else "")
                    + ("unit" if cluster == unit else "other")
                )
            ),
            "aggregation": mi.get("aggregation") or "none",
            "crit_dist": dist,
        }

    row = _rows(
        vs,
        dict(
            stack=["cohorts"],
            control_group=["nevertreated"],
            spec=["event_study"],
            family=["gaussian"],
            controls=["none"],
            absorb=["none"],
            weights=["none"],
            cluster=["unit"],
            aggregation=["event_time"],
            crit_dist=["t"],
        ),
    )
    call = "sp.stacked_did("
    PPML = RP + "test_stacked_ppml_Stata_parity.py"
    three = ["nevertreated", "notyettreated", "notyettreated_rows"]
    ppml = dict(
        family=["poisson"],
        control_group=["notyettreated_rows"],
        controls=["set"],
        cluster=["other"],
        crit_dist=["normal"],
    )
    pooled = dict(spec=["pooled"], aggregation=["none"])
    full = dict(
        control_group=three,
        controls=["none", "set"],
        weights=["none", "set"],
        cluster=["unit", "other"],
    )
    return vs._Scope(
        "stacked_did",
        {
            "stack": ("cohorts", "events", "prebuilt"),
            "control_group": ("none", *three),
            "spec": ("event_study", "pooled"),
            "family": ("gaussian", "poisson"),
            "controls": ("none", "set"),
            "absorb": ("none", "set"),
            "weights": ("none", "set"),
            "cluster": ("unit", "other", "stack_x_unit", "stack_x_other"),
            "aggregation": ("none", "event_time", "treated_obs"),
            "crit_dist": ("t", "normal"),
        },
        extract,
        (
            row(
                "T2",
                R + "75_stacked.py",
                EST_SE,
                "event-time coefficients and SEs vs the same stack in R fixest "
                "and Stata reghdfe",
                call,
                control_group=["nevertreated", "notyettreated"],
            ),
            row(
                "T2",
                SCOPE,
                EST_SE_CI,
                "event study: coefficients, the average post effect, SEs, "
                "p-values and limits vs the same stack in R fixest::feols",
                call,
                **full,
            ),
            row(
                "T2",
                SCOPE,
                EST_SE_CI,
                "the pooled treated x post coefficient, SE, p-value and limits "
                "vs R fixest::feols",
                call,
                **full,
                **pooled,
            ),
            row(
                "T2",
                RP + "test_stacked_did_stackedev_Stata_parity.py",
                EST_SE,
                "controls=, both aggregations, clustered by unit and by unit x "
                "stack, vs Stata stackedev and reghdfe",
                call,
                controls=["set"],
                cluster=["unit", "stack_x_unit"],
                aggregation=["event_time", "treated_obs"],
            ),
            row(
                "T2",
                RP + "test_stacked_did_prebuilt_weights_Stata_parity.py",
                EST_SE,
                "a stack built by the user, unweighted and weighted, vs Stata "
                "reghdfe",
                call,
                stack=["prebuilt"],
                control_group=["none"],
                weights=["none", "set"],
            ),
            row(
                "T2",
                RP + "test_stacked_did_events_Stata_parity.py",
                EST_SE,
                "events= (repeated events per unit), unweighted and weighted, vs "
                "Stata reghdfe",
                call,
                stack=["events"],
                control_group=["none"],
                weights=["none", "set"],
            ),
            row(
                "T2",
                PPML,
                EST_SE,
                "family='poisson', pooled, without and with absorb=, vs Stata "
                "ppmlhdfe",
                call,
                **ppml,
                **pooled,
                absorb=["none", "set"],
            ),
            row(
                "T2",
                PPML,
                EST_SE,
                "family='poisson' event study vs Stata ppmlhdfe",
                call,
                **ppml,
            ),
        ),
        invariant={
            "crit_dist": (
                EST_SE,
                "the critical value turns the SE into a p-value and limits; the "
                "coefficients and SEs are computed before it is chosen",
            )
        },
        note="cluster 'stack_x_unit' is cluster_stack=True (Stata stackedev's "
        "clustering). control_group reads 'none' when events= or a prebuilt "
        "stack fixes the controls. aggregation reads 'none' for spec='pooled'.",
    )


# --------------------------------------------------------------------------- #
#  sp.gsynth
# --------------------------------------------------------------------------- #


def _gsynth(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        if mi.get("backend") != "native":
            return {"code_path": "r"}
        n = mi.get("n_treated_units", 1)
        timing = mi.get("n_pre_periods")
        if n == 1:
            treated = "one"
        else:
            several = isinstance(timing, dict) and len(set(timing.values())) > 1
            treated = "staggered" if several else "several"
        source = mi.get("n_factors_source")
        inference = str(mi.get("inference"))
        return {
            "treated": treated,
            "factors": {"user": "fixed", "cross-validation": "cv"}.get(str(source)),
            "covariates": vs._set(mi.get("covariates")),
            "inference": (
                "bootstrap"
                if inference in ("parametric", "nonparametric")
                else "placebo" if inference == "placebo" else "none"
            ),
            "code_path": "native",
        }

    row = _rows(
        vs,
        dict(
            treated=["one"],
            factors=["fixed"],
            covariates=["none"],
            inference=["none"],
            code_path=["native"],
        ),
    )
    call = "sp.gsynth("
    YA = RP + "test_yuksel_aydede_causal_ml_parity.py"
    return vs._Scope(
        "gsynth",
        {
            "treated": ("one", "several", "staggered"),
            "factors": ("cv", "fixed"),
            "covariates": ("none", "set"),
            "inference": ("none", "placebo", "bootstrap"),
            "code_path": ("native", "r"),
        },
        extract,
        (
            row(
                "T2",
                R + "19_gsynth.py",
                EST,
                "one treated unit, factor number by cross-validation (one factor "
                "for every seed tried in R): the ATT vs R gsynth",
                call,
                factors=["cv"],
                inference=["placebo"],
            ),
            row(
                "T2",
                YA,
                EST,
                "several treated units, r = 0 to 3, without and with covariates: "
                "the ATT vs R gsynth",
                call,
                treated=["several"],
                covariates=["none", "set"],
            ),
            row(
                "T2",
                YA,
                EST,
                "staggered adoption and one treated unit, covariates, r = 2: the "
                "ATT vs R gsynth",
                call,
                treated=["one", "staggered"],
                covariates=["set"],
            ),
            row(
                "S",
                YA,
                EST_SE,
                "cross-validated factor number with covariates: the ATT to 1e-3 "
                "and the parametric bootstrap SE within a factor of 1.6 of R's",
                call,
                treated=["several"],
                factors=["cv"],
                covariates=["set"],
                inference=["bootstrap"],
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "one treated unit and staggered adoption, r = 0 to 3, no "
                "covariates: the ATT vs R gsynth",
                call,
                treated=["one", "staggered"],
            ),
        ),
        invariant={
            "inference": (
                EST,
                "the ATT is computed before the placebo or bootstrap draws",
            )
        },
        note="SEs have no strict reference: gsynth's come from a parametric "
        "bootstrap or jackknife, sp.gsynth's from one of its own or from placebo "
        "fits. The factor number chosen by cross-validation is random in R "
        "(0 to 3 over 20 seeds on gsynth's own example), so 'cv' is evidence "
        "for the fits whose choice does not move. Unit and period effects are "
        "always both included (R force = 'two-way'); the other forms do not "
        "exist here. backend='r' runs gsynth itself and has no row.",
    )


# --------------------------------------------------------------------------- #
#  sp.augsynth
# --------------------------------------------------------------------------- #


def _augsynth(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        if "progfunc" not in mi:
            # the backend that runs augsynth itself
            return {"code_path": "r"}
        source = mi.get("ridge_lambda_source")
        if mi["progfunc"] == "none":
            penalty: Optional[str] = "none"
        else:
            penalty = {"cross-validation": "cv", "user": "fixed"}.get(str(source))
        return {
            "ridge": penalty,
            "scm": _FLAG.get(mi.get("scm")),
            "fixedeff": _FLAG.get(mi.get("fixedeff")),
            "covariates": vs._set(mi.get("covariates")),
            "treated": "one" if mi.get("n_treated_units") == 1 else "several",
            "code_path": "native",
        }

    row = _rows(
        vs,
        dict(
            ridge=["cv"],
            scm=["true"],
            fixedeff=["false"],
            covariates=["none"],
            treated=["one"],
            code_path=["native"],
        ),
    )
    call = "sp.augsynth("
    FAMILY = RP + "test_synth_family_R_parity.py"
    family = "ATT, donor weights and lambda vs R augsynth: "
    several = ["several"]
    return vs._Scope(
        "augsynth",
        {
            "ridge": ("cv", "fixed", "none"),
            "scm": ("true", "false"),
            "fixedeff": ("false", "true"),
            "covariates": ("none", "set"),
            "treated": ("one", "several"),
            "code_path": ("native", "r"),
        },
        extract,
        (
            row(
                "T2",
                R + "18_augsynth.py",
                EST,
                "ridge-augmented SCM on the Basque data: the ATT vs R augsynth",
                call,
            ),
            row(
                "T2",
                FAMILY,
                EST,
                family + "several treated units, each ridge choice",
                call,
                ridge=["cv", "fixed", "none"],
                treated=several,
            ),
            row(
                "T2",
                FAMILY,
                EST,
                family + "fixedeff=True",
                call,
                fixedeff=["true"],
            ),
            row(
                "T2",
                FAMILY,
                EST,
                family + "covariates and a given lambda",
                call,
                ridge=["fixed"],
                covariates=["set"],
            ),
            row(
                "T2",
                FAMILY,
                EST,
                family + "covariates, several treated units",
                call,
                covariates=["set"],
                treated=several,
            ),
            row(
                "T2",
                FAMILY,
                EST,
                family + "covariates and unit effects without ridge",
                call,
                ridge=["none"],
                fixedeff=["true"],
                covariates=["set"],
                treated=several,
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "one treated unit, each ridge choice: the ATT vs R augsynth",
                call,
                ridge=["cv", "fixed", "none"],
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "unit effects without ridge: the ATT vs R augsynth",
                call,
                ridge=["none"],
                fixedeff=["true"],
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "unit effects, several treated units: the ATT vs R augsynth",
                call,
                fixedeff=["true"],
                treated=several,
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "covariates, without and with unit effects: the ATT vs R augsynth",
                call,
                covariates=["set"],
                fixedeff=["false", "true"],
            ),
        ),
        note="The SE and p-value are placebo ones; augsynth reports jackknife+ or "
        "conformal inference, so there is nothing to compare them with. "
        "scm=False (ridge without the SCM step) has no reference row.",
    )


# --------------------------------------------------------------------------- #
#  sp.rdbwselect
# --------------------------------------------------------------------------- #


def _rdbwselect(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        opt = (getattr(r, "attrs", None) or {}).get("options")
        if opt is None:
            return {}
        methods = [str(m) for m in r["method"]]
        vce = str(opt["vce"])
        if opt["cluster"]:
            # rdrobust's mapping: nn, hc0 and hc1 are CR1 with clusters
            vce = {"hc2": "cr2", "hc3": "cr3"}.get(
                vce, vce if vce.startswith("cr") else "cr1"
            )
        design = "fuzzy" if opt["fuzzy"] else "sharp"
        tuned = [
            name
            for name, on in (
                ("q", opt["q"] != opt["p"] + 1),
                ("nnmatch", opt["nnmatch"] != 3 and opt["vce"] == "nn"),
                ("scaleregul", opt["scaleregul"] != 1.0),
                ("stdvars", opt["stdvars"]),
                ("bwcheck", opt["bwcheck"] is not None),
                ("bwrestrict", not opt["bwrestrict"]),
            )
            if on
        ]
        return {
            "bwselect": methods[0] if len(methods) == 1 else "all",
            "design": design,
            "deriv": str(opt["deriv"]),
            "p": str(opt["p"]),
            "kernel": opt["kernel"],
            "vce": vce,
            "cluster": vs._set(opt["cluster"]),
            "covariates": vs._set(opt["covs"]),
            "masspoints": opt["masspoints"],
            "tuning": (
                "default" if not tuned else tuned[0] if len(tuned) == 1 else "several"
            ),
            "release": str(opt["rdrobust_version"]),
        }

    row = _rows(
        vs,
        dict(
            bwselect=["mserd"],
            design=["sharp"],
            deriv=["0"],
            p=["1"],
            kernel=["triangular"],
            vce=["nn"],
            cluster=["none"],
            covariates=["none"],
            masspoints=["adjust"],
            tuning=["default"],
            release=["4.1.4"],
        ),
    )
    call = "sp.rdbwselect("
    every = [*SELECTORS, "all"]
    kernels = ["triangular", "epanechnikov", "uniform"]
    TRACK = R + "88_rdbwselect.py"
    NN = RP + "test_rd_nn_score_scale_R_parity.py"
    STD = RP + "test_rd_stdvars_ties_R_parity.py"
    clustered = dict(cluster=["set"], vce=["cr1"])
    track = "h and b on both sides vs R rdrobust 4.1.3 and Stata rdbwselect: "
    ten = "h and b on both sides, all ten selectors, vs R rdrobust 4.1.4: "
    one = "h and b on both sides vs R rdrobust 4.1.4: "
    old = "h and b on both sides vs R rdrobust 4.0.0: "

    def full(compares: str, **dims: List[str]) -> Any:
        return row("T2", SCOPE, EST, ten + compares, call, bwselect=every, **dims)

    def dual(compares: str, **dims: List[str]) -> Any:
        return row("T2", TRACK, EST, track + compares, call, release=["4.1.1"], **dims)

    return vs._Scope(
        "rdbwselect",
        {
            "bwselect": (*SELECTORS, "all"),
            "design": ("sharp", "fuzzy"),
            "deriv": ("0", "1", "2"),
            "p": ("1", "2", "3", "4"),
            "kernel": tuple(kernels),
            "vce": ("nn", "hc0", "hc1", "hc2", "hc3", "cr1", "cr2", "cr3"),
            "cluster": ("none", "set"),
            "covariates": ("none", "set"),
            "masspoints": ("adjust", "check", "off"),
            "tuning": (
                "default",
                "q",
                "nnmatch",
                "scaleregul",
                "stdvars",
                "bwcheck",
                "bwrestrict",
                "several",
            ),
            "release": ("4.0.0", "4.1.0", "4.1.1", "4.1.4"),
        },
        extract,
        (
            dual("the ten selectors", bwselect=list(SELECTORS)),
            dual("p = 2 and 3", p=["2", "3"]),
            dual("the other kernels", kernel=["epanechnikov", "uniform"]),
            dual("a covariate", covariates=["set"]),
            dual("clusters", **clustered),
            dual("regression kink, p = 2", deriv=["1"], p=["2"]),
            row(
                "T2",
                RP + "test_rd_release_414_R_parity.py",
                EST,
                "h and b vs R rdrobust 4.1.4 on the Senate data",
                call,
                release=["4.1.4"],
                vce=["nn", "hc1", "hc2"],
                covariates=["none", "set"],
            ),
            row(
                "T2",
                RP + "test_rdbwselect_iqr_pilot.py",
                EST,
                "h and b vs R and Stata when the interquartile range sets the "
                "pilot bandwidth",
                call,
                bwselect=["all"],
            ),
            row(
                "T2",
                RP + "test_rd_cluster_cer_parity.py",
                EST,
                one + "clusters and a covariate",
                call,
                bwselect=["mserd", "cerrd", "certwo", "cersum"],
                covariates=["set"],
                **clustered,
            ),
            row(
                "T2",
                RP + "test_rdrobust_fuzzy_parity.py",
                EST,
                one + "fuzzy and sharp on the Senate data",
                call,
                design=["fuzzy", "sharp"],
            ),
            row(
                "T2",
                RP + "test_rd_masspoints_R_parity.py",
                EST,
                one + "a heavily tied score, the three masspoints rules",
                call,
                bwselect=["mserd", "msetwo", "cerrd"],
                masspoints=["adjust", "check", "off"],
            ),
            row(
                "T2",
                NN,
                EST,
                old + "a cutoff away from zero",
                call,
                release=["4.0.0"],
                bwselect=["mserd", "msetwo"],
            ),
            row(
                "T2",
                NN,
                EST,
                old + "a cutoff away from zero, covariate",
                call,
                release=["4.0.0"],
                covariates=["set"],
            ),
            row(
                "T2",
                STD,
                EST,
                old + "stdvars=True",
                call,
                release=["4.0.0"],
                bwselect=["mserd", "msetwo"],
                tuning=["stdvars"],
            ),
            row(
                "T2",
                STD,
                EST,
                old + "stdvars=True, fuzzy",
                call,
                release=["4.0.0"],
                design=["fuzzy"],
                tuning=["stdvars"],
            ),
            full(
                "covariate and clusters",
                kernel=kernels,
                covariates=["set"],
                **clustered,
            ),
            full("covariate, p = 2", kernel=kernels, covariates=["set"], p=["2"]),
            full("fuzzy", kernel=kernels, design=["fuzzy"]),
            full("the plug-in residual variances", vce=["hc0", "hc1", "hc2", "hc3"]),
            full("CR1, CR2, CR3", cluster=["set"], vce=["cr1", "cr2", "cr3"]),
            full(
                "fuzzy with a covariate and clusters",
                design=["fuzzy"],
                covariates=["set"],
                **clustered,
            ),
            full("kink", deriv=["1"], p=["2"], design=["sharp", "fuzzy"]),
            full("a covariate, tied score", covariates=["set"]),
            full(
                "clusters, tied score, no adjustment", masspoints=["off"], **clustered
            ),
            full("one tuning option", tuning=["q", "nnmatch", "scaleregul"]),
        ),
        primary=EST,
        note="The estimate is the bandwidth pair (h, b) on both sides; there is "
        "no SE. vce is the variance the selector used: cluster= turns 'nn' into "
        "'cr1', as in rdrobust. tuning names the one non-default option among "
        "q=, nnmatch=, scaleregul=, stdvars=, bwcheck= and bwrestrict= "
        "('several' has no row). release is the rdrobust release whose "
        "conventions the call follows.",
    )


# --------------------------------------------------------------------------- #
#  sp.mccrary_test
# --------------------------------------------------------------------------- #


def _mccrary(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        return {
            "bandwidth": mi.get("bandwidth_source"),
            "bin_width": mi.get("bin_width_source"),
        }

    row = _rows(vs, dict(bandwidth=["rule"], bin_width=["rule"]))
    artifact = RP + "test_rd_iv_rd_R_parity.py"
    call = "sp.mccrary_test("
    compared = "log density difference, SE, z and p-value vs R rdd::DCdensity: "
    return vs._Scope(
        "mccrary_test",
        {"bandwidth": ("rule", "user"), "bin_width": ("rule", "user")},
        extract,
        (
            row("T2", artifact, EST_SE, compared + "both rules", call),
            row(
                "T2",
                artifact,
                EST_SE,
                compared + "both given",
                call,
                bandwidth=["user"],
                bin_width=["user"],
            ),
        ),
        note="n_bins= is a user bin width. The limits are normal and DCdensity "
        "prints none.",
    )


# --------------------------------------------------------------------------- #
#  sp.cic
# --------------------------------------------------------------------------- #


def _cic(vs: Any) -> Any:
    def extract(r: Any) -> _Labels:
        mi = vs._mi(r)
        kind = "factor" if mi.get("fe_terms") else "linear"
        return {"covariates": kind if mi.get("covariates") else "none"}

    row = _rows(vs, dict(covariates=["none"]))
    call = "sp.cic("
    return vs._Scope(
        "cic",
        {"covariates": ("none", "linear", "factor")},
        extract,
        (
            row(
                "T2",
                R + "74_cic.py",
                EST,
                "the mean effect and the quantile effects vs R qte::CiC and Stata "
                "cic, dci",
                call,
            ),
            row(
                "T2",
                RP + "test_cic_qte_parity.py",
                EST,
                "the mean and quantile effects vs R qte and Stata cic",
                call,
            ),
            row(
                "T2",
                SCOPE,
                EST,
                "the mean and quantile effects, without covariates, with linear "
                "ones and with a factor, vs Stata cic, dci",
                call,
                covariates=["none", "linear", "factor"],
            ),
            row(
                "S",
                SCOPE,
                ("se",),
                "bootstrap SEs, eight seeds of 1,000 draws a side: the seed means "
                "differ from Stata cic's by up to 3.3%",
                call,
                covariates=["none", "linear"],
            ),
        ),
        note="The reference equation is discrete_ci (cic, dci), whose rank "
        "transform is the one here; cic's continuous estimator is another one in "
        "finite samples. SEs are bootstrap ones: a screen, not parity.",
    )
