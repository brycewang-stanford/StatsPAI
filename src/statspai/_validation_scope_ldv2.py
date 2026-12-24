"""Validation-scope maps for the discrete-choice, count and system estimators.

``sp.ologit`` / ``oprobit`` / ``mlogit`` / ``clogit`` / ``zip_model`` /
``zinb`` / ``hurdle`` / ``truncreg`` / ``betareg`` / ``biprobit`` / ``liml`` /
``sureg``. Same contract as the maps in :mod:`statspai.validation_scope`
(which imports and registers these): every row lists the configurations its
artifact actually runs, and the outputs it compares. None of these functions
takes weights, an offset or an exposure, so no dimension names them.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional

#: Small-sample conventions of the ML sandwich as the fits record them:
#: ``robust`` is Stata's N/(N - 1), ``hc1`` N/(N - K), ``hc0`` none.
_ML_VCE = ("classical", "robust", "hc0", "hc1", "cluster")
_STATA_VCE = ("classical", "robust", "cluster")
_HC = ("hc0", "hc1")


def _vce(mi: Dict[str, Any]) -> Optional[str]:
    """``model_info['robust']``: a kind, or ``"cluster(<var>)"``."""
    kind = mi.get("robust")
    if kind is None:
        return None
    label = str(kind).lower()
    if label.startswith("cluster"):
        return "cluster"
    return "classical" if label in ("nonrobust", "oim") else label


def _flag(value: Any, yes: str, no: str) -> Optional[str]:
    """``yes`` / ``no`` for a recorded value, None when the fit has none."""
    return None if value is None else (yes if value else no)


def register(add: Callable[[Any], None], vs: Any) -> None:
    """Add the maps through ``validation_scope._add`` (``vs`` is that module)."""
    _Row, _Scope, _mi = vs._Row, vs._Scope, vs._mi
    RP = "tests/reference_parity/"
    R = "tests/r_parity/"
    EST_SE = ("estimate", "se")
    TABLE = ("estimate", "se", "interval")
    OPTIONS = RP + "test_ldv2_options_parity.py"
    VCE_GRAMMAR = RP + "test_vce_grammar_stata_parity.py"
    ml_invariant = {
        "vce": (
            ("estimate",),
            "the maximum-likelihood point estimate is computed before, and "
            "independently of, the covariance estimator",
        )
    }
    ML_NOTE = (
        "vce 'robust' is Stata's N/(N - 1) sandwich, 'hc1' N/(N - K), 'hc0' "
        "none, 'cluster' G/(G - 1). Intervals are p-values and confidence "
        "limits, compared at 95% (model-based fits at 90% too). No weights, "
        "offset or exposure argument."
    )

    def row(
        fn: str,
        kind: str,
        artifact: str,
        outputs: Iterable[str],
        compares: str,
        **config: Any,
    ) -> Any:
        cfg = {
            dim: frozenset((v,) if isinstance(v, str) else v)
            for dim, v in config.items()
        }
        return _Row(kind, artifact, cfg, tuple(outputs), compares, f"sp.{fn}(...)")

    def stata_rows(fn: str, command: str, **config: Any) -> tuple:
        """The option fixture: Stata's table under three vce, and hc0 / hc1."""
        return (
            row(
                fn,
                "T2",
                OPTIONS,
                TABLE,
                f"every coefficient, SE, p-value and limit vs Stata {command}, "
                "vce(oim | robust | cluster g), 1e-6",
                vce=_STATA_VCE,
                **config,
            ),
            row(
                fn,
                "T2",
                OPTIONS,
                EST_SE,
                f"SEs vs Stata {command}, vce(robust), with its N/(N - 1) "
                "replaced by none (hc0) or N/(N - K) (hc1), 1e-6",
                vce=_HC,
                **config,
            ),
        )

    def grammar(fn: str, command: str, tol: str = "1e-6", **config: Any) -> Any:
        return row(
            fn,
            "T2",
            VCE_GRAMMAR,
            EST_SE,
            f"selected coefficients and SEs vs Stata {command}, vce(oim | "
            f"robust | cluster g), {tol}",
            vce=_STATA_VCE,
            **config,
        )

    def vce_only(r: Any) -> Dict[str, Optional[str]]:
        return {"vce": _vce(_mi(r))}

    # --------------------------------------------------------- ologit, oprobit
    for fn, module in (("ologit", "45_ologit.py"), ("oprobit", "49_oprobit.py")):
        rows = [
            row(
                fn,
                "T2",
                R + module,
                EST_SE,
                f"coefficients, cutpoints and SEs vs R MASS::polr and Stata {fn}, 1e-6",
                vce="classical",
            ),
            grammar(fn, fn),
            *stata_rows(fn, fn),
            row(
                fn,
                "T2",
                OPTIONS,
                EST_SE,
                "coefficients, cutpoints and SEs vs R ordinal::clm with "
                "sandwich::sandwich / vcovCL, 1e-6",
                vce=("classical", "hc0", "hc1", "cluster"),
            ),
        ]
        if fn == "oprobit":
            rows.append(
                row(
                    fn,
                    "T2",
                    RP + "test_oprobit_dummies_Stata_parity.py",
                    EST_SE,
                    "coefficients and SEs with many dummies vs Stata oprobit, 1e-9",
                    vce=_STATA_VCE,
                )
            )
        add(
            _Scope(
                fn,
                {"vce": _ML_VCE},
                vce_only,
                tuple(rows),
                invariant=ml_invariant,
                note=ML_NOTE + " Stata prints no p-value for a cutpoint.",
            )
        )

    # ------------------------------------------------------------------ mlogit
    def x_mlogit(r: Any) -> Dict[str, Optional[str]]:
        mi = _mi(r)
        base = mi.get("base_position")
        return {
            "vce": _vce(mi),
            "base": None if base is None else ("first" if base == 0 else "other"),
            "scale": _flag(mi.get("rrr"), "rrr", "coefficient"),
            "constraints": "set" if mi.get("constraints") else "none",
        }

    plain = {"scale": "coefficient", "constraints": "none"}
    add(
        _Scope(
            "mlogit",
            {
                "vce": _ML_VCE,
                "base": ("first", "other"),
                "scale": ("coefficient", "rrr"),
                "constraints": ("none", "set"),
            },
            x_mlogit,
            (
                row(
                    "mlogit",
                    "T2",
                    R + "44_mlogit.py",
                    EST_SE,
                    "coefficients and SEs vs R nnet::multinom and Stata mlogit, 1e-6",
                    vce="classical",
                    base="first",
                    **plain,
                ),
                grammar("mlogit", "mlogit", base="first", **plain),
                *stata_rows(
                    "mlogit",
                    "mlogit, baseoutcome()",
                    base=("first", "other"),
                    **plain,
                ),
                *stata_rows(
                    "mlogit",
                    "mlogit, rrr",
                    base="first",
                    scale="rrr",
                    constraints="none",
                ),
                *stata_rows(
                    "mlogit",
                    "mlogit, constraints()",
                    base="first",
                    scale="coefficient",
                    constraints="set",
                ),
                row(
                    "mlogit",
                    "T2",
                    RP + "test_discrete_choice_parity.py",
                    EST_SE,
                    "cross-equation constraints: coefficients and SEs vs Stata "
                    "mlogit, constraints(), 1e-9",
                    vce=_STATA_VCE,
                    base="first",
                    scale="coefficient",
                    constraints="set",
                ),
            ),
            invariant=ml_invariant,
            note=ML_NOTE + " scale 'rrr' reports exp(b), its delta-method SE and "
            "the exponentiated limits, as Stata's rrr; it was run with the "
            "first category as the base and without constraints.",
        )
    )

    # ------------------------------------------------------------------ clogit
    def x_clogit(r: Any) -> Dict[str, Optional[str]]:
        mi = _mi(r)
        return {
            "vce": _vce(mi),
            "layout": "alternatives" if mi.get("alternatives") else "long",
            "positives": _flag(mi.get("n_groups_multiple_positive"), "several", "one"),
            "dropped_groups": _flag(mi.get("n_groups_dropped"), "some", "none"),
        }

    one = {"positives": "one", "dropped_groups": "none"}
    add(
        _Scope(
            "clogit",
            {
                "vce": _ML_VCE,
                "layout": ("long", "alternatives"),
                "positives": ("one", "several"),
                "dropped_groups": ("none", "some"),
            },
            x_clogit,
            (
                row(
                    "clogit",
                    "T2",
                    R + "46_clogit.py",
                    EST_SE,
                    "coefficient and SE vs R survival::clogit and Stata clogit, 1e-6",
                    vce="classical",
                    layout="long",
                    **one,
                ),
                *stata_rows("clogit", "clogit, group()", layout="long", **one),
                *stata_rows(
                    "clogit",
                    "clogit, group(), groups without a positive dropped",
                    layout="long",
                    positives="one",
                    dropped_groups="some",
                ),
                *stata_rows(
                    "clogit",
                    "clogit, group(), several positives per group (exact "
                    "conditional likelihood)",
                    layout="long",
                    positives="several",
                    dropped_groups="some",
                ),
                *stata_rows(
                    "clogit",
                    "cmclogit, with casevars() and two base alternatives, and "
                    "without constants",
                    layout="alternatives",
                    **one,
                ),
                row(
                    "clogit",
                    "T2",
                    OPTIONS,
                    TABLE,
                    "several positives per group, on the groups Stata's clogit "
                    "keeps: every coefficient, SE, p-value and limit, vce(oim | "
                    "robust | cluster g), 1e-6",
                    vce=_STATA_VCE,
                    layout="long",
                    positives="several",
                    dropped_groups="none",
                ),
                row(
                    "clogit",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "several positives per group vs R survival::clogit(method "
                    "= 'exact'), 1e-6",
                    vce="classical",
                    layout="long",
                    positives="several",
                    dropped_groups="some",
                ),
            ),
            invariant=ml_invariant,
            note=ML_NOTE + " The N of the robust factors counts groups. "
            "'alternatives' is the alt= layout (alternative constants, "
            "case_vars=).",
        )
    )

    # --------------------------------------------------------------- zip, zinb
    def inflate_of(r: Any) -> Optional[str]:
        k = (getattr(r, "data_info", None) or {}).get("k_inflate")
        return None if k is None else ("constant" if k == 1 else "covariates")

    def dispersion_of(mi: Dict[str, Any]) -> Optional[str]:
        return _flag(mi.get("dispersion_at_boundary"), "boundary", "interior")

    def x_zip(r: Any) -> Dict[str, Optional[str]]:
        return {"vce": _vce(_mi(r)), "inflate": inflate_of(r)}

    def x_zinb(r: Any) -> Dict[str, Optional[str]]:
        return {**x_zip(r), "dispersion": dispersion_of(_mi(r))}

    inflate_dim = ("covariates", "constant")
    add(
        _Scope(
            "zip_model",
            {"vce": _ML_VCE, "inflate": inflate_dim},
            x_zip,
            (
                row(
                    "zip_model",
                    "T2",
                    R + "63_zip.py",
                    EST_SE,
                    "both equations vs R pscl::zeroinfl and Stata zip, 1e-6",
                    vce="classical",
                    inflate="covariates",
                ),
                grammar("zip_model", "zip", inflate="covariates"),
                *stata_rows("zip_model", "zip, inflate()", inflate=inflate_dim),
                row(
                    "zip_model",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "both equations vs R pscl::zeroinfl with sandwich / vcovCL, 2e-6",
                    vce=("classical", "hc0", "hc1", "cluster"),
                    inflate="covariates",
                ),
            ),
            invariant=ml_invariant,
            note=ML_NOTE,
        )
    )
    add(
        _Scope(
            "zinb",
            {
                "vce": _ML_VCE,
                "inflate": inflate_dim,
                "dispersion": ("interior", "boundary"),
            },
            x_zinb,
            (
                row(
                    "zinb",
                    "T2",
                    R + "64_zinb.py",
                    EST_SE,
                    "both equations vs R pscl::zeroinfl(negbin) and Stata zinb, 3e-6",
                    vce="classical",
                    inflate="covariates",
                    dispersion="interior",
                ),
                grammar(
                    "zinb",
                    "zinb",
                    "5e-5",
                    inflate="covariates",
                    dispersion="interior",
                ),
                *stata_rows(
                    "zinb",
                    "zinb, inflate()",
                    inflate=inflate_dim,
                    dispersion="interior",
                ),
            ),
            invariant=ml_invariant,
            note=ML_NOTE + " dispersion 'boundary' is a fit whose dispersion went "
            "to zero (the zero-inflated Poisson limit); no reference covers it.",
        )
    )

    # ------------------------------------------------------------------ hurdle
    _KIND = {
        "hurdle_poisson": "poisson",
        "hurdle_negbin": "negbin",
        "hurdle_nb1": "nb1",
    }

    def x_hurdle(r: Any) -> Dict[str, Optional[str]]:
        mi = _mi(r)
        kind = (getattr(r, "data_info", None) or {}).get("zi_kind")
        count = _KIND.get(str(kind))
        return {
            "vce": _vce(mi),
            "count_model": count,
            # Poisson has no dispersion parameter to leave the interior
            "dispersion": dispersion_of(mi) or "interior",
        }

    parts = {
        "count_model": ("poisson", "negbin", "nb1"),
        "dispersion": "interior",
    }
    add(
        _Scope(
            "hurdle",
            {
                "vce": _ML_VCE,
                "count_model": ("poisson", "negbin", "nb1"),
                "dispersion": ("interior", "boundary"),
            },
            x_hurdle,
            (
                row(
                    "hurdle",
                    "T2",
                    OPTIONS,
                    TABLE,
                    "both parts, every coefficient, SE, p-value and limit, vs "
                    "Stata logit and tpoisson / tnbreg on the positives, "
                    "vce(oim | cluster g), 1e-6",
                    vce=("classical", "cluster"),
                    **parts,
                ),
                row(
                    "hurdle",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "SEs vs Stata vce(robust) of the two commands once the "
                    "count part's N/(N - 1), which counts the positives "
                    "there, is put on all rows (robust, hc0, hc1), 1e-6",
                    vce=("robust", "hc0", "hc1"),
                    **parts,
                ),
                row(
                    "hurdle",
                    "T4",
                    OPTIONS,
                    ("interval",),
                    "the joint likelihood's vce(robust) factor counts all rows; "
                    "Stata's separate tpoisson / tnbreg counts the positives, so "
                    "the count part's limits differ by that factor; "
                    "ssc='stata' reports Stata's",
                    vce="robust",
                    **parts,
                ),
                row(
                    "hurdle",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "both parts vs R pscl::hurdle(poisson) with sandwich / "
                    "vcovCL on the joint fit, 2e-6",
                    vce=("classical", "hc0", "hc1", "cluster"),
                    count_model="poisson",
                    dispersion="interior",
                ),
                row(
                    "hurdle",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "both parts vs R pscl::hurdle(negbin), 2e-6",
                    vce="classical",
                    count_model="negbin",
                    dispersion="interior",
                ),
                row(
                    "hurdle",
                    "T2",
                    RP + "test_glm_ext_parity.py",
                    ("estimate",),
                    "both parts vs R pscl::hurdle(poisson), 1e-6 absolute",
                    vce="classical",
                    count_model="poisson",
                    dispersion="interior",
                ),
            ),
            invariant=ml_invariant,
            note=ML_NOTE + " count_model 'negbin' is NB2, 'nb1' the "
            "constant-dispersion form. dispersion 'boundary' (the truncated "
            "Poisson limit) has no reference.",
        )
    )

    # ---------------------------------------------------------------- truncreg
    def x_truncreg(r: Any) -> Dict[str, Optional[str]]:
        mi = _mi(r)
        side = (mi.get("lower_limit") is not None, mi.get("upper_limit") is not None)
        return {
            "vce": _vce(mi),
            "truncation": {
                (True, False): "left",
                (False, True): "right",
                (True, True): "both",
                (False, False): "none",
            }[side],
        }

    add(
        _Scope(
            "truncreg",
            {"vce": _ML_VCE, "truncation": ("left", "right", "both", "none")},
            x_truncreg,
            (
                row(
                    "truncreg",
                    "T2",
                    R + "62_truncreg.py",
                    EST_SE,
                    "coefficients, sigma and SEs vs R truncreg and Stata "
                    "truncreg, 1e-6",
                    vce="classical",
                    truncation="left",
                ),
                grammar("truncreg", "truncreg, ll()", "5e-6", truncation="left"),
                row(
                    "truncreg",
                    "T2",
                    RP + "test_truncreg_vce_parity.py",
                    ("estimate", "se", "vcov"),
                    "coefficients, SEs (2e-6) and the full covariance matrix vs "
                    "Stata truncreg, vce(oim | robust | cluster g)",
                    vce=_STATA_VCE,
                    truncation="left",
                ),
                *stata_rows(
                    "truncreg", "truncreg, ll() / ul()", truncation=("left", "right")
                ),
                row(
                    "truncreg",
                    "T2",
                    OPTIONS,
                    TABLE,
                    "every coefficient (1e-6), SE, p-value and limit (3e-6: "
                    "Stata stops short of the optimum) vs Stata truncreg, "
                    "ll() ul(), vce(oim | robust | cluster g)",
                    vce=_STATA_VCE,
                    truncation="both",
                ),
                row(
                    "truncreg",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "SEs vs Stata truncreg, ll() ul() vce(robust), with its "
                    "factor replaced, 3e-6",
                    vce=_HC,
                    truncation="both",
                ),
                row(
                    "truncreg",
                    "T1",
                    OPTIONS,
                    EST_SE,
                    "two-sided truncation: the estimate solves the analytic "
                    "likelihood equations and the SEs are the inverse analytic "
                    "Hessian, 1e-9",
                    vce="classical",
                    truncation="both",
                ),
            ),
            invariant=ml_invariant,
            note=ML_NOTE + " The ancillary parameter is reported as ln sigma "
            "(Stata: sigma).",
        )
    )

    # ----------------------------------------------------------------- betareg
    LINKS = ("logit", "probit", "cloglog", "loglog")

    def x_betareg(r: Any) -> Dict[str, Optional[str]]:
        mi = _mi(r)
        k = mi.get("n_precision_params")
        info = mi.get("information")
        return {
            "vce": _vce(mi),
            "link": mi.get("link"),
            "precision": None if k is None else ("constant" if k == 1 else "modelled"),
            "information": None if info is None else str(info),
        }

    INFO = RP + "test_betareg_information_parity.py"

    def info_rows(information: str, compares: str, outputs: Iterable[str]) -> tuple:
        return tuple(
            row(
                "betareg",
                "T2",
                INFO,
                outputs,
                compares,
                vce="classical",
                link=links,
                precision=precision,
                information=information,
            )
            for links, precision in (
                (("logit", "cloglog"), "modelled"),
                (("probit", "loglog"), "constant"),
            )
        )

    add(
        _Scope(
            "betareg",
            {
                "vce": _ML_VCE,
                "link": LINKS,
                "precision": ("constant", "modelled"),
                "information": ("observed", "expected"),
            },
            x_betareg,
            (
                row(
                    "betareg",
                    "T2",
                    R + "61_betareg.py",
                    EST_SE,
                    "coefficients, ln phi and SEs vs Stata betareg and R "
                    "betareg(hessian = TRUE), 1e-6",
                    vce="classical",
                    link="logit",
                    precision="constant",
                    information="observed",
                ),
                grammar(
                    "betareg",
                    "betareg",
                    "2e-4",
                    link="logit",
                    precision="constant",
                    information="observed",
                ),
                *stata_rows(
                    "betareg",
                    "betareg, link() scale()",
                    link=LINKS,
                    precision=("constant", "modelled"),
                    information="observed",
                ),
                *info_rows(
                    "expected",
                    "coefficients and expected-information SEs vs R betareg's "
                    "default, 1e-8",
                    EST_SE,
                ),
                *info_rows(
                    "observed",
                    "observed-information SEs vs R betareg(hessian = TRUE), 2e-6",
                    ("se",),
                ),
                row(
                    "betareg",
                    "T2",
                    INFO,
                    EST_SE,
                    "Track A data: coefficients and expected-information SEs vs "
                    "R betareg's default, 1e-9",
                    vce="classical",
                    link="logit",
                    precision="constant",
                    information="expected",
                ),
            ),
            invariant={
                **ml_invariant,
                "information": (
                    ("estimate",),
                    "the information matrix enters the covariance only",
                ),
            },
            note=ML_NOTE + " The default information is 'observed' (Stata's); R "
            "betareg reports 'expected' unless hessian = TRUE.",
        )
    )

    # ---------------------------------------------------------------- biprobit
    add(
        _Scope(
            "biprobit",
            {"vce": _ML_VCE},
            vce_only,
            (
                row(
                    "biprobit",
                    "T2",
                    R + "91_biprobit.py",
                    EST_SE,
                    "both equations, athrho and SEs vs Stata biprobit and R "
                    "GJRM::gjrm, 1e-6",
                    vce="classical",
                ),
                grammar("biprobit", "biprobit"),
                *stata_rows("biprobit", "biprobit"),
            ),
            invariant=ml_invariant,
            note=ML_NOTE + " The limits of rho are Wald limits on rho itself, "
            "compared with Stata's nlcom; Stata's biprobit table prints the "
            "tanh of athrho's limits instead.",
        )
    )

    # -------------------------------------------------------------------- liml
    def x_liml(r: Any) -> Dict[str, Optional[str]]:
        mi = _mi(r)
        z, endog = mi.get("instruments"), mi.get("endog_vars")
        return {
            "vce": _vce(mi),
            "fuller": "none" if mi.get("fuller_constant") is None else "set",
            "small": _flag(mi.get("small"), "true", "false"),
            "identification": (
                None
                if z is None or endog is None
                else ("over" if len(z) > len(endog) else "just")
            ),
        }

    def liml_rows(command: str, fuller: str, identification: Any) -> tuple:
        same: Dict[str, Any] = {"fuller": fuller, "identification": identification}
        what = f"every coefficient, SE, p-value and limit vs Stata {command}"
        return (
            row(
                "liml",
                "T2",
                OPTIONS,
                TABLE,
                f"{what}, small; unadjusted, robust and cluster, 1e-6",
                vce=("classical", "hc1", "cluster"),
                small="true",
                **same,
            ),
            row(
                "liml",
                "T2",
                OPTIONS,
                TABLE,
                f"{what}; unadjusted, robust and cluster, 1e-6",
                vce=("classical", "hc0", "cluster"),
                small="false",
                **same,
            ),
            row(
                "liml",
                "T2",
                OPTIONS,
                EST_SE,
                f"SEs vs Stata {command} vce(robust) without small, whose "
                "sandwich has no factor, 1e-6",
                vce="hc0",
                small="true",
                **same,
            ),
        )

    HHN = "tests/test_liml_many_weak_se.py"
    add(
        _Scope(
            "liml",
            {
                "vce": ("classical", "hc0", "hc1", "cluster", "many_weak"),
                "fuller": ("none", "set"),
                "small": ("true", "false"),
                "identification": ("just", "over"),
            },
            x_liml,
            (
                row(
                    "liml",
                    "T2",
                    R + "59_liml.py",
                    EST_SE,
                    "coefficients and SEs vs Stata ivregress liml, small, and R "
                    "ivmodel::LIML, 1e-6",
                    vce="classical",
                    fuller="none",
                    small="true",
                    identification="over",
                ),
                row(
                    "liml",
                    "T2",
                    VCE_GRAMMAR,
                    EST_SE,
                    "coefficients and SEs vs Stata ivregress liml, small, "
                    "vce(unadjusted | robust | cluster g), 1e-6",
                    vce=("classical", "hc1", "cluster"),
                    fuller="none",
                    small="true",
                    identification="over",
                ),
                *liml_rows("ivregress liml", "none", ("just", "over")),
                *liml_rows("ivreg2, fuller(1 | 4)", "set", "over"),
                row(
                    "liml",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "Fuller(1) and Fuller(4) vs R ivmodel::Fuller, 1e-6",
                    vce="classical",
                    fuller="set",
                    small="true",
                    identification="over",
                ),
                row(
                    "liml",
                    "T2",
                    HHN,
                    EST_SE,
                    "many instruments: LIML and Fuller(1) coefficient and SE vs "
                    "R ivmodel, 1e-10",
                    vce="classical",
                    fuller=("none", "set"),
                    small="true",
                    identification="over",
                ),
                row(
                    "liml",
                    "T4",
                    HHN,
                    ("se",),
                    "Hansen-Hausman-Newey SEs: this package takes the leverage "
                    "of the instruments, as the paper does, R ivmodel that of "
                    "the regressors; the test reproduces ivmodel's number with "
                    "its own leverage, 1e-10",
                    vce="many_weak",
                    fuller=("none", "set"),
                    small="true",
                    identification="over",
                ),
                row(
                    "liml",
                    "B",
                    HHN,
                    ("coverage",),
                    "95% interval in one design with 60 weak instruments, 300 "
                    "replications: coverage within three binomial SDs of 0.95",
                    vce="many_weak",
                    fuller="none",
                    small="true",
                    identification="over",
                ),
            ),
            invariant={
                "vce": (
                    ("estimate",),
                    "the k-class estimate does not use the covariance estimator",
                ),
                "small": (
                    ("estimate",),
                    "small changes divisors and reference distributions only",
                ),
            },
            note="robust= is recorded as the sandwich it computes: hc1 with "
            "small=True, hc0 with small=False. With small=True inference is t "
            "with N - K degrees of freedom, G - 1 under cluster. One and two "
            "endogenous regressors were run without fuller, one with it; the "
            "Fuller constants run are 1 and 4.",
        )
    )

    # ------------------------------------------------------------------- sureg
    def x_sureg(r: Any) -> Dict[str, Optional[str]]:
        mi = _mi(r)
        method = mi.get("method")
        return {
            "method": None if method is None else str(method).lower(),
            "dfk": _flag(mi.get("dfk"), "true", "false"),
            "small": _flag(mi.get("small"), "true", "false"),
            "constraints": "set" if mi.get("constraints") else "none",
        }

    both = ("true", "false")
    add(
        _Scope(
            "sureg",
            {
                "method": ("fgls", "iterative", "ols"),
                "dfk": both,
                "small": both,
                "constraints": ("none", "set"),
            },
            x_sureg,
            (
                row(
                    "sureg",
                    "T2",
                    R + "60_sureg.py",
                    EST_SE,
                    "coefficients and SEs vs Stata sureg and R systemfit, 1e-6",
                    method="fgls",
                    dfk="false",
                    small="false",
                    constraints="none",
                ),
                row(
                    "sureg",
                    "T2",
                    OPTIONS,
                    TABLE,
                    "every coefficient, SE, p-value and limit vs Stata sureg "
                    "with isure, dfk, small and constraints() crossed, 1e-6",
                    method=("fgls", "iterative"),
                    dfk=both,
                    small=both,
                    constraints=("none", "set"),
                ),
                row(
                    "sureg",
                    "T2",
                    OPTIONS,
                    ("diagnostic",),
                    "Breusch-Pagan statistic of the residual correlation vs "
                    "Stata sureg, corr, 1e-6",
                    method=("fgls", "iterative"),
                    dfk="false",
                    small="false",
                    constraints=("none", "set"),
                ),
                row(
                    "sureg",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "coefficients and SEs vs R systemfit(SUR), one-step and "
                    "iterated, noDfCor and geomean, 1e-6",
                    method=("fgls", "iterative"),
                    dfk=both,
                    small="false",
                    constraints="none",
                ),
                row(
                    "sureg",
                    "T2",
                    OPTIONS,
                    EST_SE,
                    "coefficients and SEs vs Stata regress equation by equation "
                    "and R systemfit(OLS), 1e-6",
                    method="ols",
                    dfk="false",
                    small="false",
                    constraints="none",
                ),
            ),
            invariant={
                "small": (
                    ("estimate", "se"),
                    "small replaces the normal distribution by t; coefficients "
                    "and covariance stay",
                ),
            },
            note="The diagnostic is the Breusch-Pagan test. method='ols' "
            "refers its limits to the pooled degrees of freedom, as reg3, ols; "
            "regress uses each equation's own. No robust or clustered "
            "covariance is offered.",
        )
    )
