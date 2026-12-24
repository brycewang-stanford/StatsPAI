"""Validation-scope maps for post-estimation and sensitivity analysis.

``test`` / ``lincom`` / ``nlcom`` / ``margins`` / ``contrast`` act on another
estimator's result, so their cells are a kind of fit times its variance and
weights, and the question is whether the statistic, its p-value and its
limits were compared after *that* fit. ``sensemakr`` and ``evalue`` have
their own options.

``sp.test`` / ``sp.lincom`` / ``sp.nlcom`` return plain dicts and
``sp.margins`` / ``sp.contrast`` a DataFrame, none of which records the kind
of fit, its variance or its weights. These five maps are therefore asked by
name (``sp.validation_scope(function="margins", fit="probit", ...)``); a
result passed to ``validation_scope`` is refused, not guessed at.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

RP = "tests/reference_parity/"
GRID = RP + "test_scope_post_parity.py"
POSTEST = RP + "test_postestimation_stata_parity.py"
WALD = RP + "test_joint_wald_stata_parity.py"
MTEST = RP + "test_stata_mtest_stepwise_parity.py"
R2 = RP + "test_r2_postest_parity.py"
MEXT = RP + "test_margins_ext_parity.py"
DESIGN2 = RP + "test_design2_postest_parity.py"
BARRETT = RP + "test_barrett_causal_inference_in_r_parity.py"
B6 = "tests/test_b6_margins_stata.py"
LDV = "tests/test_ldv_margins_stata.py"
FE_DELTA = "tests/test_margins_fe_delta.py"

FIT = (
    "ols",
    "iv",
    "iv_large",
    "logit",
    "probit",
    "poisson",
    "nbreg",
    "glm_logit",
    "glm_poisson",
    "panel_fe",
    "feols",
    "fepois",
    "feglm_logit",
    "other",
)
LDV_FIT = (
    "mlogit",
    "ologit",
    "oprobit",
    "tobit",
    "heckman",
    "ivprobit",
    "heckprobit",
    "svy_logit",
    "svy_poisson",
)
VCE = (
    "classical",
    "robust",
    "hc2",
    "hc3",
    "cluster",
    "twoway",
    "twoway_per_term",
    "cr2",
    "other",
)
WEIGHTS = ("none", "analytic", "sampling", "frequency")
OFFSET = ("none", "exposure", "offset")
LEVEL = ("95", "90", "other")

_Cell = Dict[str, List[str]]


def _cell(fit: str, vce: str, weights: str = "none", offset: str = "none") -> _Cell:
    return {
        "fit": fit.split(),
        "vce": vce.split(),
        "weights": weights.split(),
        "offset": offset.split(),
    }


_ML = "logit probit poisson nbreg"
#: The fits of ``_generate_scope_post_Stata.do``: every block is a full
#: product of its values. ``tests/test_validation_scope_post.py`` checks them
#: against the committed Stata table, cell by cell.
OLS_FITS = (
    _cell("ols", "classical robust hc2 hc3 cluster"),
    _cell("ols", "classical robust", "analytic frequency"),
    _cell("ols", "robust cluster", "sampling"),
)
OLS_DF_FITS = (_cell("ols", "twoway_per_term cr2"),)
ML_FITS = (
    _cell(_ML, "classical robust cluster"),
    _cell(_ML, "classical", "frequency"),
    _cell(_ML, "robust cluster", "sampling"),
    _cell("poisson", "classical", "none", "exposure offset"),
    _cell("glm_logit", "classical", "none", "offset"),
)
IV_FITS = (_cell("iv iv_large", "classical robust cluster"),)
FE_FITS = (
    _cell("panel_fe", "classical cluster"),
    _cell("feols", "classical robust cluster"),
)
UNCOND_FITS = (_cell("ols " + _ML, "robust cluster"),)
ALL_FITS = OLS_FITS + OLS_DF_FITS + ML_FITS + IV_FITS + FE_FITS
FACTOR_FITS = OLS_FITS + OLS_DF_FITS + ML_FITS + IV_FITS

_FIT_NOTE = (
    "fit: 'iv' is 2SLS with small=True (the default, t), 'iv_large' "
    "small=False (z); 'feols' is sp.feols and 'panel_fe' sp.panel's within "
    "estimator, neither weighted in these runs; 'glm_logit' / 'glm_poisson' "
    "are sp.glm; LIML, GMM, random effects and every fit not named are "
    "'other'. vce: 'robust' is vce='robust' (HC1 after a linear fit, Stata's "
    "n/(n-1) sandwich after a likelihood fit; robust='hc0' / 'hc1' after a "
    "likelihood fit are 'other'); 'twoway' is two cluster variables under the "
    "default cluster_df='min' and 'twoway_per_term' under "
    "cluster_df='per_term' (Stata 18 vce(cluster a b)). "
)
_NAME_NOTE = (
    "The returned object does not record the fit, its variance or its "
    "weights: ask by name."
)


def _by_name_only(_: Any) -> Dict[str, Optional[str]]:
    return {}


def register(add: Callable[[Any], None], vs: Any) -> None:
    _Row, _Scope, _vals = vs._Row, vs._Scope, vs._vals

    def row(
        kind: str,
        artifact: str,
        base: _Cell,
        outputs: Tuple[str, ...],
        compares: str,
        call: str,
        dims: Tuple[str, ...],
        **more: str,
    ) -> Any:
        spec = {**base, **{k: v.split() for k, v in more.items()}}
        return _Row(
            kind,
            artifact,
            {k: _vals(*v) for k, v in spec.items() if k in dims},
            outputs,
            compares,
            call,
        )

    _tests(add, _Scope, row)
    _margins(add, _Scope, row)
    _sensitivity(add, _Scope, row)


EST_SE = ("estimate", "se")
FULL = ("estimate", "se", "interval")
_LEVEL_INVARIANT = {
    "level": (
        EST_SE,
        "alpha only sets the critical value of the limits (the p-value does "
        "not depend on it either)",
    )
}


def _tests(add: Any, _Scope: Any, row: Any) -> None:
    dims: Tuple[str, ...] = ("fit", "vce", "weights", "restriction", "mtest")
    grid = (
        "test x1 = x2, x1 x2, x1 = .3, x1 = 2*x2 and (x1 = .3) (x2 = -.1): "
        "statistic, both degrees of freedom and p-value vs Stata 18 test"
    )
    rows = [
        row(
            "T2",
            GRID,
            f,
            ("joint_test",),
            grid,
            "sp.test(",
            dims,
            restriction="single joint",
            mtest="none",
        )
        for f in ALL_FITS
    ]
    rows += [
        row(
            "T2",
            GRID,
            _cell("fepois feglm_logit", "classical cluster"),
            ("joint_test",),
            "test x1 x2 after one absorbed factor vs R fixest::wald, an "
            "F(q, df) as there (Stata ppmlhdfe reports chi2(q))",
            "sp.test(",
            dims,
            restriction="joint",
            mtest="none",
        ),
        row(
            "T2",
            WALD,
            _cell("ols", "classical robust hc2 hc3 cluster"),
            ("joint_test",),
            "joint and equality tests, factor terms included, vs Stata 18 "
            "testparm / test, to 1e-10",
            "sp.test(",
            dims,
            restriction="single joint",
            mtest="none",
        ),
        row(
            "T2",
            R2,
            _cell("logit probit", "classical"),
            ("joint_test",),
            "all levels of a factor vs the joint row of Stata contrast r.g",
            "sp.test(",
            dims,
            restriction="joint",
            mtest="none",
        ),
        row(
            "T2",
            MTEST,
            _cell("ols logit", "classical"),
            ("joint_test",),
            "test, mtest(): each hypothesis' statistic, p-value and adjusted "
            "p-value vs Stata 18 (Holm made monotone, as R p.adjust)",
            "sp.test(",
            dims,
            restriction="single joint",
            mtest="noadjust bonferroni holm sidak",
        ),
    ]
    add(
        _Scope(
            "test",
            {
                "fit": FIT,
                "vce": VCE,
                "weights": WEIGHTS,
                "restriction": ("single", "joint"),
                "mtest": ("none", "noadjust", "bonferroni", "holm", "sidak"),
            },
            _by_name_only,
            tuple(rows),
            primary=("joint_test",),
            note="joint_test is the statistic, its degrees of freedom and its "
            "p-value; restriction 'single' has one degree of freedom. "
            + _FIT_NOTE
            + _NAME_NOTE,
        )
    )

    dims = ("fit", "vce", "weights", "level")
    lincom = (
        "x1 - 2*x2: estimate, SE, statistic, p-value, degrees of freedom and "
        "both limits vs Stata 18 lincom"
    )
    rows = [
        row("T2", GRID, f, FULL, lincom, "sp.lincom(", dims, level="95 90")
        for f in OLS_FITS + ML_FITS + IV_FITS + FE_FITS
    ]
    rows += [
        row(
            "T2",
            GRID,
            OLS_DF_FITS[0],
            EST_SE,
            "x1 - 2*x2: estimate and SE vs Stata 18 lincom",
            "sp.lincom(",
            dims,
            level="95 90",
        ),
        row(
            "T4",
            GRID,
            OLS_DF_FITS[0],
            ("interval",),
            "Stata's lincom uses t(N - K) after these two variances while its "
            "test uses G - 1; the p-value here is that of Stata's test, and "
            "crit_dist='residual' reports lincom's",
            "sp.lincom(",
            dims,
            level="95 90",
        ),
        row(
            "T2",
            GRID,
            _cell("fepois feglm_logit", "classical cluster"),
            FULL,
            "x1 - 2*x2 after one absorbed factor: estimate, SE, z, p-value "
            "and 95% limits vs R fixest's coefficients and covariance",
            "sp.lincom(",
            dims,
            level="95",
        ),
    ]
    add(
        _Scope(
            "lincom",
            {"fit": FIT, "vce": VCE, "weights": WEIGHTS, "level": LEVEL},
            _by_name_only,
            tuple(rows),
            primary=FULL,
            invariant=_LEVEL_INVARIANT,
            note=_FIT_NOTE + _NAME_NOTE,
        )
    )

    dims = ("fit", "vce", "weights", "level")
    rows = [
        row(
            "T2",
            GRID,
            f,
            FULL,
            "x1 / x2: estimate, SE, z, p-value and 95% limits vs Stata 18 "
            "nlcom, which is z after every estimator",
            "sp.nlcom(",
            dims,
            level="95",
        )
        for f in ALL_FITS
    ]
    rows += [
        row(
            "T2",
            DESIGN2,
            _cell("ols logit", "classical"),
            FULL,
            "products, exp, sqrt, normal(), invt() and other functions vs "
            "Stata 18 nlcom and R car::deltaMethod",
            "sp.nlcom(",
            dims,
            level="95",
        ),
    ]
    add(
        _Scope(
            "nlcom",
            {"fit": FIT, "vce": VCE, "weights": WEIGHTS, "level": LEVEL},
            _by_name_only,
            tuple(rows),
            primary=FULL,
            invariant=_LEVEL_INVARIANT,
            note="Only the ratio x1 / x2 ran after fits other than classical "
            "OLS and logit; the gradient is taken from the expression, not "
            "from the fit. " + _FIT_NOTE + _NAME_NOTE,
        )
    )


def _margins(add: Any, _Scope: Any, row: Any) -> None:
    dims: Tuple[str, ...] = (
        "fit",
        "vce",
        "weights",
        "offset",
        "slope",
        "method",
        "at",
        "term",
        "predict",
        "variance",
        "subset",
        "level",
    )
    plain = dict(
        slope="dydx",
        method="ame",
        at="none",
        term="continuous",
        predict="default",
        variance="delta",
        subset="none",
        level="95",
    )

    def m(
        kind: str,
        artifact: str,
        f: _Cell,
        outputs: Tuple[str, ...],
        compares: str,
        **more: str,
    ) -> Any:
        spec = {**plain, **more}
        return row(kind, artifact, f, outputs, compares, "sp.margins(", dims, **spec)

    every = "continuous interacted factor"
    slopes = "continuous interacted"
    grid = "estimate, SE, statistic, p-value and both limits vs Stata 18 "
    rows: List[Any] = []
    for f in FACTOR_FITS:
        rows += [
            m(
                "T2",
                GRID,
                f,
                FULL,
                grid + "margins, dydx(*) at 95% and 90% (after ivregress, "
                "small with df(e(df_r)): plain margins is z there)",
                term=every,
                level="95 90",
            ),
            m("T2", GRID, f, FULL, grid + "margins, atmeans", method="mem", term=every),
            m(
                "T2",
                GRID,
                f,
                FULL,
                grid + "margins, dydx(x1) at(x2=1.5)",
                at="set",
                term=slopes if f["offset"] == ["none"] else "interacted",
            ),
            m(
                "T2",
                GRID,
                f,
                FULL,
                grid + "margins, eyex() / eydx() / dyex()",
                slope="eyex eydx dyex",
                term=slopes,
            ),
            m(
                "T2",
                GRID,
                f,
                FULL,
                grid + "margins, eyex() atmeans",
                slope="eyex",
                method="mem",
                term=slopes,
            ),
            m(
                "T2",
                GRID,
                f,
                FULL,
                grid + "margins, eydx(g)",
                slope="eydx",
                term="factor",
            ),
        ]
    rows += [
        m(
            "T2",
            GRID,
            f,
            FULL,
            grid + "margins, dydx(*) df(e(df_r)); plain margins after xtreg / "
            "reghdfe is z",
            level="95 90",
        )
        for f in FE_FITS
    ]
    rows += [
        m(
            "T2",
            GRID,
            f,
            FULL,
            grid + "margins, dydx(*) vce(unconditional)",
            term=every,
            variance="unconditional",
        )
        for f in UNCOND_FITS
    ]
    rows += [
        m(
            "T2",
            POSTEST,
            _cell("logit probit", "classical"),
            EST_SE,
            "margins, dydx() vs Stata 18",
        ),
        m(
            "T2",
            MEXT,
            _cell("ols logit", "classical"),
            EST_SE,
            "a regressor entering as x + x^2, ame and atmeans, vs Stata "
            "margins after c.x##c.x",
            method="ame mem",
            term="transformed",
        ),
        m(
            "T2",
            MEXT,
            _cell("ols", "classical"),
            EST_SE,
            "a regressor entering as x + x^2 at three values vs Stata",
            at="set",
            term="transformed",
        ),
        m(
            "T2",
            MEXT,
            _cell("glm_poisson", "classical", "none", "exposure"),
            EST_SE,
            "margins, dydx() after glm, family(poisson) exposure()",
        ),
        m(
            "T2",
            R2,
            _cell("logit probit", "classical"),
            EST_SE,
            "margins, dydx(*) atmeans vs Stata 18",
            method="mem",
        ),
        m(
            "T2",
            R2,
            _cell("ols logit probit", "classical"),
            EST_SE,
            "margins, dydx(x) at() vs Stata 18",
            at="set",
        ),
        m(
            "T2",
            B6,
            _cell("logit", "robust"),
            EST_SE,
            "margins, eydx(h g) atmeans vs Stata 18",
            slope="eydx",
            method="mem",
            term="factor",
        ),
        m(
            "T2",
            B6,
            _cell("ols", "robust"),
            EST_SE,
            "margins, eydx(x h g) at(x=30 h=1 g=3) vs Stata 18",
            slope="eydx",
            at="set",
            term="interacted factor",
        ),
        m(
            "T2",
            B6,
            _cell("svy_logit svy_poisson", "other", "sampling"),
            EST_SE,
            "margins, dydx(*) after svy: logit / poisson (strata, clusters, "
            "sampling weights) vs Stata 18",
            term=every,
        ),
        m(
            "T2",
            B6,
            _cell("svy_logit svy_poisson", "other", "sampling"),
            EST_SE,
            "margins h, dydx(x) after svy: logit / poisson vs Stata 18",
            term="interacted",
            at="set",
        ),
        m(
            "T2",
            BARRETT,
            _cell("ols", "classical"),
            ("estimate",),
            "the effect of a binary treatment over the treated rows vs R "
            "marginaleffects",
            term="factor",
            subset="set",
        ),
        m(
            "T2",
            FE_DELTA,
            _cell("fepois", "classical robust cluster"),
            ("estimate",),
            "margins, dydx() after one and two absorbed factors vs Stata 18 "
            "poisson with their dummies",
        ),
        m(
            "T2",
            FE_DELTA,
            _cell("fepois", "cluster", "sampling"),
            ("estimate",),
            "the same with sampling weights",
        ),
        m(
            "T4",
            FE_DELTA,
            _cell("fepois", "classical robust cluster"),
            ("se",),
            "sp.fepois keeps fixest's (n-1)/(n-K), which Stata's poisson does "
            "not have: after that scalar the margins' SEs agree to 1e-6; a fit "
            "with ssc=sp.ssc('poisson') has Stata's",
        ),
        m(
            "T4",
            FE_DELTA,
            _cell("fepois", "cluster", "sampling"),
            ("se",),
            "the same with sampling weights",
        ),
    ]
    ldv = "margins, dydx(*) vs Stata 18"
    terms = "continuous factor"
    for fit, predict, method, outs in (
        ("mlogit", "default", "ame mem", EST_SE),
        ("ologit oprobit", "default", "ame", EST_SE),
        ("tobit", "default e ystar pr", "ame", EST_SE),
        ("heckman", "default ycond yexpected psel", "ame", EST_SE),
        ("ivprobit", "default xb pr_fixedasf", "ame", EST_SE),
        ("ivprobit", "pr", "ame", ("estimate",)),
        ("heckprobit", "default pcond p11 p10 p01 p00 psel", "ame", EST_SE),
    ):
        rows.append(
            m(
                "T2",
                LDV,
                _cell(fit, "classical"),
                outs,
                ldv,
                term=(
                    terms
                    if fit not in ("heckman", "ivprobit", "heckprobit")
                    # their g2 / g3 enter as numeric indicators there
                    else "continuous"
                ),
                predict=predict,
                method=method,
            )
        )
    for f in (_cell("tobit", "robust"), _cell("tobit", "robust", "sampling")):
        rows.append(m("T2", LDV, f, EST_SE, ldv, term=terms, predict="e"))
    add(
        _Scope(
            "margins",
            {
                "fit": FIT[:-1] + LDV_FIT + ("other",),
                "vce": VCE,
                "weights": WEIGHTS,
                "offset": OFFSET,
                "slope": ("dydx", "eyex", "eydx", "dyex"),
                "method": ("ame", "mem"),
                "at": ("none", "set"),
                "term": ("continuous", "interacted", "transformed", "factor"),
                "predict": (
                    "default",
                    "xb",
                    "e",
                    "ystar",
                    "pr",
                    "pr_fixedasf",
                    "ycond",
                    "yexpected",
                    "psel",
                    "pcond",
                    "p11",
                    "p10",
                    "p01",
                    "p00",
                    "expression",
                    "other",
                ),
                "variance": ("delta", "unconditional"),
                "subset": ("none", "set"),
                "level": LEVEL,
            },
            _by_name_only,
            tuple(rows),
            primary=FULL,
            invariant=_LEVEL_INVARIANT,
            note="term: the variable whose effect is read, 'interacted' when "
            "it also enters an interaction with a factor, 'transformed' when "
            "it enters as x + x^2, 'factor' for a discrete change. After "
            "sp.iv(small=True), sp.panel and sp.feols the p-values and limits "
            "use the fit's t, Stata's margins, df(e(df_r)); Stata's plain "
            "margins uses z there, crit_dist='normal'. After sp.fepois only the estimate is a "
            "match. expression= and alternative= are not mapped. "
            + _FIT_NOTE
            + _NAME_NOTE,
        )
    )

    dims = (
        "fit",
        "vce",
        "weights",
        "offset",
        "operator",
        "effect",
        "within",
        "subset",
        "level",
    )
    base = dict(
        operator="reference",
        effect="difference",
        within="none",
        subset="none",
        level="95",
    )

    def c(
        kind: str,
        artifact: str,
        f: _Cell,
        outputs: Tuple[str, ...],
        compares: str,
        **more: str,
    ) -> Any:
        spec = {**base, **more}
        return row(kind, artifact, f, outputs, compares, "sp.contrast(", dims, **spec)

    rows = []
    for f in FACTOR_FITS:
        rows += [
            c("T2", GRID, f, FULL, grid + "margins r.g", level="95 90"),
            c(
                "T2",
                GRID,
                f,
                FULL,
                grid + "margins ar.g / gw.g",
                operator="adjacent grand_mean",
            ),
        ]
    rows += [
        c(
            "T2",
            R2,
            _cell("ols", "classical robust cluster"),
            EST_SE,
            "margins r.g / ar.g vs Stata 18, to 1e-10",
            operator="reference adjacent",
        ),
        c(
            "T2",
            R2,
            _cell("ols", "classical"),
            EST_SE,
            "margins rb3.g (reference=3) vs Stata 18, to 1e-10",
            operator="other_reference",
        ),
        c(
            "T2",
            BARRETT,
            _cell("ols logit", "classical"),
            EST_SE,
            "the contrast of a binary treatment over all, the treated and "
            "the untreated rows vs R marginaleffects",
            subset="none set",
        ),
        c(
            "T2",
            BARRETT,
            _cell("logit", "classical"),
            FULL,
            "marginal risk ratio and odds ratio, SE of the log and 95% "
            "limits vs R marginaleffects",
            effect="ratio odds_ratio",
        ),
    ]
    add(
        _Scope(
            "contrast",
            {
                "fit": FIT,
                "vce": VCE,
                "weights": WEIGHTS,
                "offset": OFFSET,
                "operator": (
                    "reference",
                    "other_reference",
                    "adjacent",
                    "grand_mean",
                    "other",
                ),
                "effect": ("difference", "ratio", "odds_ratio", "other"),
                "within": ("none", "within", "interaction"),
                "subset": ("none", "set"),
                "level": LEVEL,
            },
            _by_name_only,
            tuple(rows),
            primary=FULL,
            invariant=_LEVEL_INVARIANT,
            note="operator: 'reference' is method='r' against the base level, "
            "'other_reference' with reference=, 'adjacent' 'ar', 'grand_mean' "
            "'gw'. within= / interaction= are not mapped. " + _FIT_NOTE + _NAME_NOTE,
        )
    )


def _alpha_level(alpha: Any, known: Tuple[str, ...]) -> Optional[str]:
    if alpha is None:
        return None
    pct = 100.0 * (1.0 - float(alpha))
    for name in known:
        if name != "other" and abs(pct - float(name)) < 1e-9:
            return name
    return "other"


def _sensitivity(add: Any, _Scope: Any, row: Any) -> None:
    dims: Tuple[str, ...] = ("controls", "benchmark", "strength", "level")
    levels = ("95", "90", "99", "other")

    def x_sensemakr(r: Any) -> Dict[str, Optional[str]]:
        if "factor_controls" not in r:
            return {}
        table = r["benchmark_table"]
        if r["omitted_columns"] and r["factor_controls"]:
            controls = "factor_collinear"
        elif r["omitted_columns"]:
            controls = "collinear"
        else:
            controls = "factor" if r["factor_controls"] else "numeric"
        groups = r["benchmark_groups"]
        if not groups:
            benchmark = "none"
        elif any(len(v) > 1 for v in groups.values()):
            benchmark = "group"
        else:
            benchmark = "single"
        if not len(table):
            strength = "one"
        elif (table["kd"] != table["ky"]).any():
            strength = "ky"
        else:
            strength = "one" if (table["kd"] == 1).all() else "multiple"
        return {
            "controls": controls,
            "benchmark": benchmark,
            "strength": strength,
            "level": _alpha_level(r.get("alpha"), levels),
        }

    everything = ("estimate", "se", "diagnostic", "interval")
    text = (
        "treatment coefficient, SE, partial R2, RV and RV at alpha, the "
        "bounds and the adjusted estimate, SE, t and limits vs R sensemakr "
        "0.1.6, to 1e-9"
    )

    def s(controls: str, benchmark: str, strength: str, level: str) -> Any:
        return row(
            "T2",
            GRID,
            {},
            everything,
            text,
            "sp.sensemakr(",
            dims,
            controls=controls,
            benchmark=benchmark,
            strength=strength,
            level=level,
        )

    add(
        _Scope(
            "sensemakr",
            {
                "controls": ("numeric", "factor", "collinear", "factor_collinear"),
                "benchmark": ("single", "group", "none"),
                "strength": ("one", "multiple", "ky"),
                "level": levels,
            },
            x_sensemakr,
            (
                s("numeric", "single", "one", "95 99"),
                s("numeric", "single", "multiple", "95 90"),
                s("numeric", "single", "ky", "95"),
                s("numeric", "group", "multiple", "90"),
                s("factor", "single", "multiple", "90"),
                s("collinear", "single", "one", "95"),
                row(
                    "T2",
                    RP + "test_sensemakr_factor_parity.py",
                    {},
                    ("diagnostic", "interval"),
                    "bounds and adjusted limits for a numeric and a factor "
                    "benchmark, kd = 1, 2, 3, vs R sensemakr",
                    "sp.sensemakr(",
                    dims,
                    controls="factor",
                    benchmark="single",
                    strength="multiple",
                    level="95",
                ),
                row(
                    "T2",
                    "tests/r_parity/22_sensemakr.py",
                    {},
                    everything,
                    "NSW-DW: coefficient, SE, partial R2, RV, RV at alpha and "
                    "the benchmark bounds vs R sensemakr and Stata sensemakr",
                    "sp.sensemakr(",
                    dims,
                    controls="numeric",
                    benchmark="single",
                    strength="one",
                    level="95",
                ),
            ),
            primary=("estimate", "se", "diagnostic", "interval"),
            invariant={
                "level": (
                    ("estimate", "se", "diagnostic"),
                    "alpha enters the robustness value at alpha and the "
                    "adjusted limits only",
                ),
                "benchmark": (
                    EST_SE,
                    "the treatment coefficient and its SE come from the "
                    "regression, before any benchmark is read",
                ),
                "strength": (EST_SE, "as for benchmark"),
            },
            note="estimate / se are the treatment coefficient and its "
            "classical SE; diagnostic is the partial R2, the robustness value "
            "and the benchmark bounds with their adjusted estimate; interval "
            "is the robustness value at alpha and the adjusted limits. "
            "strength: 'one' is kd=1, 'multiple' any other kd with ky=kd, "
            "'ky' a ky that differs from kd.",
        )
    )

    dims = ("measure", "rare", "limits", "true", "level")

    def x_evalue(r: Any) -> Dict[str, Optional[str]]:
        if "limits_from" not in r:
            return {}
        measure = {"SMD": "md", "RD": "diff"}.get(r["measure"], r["measure"].lower())
        null = 1.0 if measure in ("rr", "or", "hr") else 0.0
        return {
            "measure": measure,
            "rare": "na" if "rare" not in r else str(r["rare"]).lower(),
            "limits": r["limits_from"],
            "true": "null" if r["true"] == null else "set",
            "level": _alpha_level(r["alpha"], LEVEL) if "alpha" in r else "na",
        }

    def e(
        measure: str,
        rare: str,
        limits: str,
        true: str = "null",
        level: str = "na",
        artifact: str = GRID,
    ) -> Any:
        return row(
            "T2",
            artifact,
            {},
            ("estimate",) if limits == "none" else ("estimate", "interval"),
            "the E-values of the estimate and of the limit nearer the null "
            "vs R EValue 4.1.4",
            "sp.evalue(",
            dims,
            measure=measure,
            rare=rare,
            limits=limits,
            true=true,
            level=level,
        )

    track_a = "tests/r_parity/23_evalue.py"
    add(
        _Scope(
            "evalue",
            {
                "measure": ("rr", "or", "hr", "md", "ols", "diff"),
                "rare": ("na", "true", "false"),
                "limits": ("ci", "se", "none"),
                "true": ("null", "set"),
                "level": ("na",) + LEVEL,
            },
            x_evalue,
            (
                e("rr", "na", "none"),
                e("rr", "na", "se", level="95 90"),
                e("rr", "na", "ci", "set"),
                e("or", "true false", "se", level="95"),
                e("or", "false", "ci", "null set"),
                e("or", "false", "none"),
                e("hr", "true false", "se", level="95"),
                e("hr", "false", "ci", "null set"),
                e("hr", "false", "none"),
                e("md", "na", "se", "null set"),
                e("md", "na", "none"),
                e("ols", "na", "se", "null set"),
                e("ols", "na", "none"),
                e("rr", "na", "ci", "null set", artifact=track_a),
                e("or hr", "true false", "ci", artifact=track_a),
                e("md ols", "na", "se", artifact=track_a),
            ),
            primary=("estimate", "interval"),
            invariant={
                "limits": (
                    ("estimate",),
                    "the point E-value does not use the standard error or the "
                    "interval",
                ),
                "level": (("estimate",), "nor the level of the interval"),
            },
            note="interval is the E-value of the confidence limit. level is "
            "read only where a ratio's limits are built from se=; it is 'na' "
            "when ci= is given and for 'md' / 'ols', whose 1.78 SE rule (as "
            "in R EValue) is a 95% one whatever alpha= is. R has no entry "
            "point for a ratio with se=: the limits exp(log(est) +/- z se) "
            "are built in the R script and passed on. 'md' and 'ols' with "
            "ci= have no R counterpart; 'diff' is an approximation without "
            "one (sp.evalue_rd is the exact R calculation). 'md' includes "
            "measure='SMD'. true= of 'ols' is on the scale of the "
            "coefficient; R's is a standardised difference.",
        )
    )
