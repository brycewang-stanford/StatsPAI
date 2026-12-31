"""
Causal question DSL implementation.

See :mod:`statspai.question` for user-facing docstring.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._result_serialize import ResultProtocolMixin
from ..core._critical import Z95, level_label
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

if TYPE_CHECKING:
    from pathlib import Path


__all__ = [
    "CausalQuestion",
    "causal_question",
    "IdentificationPlan",
    "EstimationResult",
]


_VALID_ESTIMANDS = ("ATE", "ATT", "ATU", "LATE", "CATE", "ITT")
_VALID_TIME = (
    "cross_section",
    "panel",
    "repeated_cross_section",
    "longitudinal",
    "time_series",
    "pre_post",
)
_VALID_DESIGNS = (
    "auto",
    "rct",
    "selection_on_observables",
    "iv",
    "natural_experiment",
    "policy_shock",
    "regression_discontinuity",
    "synthetic_control",
    "did",
    "event_study",
    "longitudinal_observational",
    # ML-based selection-on-observables (v1.13+):
    "dml",
    "tmle",
    "metalearner",
    "causal_forest",
)


def _require_dataframe(value: Any, name: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise MethodIncompatibility(
            f"`{name}` must be a pandas DataFrame.",
            diagnostics={name: value.__class__.__name__},
        )
    if value.empty:
        raise DataInsufficient(f"`{name}` is empty.", diagnostics={name: len(value)})
    return value


def _require_column_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise MethodIncompatibility(
            f"`{name}` must be a non-empty column name.",
            diagnostics={name: repr(value)},
        )
    return value


def _require_string_option(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise MethodIncompatibility(
            f"`{name}` must be a string option.",
            diagnostics={name: repr(value)},
        )
    out = value.lower().strip()
    if not out:
        raise MethodIncompatibility(
            f"`{name}` must be a non-empty string option.",
            diagnostics={name: repr(value)},
        )
    return out


def _coerce_column_list(
    value: Any, name: str, *, allow_empty: bool = False
) -> List[str]:
    if isinstance(value, str):
        out = [value]
    else:
        try:
            out = list(value)
        except TypeError as exc:
            raise MethodIncompatibility(
                f"`{name}` must be a column name or list of column names.",
                diagnostics={name: repr(value)},
            ) from exc
    if not allow_empty and not out:
        raise MethodIncompatibility(
            f"`{name}` must contain at least one column name.",
            diagnostics={name: out},
        )
    bad = [c for c in out if not isinstance(c, str) or not c]
    if bad:
        raise MethodIncompatibility(
            f"`{name}` must contain only non-empty string column names.",
            diagnostics={name: out, "invalid_columns": bad},
        )
    return out


def _coerce_optional_column_list(value: Any, name: str) -> List[str]:
    if value is None:
        return []
    return _coerce_column_list(value, name, allow_empty=True)


def _require_columns_present(
    data: pd.DataFrame, columns: Sequence[str], context: str
) -> None:
    missing = [col for col in columns if col not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing,
            list(data.columns),
            context=context,
            extra_diagnostics={"context": context},
        )


def _with_covariates(
    q: "CausalQuestion",
    data: pd.DataFrame,
    kwargs: dict[str, Any],
    argument: str,
    context: str,
) -> dict[str, Any]:
    """``kwargs`` plus the declared covariates, under the estimator's name.

    An argument the caller gave to ``estimate()`` wins over the declaration.
    """
    out = dict(kwargs)
    if q.covariates and argument not in out:
        _require_columns_present(data, list(q.covariates), context)
        out[argument] = list(q.covariates)
    return out


# --------------------------------------------------------------------------- #
#  Identification plan
# --------------------------------------------------------------------------- #


@dataclass
class IdentificationPlan:
    """Output of :meth:`CausalQuestion.identify`.

    Describes which estimator is planned, why it is identifying, and
    which assumptions the user must defend.

    Examples
    --------
    >>> import statspai as sp
    >>> q = sp.causal_question("treat", "outcome", design="rct")
    >>> plan = q.identify()
    >>> isinstance(plan, sp.IdentificationPlan)
    True
    >>> plan.estimator
    'regress'
    >>> bool("random assignment" in plan.assumptions)
    True
    """

    estimator: str
    estimand: str
    identification_story: str
    assumptions: List[str]
    fallback_estimators: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "Identification Plan",
            "=" * 58,
            f"  Estimand              : {self.estimand}",
            f"  Primary estimator     : sp.{self.estimator}",
            "  Identification story  :",
            f"    {self.identification_story}",
            "  Assumptions (must defend):",
        ]
        for a in self.assumptions:
            lines.append(f"    - {a}")
        if self.fallback_estimators:
            lines.append("  Fallbacks:")
            for f in self.fallback_estimators:
                lines.append(f"    - {f}")
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    ! {w}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Estimation result
# --------------------------------------------------------------------------- #


@dataclass
class EstimationResult(ResultProtocolMixin):
    """Unified view of a causal-question estimate.

    Thin wrapper that preserves the underlying estimator's full result
    object while exposing a canonical ``estimate / se / ci`` interface.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> d = (rng.uniform(size=n) < 0.5).astype(int)
    >>> y = 1.0 + 0.5 * d + rng.normal(size=n)
    >>> df = pd.DataFrame({"treat": d, "outcome": y})
    >>> q = sp.causal_question("treat", "outcome", data=df, design="rct")
    >>> res = q.estimate()
    >>> isinstance(res, sp.EstimationResult)
    True
    >>> res.estimator
    'regress'
    >>> bool(res.ci[0] < res.estimate < res.ci[1])
    True
    """

    estimand: str
    estimator: str
    estimate: float
    se: float
    ci: tuple[float, float]
    n: int
    underlying: Any
    plan: IdentificationPlan
    #: The estimand the question declared (``estimand`` is what was
    #: delivered; they differ when the design cannot identify the declared
    #: one and the plan fell back).
    declared_estimand: str = ""
    #: Departures from the declaration, as ``{kind, ...}`` records:
    #: ``estimand`` (declared vs delivered), ``sample`` (rows used vs rows
    #: declared) and ``override`` (estimator keywords passed at estimate()).
    deviations: List[Dict[str, Any]] = field(default_factory=list)
    #: the interval has level ``1 - alpha``
    alpha: float = 0.05

    def summary(self) -> str:
        lo, hi = self.ci
        out = (
            f"Causal Question Estimate ({self.estimand} via sp.{self.estimator})\n"
            f"  Estimate = {self.estimate:+.4f}   "
            f"SE = {self.se:.4f}   {level_label(self.alpha)} CI [{lo:+.4f}, {hi:+.4f}]   n = {self.n}"
        )
        for d in self.deviations:
            if d.get("kind") == "estimand":
                out += (
                    f"\n  ! Declared {d['declared']}, delivered {d['delivered']}: "
                    f"{d.get('reason', '')}"
                )
            elif d.get("kind") == "sample":
                out += (
                    f"\n  ! Estimation sample {d['estimation_rows']} of "
                    f"{d['declared_rows']} rows"
                )
            elif d.get("kind") == "override":
                out += f"\n  ! Overridden at estimate(): {', '.join(d['arguments'])}"
        return out


# --------------------------------------------------------------------------- #
#  CausalQuestion
# --------------------------------------------------------------------------- #


@dataclass
class CausalQuestion:
    """Pre-registered causal question declaration.

    Fields map directly onto the Target Trial Protocol (Hernán & Robins 2016)
    and the "PICOTS + identification" rubric the article describes.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> d = (rng.uniform(size=n) < 0.5).astype(int)
    >>> y = 1.0 + 0.5 * d + rng.normal(size=n)
    >>> df = pd.DataFrame({"treat": d, "outcome": y})
    >>> q = sp.causal_question("treat", "outcome", data=df, design="rct")
    >>> isinstance(q, sp.CausalQuestion)
    True
    >>> q.identify().estimator
    'regress'
    """

    treatment: str
    outcome: str
    data: Optional[pd.DataFrame] = None
    population: str = ""
    estimand: str = "ATE"
    design: str = "auto"
    time_structure: str = "cross_section"
    time: Optional[str] = None
    id: Optional[str] = None
    covariates: List[str] = field(default_factory=list)
    instruments: List[str] = field(default_factory=list)
    running_variable: Optional[str] = None
    cutoff: Optional[float] = None
    cohort: Optional[str] = None
    notes: str = ""
    engine: str = "ols"

    # Filled by identify() / estimate()
    _plan: Optional[IdentificationPlan] = None
    _result: Optional[EstimationResult] = None

    # --- Serialization / reproducibility -------------------------------- #

    def save(
        self,
        filename: str | Path,
        *,
        fmt: str = "auto",
        note: str = "",
    ) -> "Path":
        """Save the question to a pre-registration file.

        See :func:`statspai.question.preregister.preregister` for details.
        """
        from .preregister import preregister as _pre

        return _pre(self, filename, fmt=fmt, note=note)

    @classmethod
    def load(cls, filename: str | Path) -> "CausalQuestion":
        """Load a CausalQuestion from a preregistration file."""
        from .preregister import load_preregister

        return load_preregister(filename)

    def to_yaml(self) -> str:
        """Render the question as a YAML string (no file I/O)."""
        from .preregister import _yaml_dumps

        return _yaml_dumps({"question": self.to_dict()})

    # --- Introspection --------------------------------------------------- #

    def to_dict(self) -> dict[str, Any]:
        return {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "population": self.population,
            "estimand": self.estimand,
            "design": self.design,
            "time_structure": self.time_structure,
            "time": self.time,
            "id": self.id,
            "covariates": list(self.covariates),
            "instruments": list(self.instruments),
            "running_variable": self.running_variable,
            "cutoff": self.cutoff,
            "cohort": self.cohort,
            "notes": self.notes,
        }

    # --- Identification -------------------------------------------------- #

    def identify(self) -> IdentificationPlan:
        """Choose an estimator based on the declared design / estimand."""
        self._plan = _pick_plan(self)
        return self._plan

    # --- Estimation ------------------------------------------------------ #

    def estimate(self, *, strict: bool = False, **kwargs: Any) -> EstimationResult:
        """Execute the identification plan against ``self.data``.

        The declaration constrains the result: when the design cannot deliver
        the declared estimand (the plan falls back, e.g. CATE -> ATE), the
        result records it under ``deviations``, a ``StatsPAIWarning`` is
        raised, and ``strict=True`` refuses instead. Rows dropped from the
        declared data and estimator keywords passed here are recorded too.
        """
        if self.data is None:
            raise DataInsufficient(
                "CausalQuestion.data must be set before estimate().",
                recovery_hint="Pass data=... when constructing the question.",
            )
        self.data = _require_dataframe(self.data, "data")
        plan = self._plan
        if plan is None:
            plan = self.identify()
        if strict and plan.estimand != self.estimand:
            raise MethodIncompatibility(
                f"The declared estimand {self.estimand!r} cannot be delivered "
                f"by the {plan.estimator!r} plan, which estimates "
                f"{plan.estimand!r}.",
                recovery_hint=(
                    "Change the design or the estimand, or call estimate() "
                    "without strict=True to accept the fallback (recorded "
                    "under result.deviations)."
                ),
                diagnostics={"declared": self.estimand, "delivered": plan.estimand},
            )
        level = kwargs.get("alpha")
        result = _dispatch_estimator(self, plan, **kwargs)
        if level is not None:
            result.alpha = float(level)
        # ``n`` is the estimation sample the estimator reports, not the rows
        # of the declared data (the dispatcher used len(data), which
        # over-reported n whenever rows were dropped).
        under = result.underlying
        used = (getattr(under, "data_info", None) or {}).get("nobs")
        if used is None:
            used = getattr(under, "n_obs", None)
        if isinstance(used, (int, np.integer)) and int(used) > 0:
            result.n = int(used)
        result.declared_estimand = self.estimand
        devs: List[Dict[str, Any]] = []
        if result.estimand != self.estimand:
            reason = "; ".join(
                w for w in plan.warnings if "estimand" in w.lower()
            ) or "; ".join(plan.warnings)
            devs.append(
                {
                    "kind": "estimand",
                    "declared": self.estimand,
                    "delivered": result.estimand,
                    "reason": reason,
                }
            )
            import warnings as _warnings

            from ..exceptions import StatsPAIWarning

            _warnings.warn(
                StatsPAIWarning(
                    f"causal_question declared {self.estimand} but "
                    f"sp.{result.estimator} delivered {result.estimand}.",
                    recovery_hint="Pass strict=True to refuse such fallbacks.",
                    diagnostics={
                        "declared": self.estimand,
                        "delivered": result.estimand,
                    },
                ),
                stacklevel=2,
            )
        n_rows = len(self.data)
        if isinstance(result.n, (int, np.integer)) and 0 < int(result.n) < n_rows:
            devs.append(
                {
                    "kind": "sample",
                    "declared_rows": n_rows,
                    "estimation_rows": int(result.n),
                }
            )
        if kwargs:
            devs.append({"kind": "override", "arguments": sorted(kwargs)})
        result.deviations = devs
        self._result = result
        return result

    # --- Report ---------------------------------------------------------- #

    def report(self, fmt: str = "markdown") -> str:
        """Render a Methods + Results narrative."""
        plan = self._plan
        if plan is None:
            plan = self.identify()
        result = self._result
        if result is None:
            raise MethodIncompatibility(
                "Run .estimate() before .report().",
                recovery_hint="Call q.estimate() before rendering a report.",
            )
        return _render_report(self, plan, result, fmt=fmt)

    # --- Paper builder --------------------------------------------------- #

    def paper(
        self,
        *,
        fmt: str = "markdown",
        output_path: Optional[str] = None,
        dag: Any = None,
        include_robustness: bool = True,
        cite: bool = True,
        reviewer_mode: bool = False,
    ) -> Any:
        """Build a full :class:`PaperDraft` from this declared question.

        Convenience wrapper around :func:`statspai.paper_from_question`.
        Calls ``identify()`` and ``estimate()`` on demand, then assembles
        a Question / Data / Identification / Estimator / Results /
        Robustness / References draft. Renders to markdown by default;
        pass ``fmt='qmd'`` for a Quarto document with statspai
        provenance and an auto-appended Reproducibility appendix.

        Examples
        --------
        >>> import os, tempfile
        >>> import statspai as sp
        >>> df = sp.dgp_did(n_units=100, n_periods=10, seed=0)
        >>> df["first_treat"] = df["first_treat"].fillna(0).astype(int)
        >>> q = sp.causal_question("first_treat", "y", data=df, design="did",
        ...                        estimand="ATT", time="time", id="unit")
        >>> draft = q.paper(fmt='qmd')
        >>> list(draft.sections)[:3]
        ['Question', 'Data', 'Identification']
        >>> draft.write(os.path.join(tempfile.mkdtemp(), "paper.qmd"))
        """
        from ..workflow.paper import paper_from_question

        return paper_from_question(
            self,
            fmt=fmt,
            output_path=output_path,
            include_robustness=include_robustness,
            cite=cite,
            dag=dag,
            reviewer_mode=reviewer_mode,
        )


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #


@accepts_aliases(treat="treatment", y="outcome")
def causal_question(
    treatment: str,
    outcome: str,
    *,
    data: Optional[pd.DataFrame] = None,
    population: str = "",
    estimand: str = "ATE",
    design: str = "auto",
    time_structure: str = "cross_section",
    time: Optional[str] = None,
    id: Optional[str] = None,
    covariates: Optional[Sequence[str]] = None,
    instruments: Optional[Sequence[str]] = None,
    running_variable: Optional[str] = None,
    cutoff: Optional[float] = None,
    cohort: Optional[str] = None,
    notes: str = "",
    engine: str = "ols",
) -> CausalQuestion:
    """Declare a causal question (see :class:`CausalQuestion`).

    Supported ``design`` values
    ---------------------------
    Classical / quasi-experimental:
      - ``'rct'`` — randomised assignment; OLS ATE.
      - ``'iv'`` / ``'natural_experiment'`` — 2SLS / LATE.
      - ``'regression_discontinuity'`` — local polynomial RD.
      - ``'did'`` / ``'event_study'`` — difference-in-differences.
      - ``'synthetic_control'`` — convex-hull weighting.
      - ``'longitudinal_observational'`` — MSM / g-formula.
      - ``'selection_on_observables'`` — AIPW (default).

    ML-based selection-on-observables (v1.13+):
      - ``'dml'`` — Double/debiased ML for ATE / LATE
        [chernozhukov2018double].
      - ``'tmle'`` — Targeted Maximum Likelihood with Super Learner
        [vanderlaan2006targeted].
      - ``'metalearner'`` — S/T/X/R/DR-Learner for tau(x);
        population ATE summary via AIPW influence function
        [kunzel2019metalearners; nie2021quasi].
      - ``'causal_forest'`` — honest random forest for tau(x)
        [athey2019generalized; wager2018estimation]; population
        ATE inference uses cross-fit AIPW
        [vanderlaan2003unified; chernozhukov2018double].

    All bib keys above resolve in ``paper.bib``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> d = (rng.uniform(size=n) < 0.5).astype(int)
    >>> x = rng.normal(size=n)
    >>> y = 1.0 + 0.5 * d + 0.3 * x + rng.normal(size=n)
    >>> df = pd.DataFrame({"treat": d, "outcome": y, "x": x})
    >>> q = sp.causal_question("treat", "outcome", data=df,
    ...                        design="rct", covariates=["x"])
    >>> plan = q.identify()
    >>> plan.estimator
    'regress'
    >>> res = q.estimate()
    >>> res.estimand
    'ATE'
    """
    treatment = _require_column_name(treatment, "treatment")
    outcome = _require_column_name(outcome, "outcome")
    estimand = _require_string_option(estimand, "estimand").upper()
    design = _require_string_option(design, "design")
    time_structure = _require_string_option(time_structure, "time_structure")
    if data is not None:
        data = _require_dataframe(data, "data")
    if time is not None:
        time = _require_column_name(time, "time")
    if id is not None:
        id = _require_column_name(id, "id")
    covariates = _coerce_optional_column_list(covariates, "covariates")
    instruments = _coerce_optional_column_list(instruments, "instruments")
    if running_variable is not None:
        running_variable = _require_column_name(running_variable, "running_variable")
    if cohort is not None:
        cohort = _require_column_name(cohort, "cohort")

    if estimand not in _VALID_ESTIMANDS:
        raise MethodIncompatibility(
            f"estimand must be one of {_VALID_ESTIMANDS}; got {estimand!r}",
            diagnostics={"estimand": estimand},
        )
    if design not in _VALID_DESIGNS:
        raise MethodIncompatibility(
            f"design must be one of {_VALID_DESIGNS}; got {design!r}",
            diagnostics={"design": design},
        )
    if time_structure not in _VALID_TIME:
        raise MethodIncompatibility(
            f"time_structure must be one of {_VALID_TIME}; got {time_structure!r}",
            diagnostics={"time_structure": time_structure},
        )
    engine = _require_string_option(engine, "engine")
    if engine not in ("ols", "bayes"):
        raise MethodIncompatibility(
            f"engine must be 'ols' or 'bayes'; got {engine!r}",
            diagnostics={"engine": engine},
        )
    return CausalQuestion(
        treatment=treatment,
        outcome=outcome,
        data=data,
        population=population,
        estimand=estimand,
        design=design,
        time_structure=time_structure,
        time=time,
        id=id,
        covariates=list(covariates),
        instruments=list(instruments),
        running_variable=running_variable,
        cutoff=cutoff,
        cohort=cohort,
        notes=notes,
        engine=engine,
    )


# --------------------------------------------------------------------------- #
#  Internal: identification logic
# --------------------------------------------------------------------------- #


def _pick_plan(q: CausalQuestion) -> IdentificationPlan:
    design = q.design

    # Explicit design always wins
    if design == "auto":
        design = _auto_design(q)

    if design in ("rct",):
        return IdentificationPlan(
            estimator="regress",
            estimand=q.estimand,
            identification_story=(
                "Randomization guarantees mean independence between "
                "treatment and potential outcomes; OLS on treatment is "
                "unbiased for the ATE."
            ),
            assumptions=["random assignment", "SUTVA / no interference"],
            fallback_estimators=["aipw", "ipw"],
        )
    if design in ("iv", "natural_experiment"):
        if not q.instruments:
            return IdentificationPlan(
                estimator="iv",
                estimand="LATE",
                identification_story="IV / natural experiment.",
                assumptions=[],
                warnings=[
                    "design='iv' but no `instruments=[...]` were supplied. "
                    "Set instruments before estimate().",
                ],
            )
        return IdentificationPlan(
            estimator="iv",
            estimand="LATE",
            identification_story=(
                "Instrumental variables "
                f"{q.instruments} are relevant (first stage) and satisfy "
                "the exclusion restriction; 2SLS recovers the LATE."
            ),
            assumptions=[
                "relevance (cov(Z, D) != 0; first-stage F >> 10)",
                "exclusion restriction (Z affects Y only through D)",
                "monotonicity (no defiers)",
            ],
            fallback_estimators=["liml", "anderson_rubin_ci"],
        )
    if design == "regression_discontinuity":
        return IdentificationPlan(
            estimator="rdrobust",
            estimand=q.estimand if q.estimand in ("ATT", "LATE") else "LATE",
            identification_story=(
                f"Sharp / fuzzy RD at cutoff={q.cutoff} in running "
                f"variable '{q.running_variable}'; continuity of potential "
                "outcomes at the cutoff identifies the local ATE."
            ),
            assumptions=[
                "continuity of E[Y(d) | X=x] at the cutoff",
                "no precise manipulation of the running variable",
            ],
            fallback_estimators=["rd_honest", "rddensity"],
        )
    if design == "did":
        return IdentificationPlan(
            estimator="did",
            estimand="ATT",
            identification_story=(
                "DiD — parallel trends in untreated potential outcomes "
                "plus no anticipation identifies the ATT."
            ),
            assumptions=[
                "parallel trends",
                "no anticipation",
                "stable unit composition",
            ],
            fallback_estimators=[
                "callaway_santanna",
                "sun_abraham",
                "did_imputation",
                "honest_did",
            ],
        )
    if design == "event_study":
        return IdentificationPlan(
            estimator="event_study",
            estimand="ATT",
            identification_story=(
                "Event study — dynamic ATT relative to treatment onset "
                "under parallel trends."
            ),
            assumptions=["parallel trends", "no anticipation"],
            fallback_estimators=["callaway_santanna", "sun_abraham"],
        )
    if design == "synthetic_control":
        return IdentificationPlan(
            estimator="synth",
            estimand="ATT",
            identification_story=(
                "Synthetic control — construct a weighted combination of "
                "untreated units that matches pre-treatment outcomes; "
                "post-treatment divergence identifies the ATT."
            ),
            assumptions=[
                "convex hull: treated unit's pre-trend lies inside donors'",
                "no interference from donor pool",
            ],
            fallback_estimators=["sdid", "augsynth", "scpi"],
        )
    if design == "longitudinal_observational":
        long_warns = []
        if q.estimand == "CATE":
            long_warns.append(
                "Longitudinal MSM / g-formula returns a population-level "
                "marginal effect; declared estimand 'CATE' was coerced to "
                "'ATE'. For heterogeneous longitudinal effects, use "
                "design='metalearner' on a single time slice."
            )
        elif q.estimand == "LATE":
            long_warns.append(
                "Longitudinal design declared but estimand='LATE'; the "
                "MSM / g-formula path identifies ATE, not LATE."
            )
        return IdentificationPlan(
            estimator="longitudinal.analyze",
            estimand=q.estimand if q.estimand in ("ATE", "ATT") else "ATE",
            identification_story=(
                "Sequential exchangeability + positivity given time-"
                "varying covariates; estimated via MSM / g-formula."
            ),
            assumptions=[
                "sequential exchangeability",
                "positivity at every time point",
                "consistency",
            ],
            fallback_estimators=["msm", "ltmle", "gformula"],
            warnings=long_warns,
        )
    if design == "dml":
        # IV-flavoured DML when instruments supplied; otherwise PLR/IRM.
        if q.instruments:
            iv_warns = []
            if q.estimand not in ("LATE", "ATE"):
                iv_warns.append(
                    f"DML+IV identifies the LATE; declared estimand "
                    f"{q.estimand!r} was coerced to 'LATE'."
                )
            iv_flavour = (
                "Double/debiased ML for IV (PLIV / IIVM): orthogonalises "
                "the outcome and treatment with respect to high-dimensional "
                "controls before applying the IV moment; recovers LATE "
                "without requiring linearity in X."
            )
            iv_plan_warns = list(iv_warns)
            if not q.covariates:
                iv_plan_warns.append(
                    "design='dml' requires covariates=[...] (DML "
                    "orthogonalises Y and D against X). Set covariates "
                    "before estimate()."
                )
            return IdentificationPlan(
                estimator="dml",
                estimand="LATE",
                identification_story=iv_flavour,
                assumptions=[
                    "conditional exchangeability of Z given X",
                    "first-stage relevance after controlling for X",
                    "exclusion restriction",
                    "monotonicity (no defiers)",
                    "Donsker / cross-fitting regularity for nuisance learners",
                ],
                fallback_estimators=["iv", "liml", "anderson_rubin_ci"],
                warnings=iv_plan_warns,
            )
        # Non-IV DML: scalar estimate is ATE (PLR/IRM both report ATE).
        coerce_warns = []
        if q.estimand not in ("ATE", "ATT"):
            coerce_warns.append(
                f"DML returns a scalar ATE (PLR/IRM); declared estimand "
                f"{q.estimand!r} was coerced to 'ATE'. For heterogeneous "
                "effects, use design='metalearner' or design='causal_forest'."
            )
        if not q.covariates:
            coerce_warns.append(
                "design='dml' requires covariates=[...] (DML orthogonalises "
                "Y and D against X). Set covariates before estimate()."
            )
        return IdentificationPlan(
            estimator="dml",
            estimand="ATE",
            identification_story=(
                "Double/debiased ML (Chernozhukov et al. 2018): "
                "Neyman-orthogonal moment with cross-fitted ML nuisance "
                "estimators. Recovers ATE under conditional ignorability "
                "without requiring a correctly specified parametric "
                "outcome or propensity model."
            ),
            assumptions=[
                "conditional exchangeability given covariates",
                "positivity (overlap)",
                "cross-fitted nuisance learners converge at o_p(n^{-1/4})",
                "no interference",
            ],
            fallback_estimators=["aipw", "tmle", "metalearner"],
            warnings=coerce_warns,
        )
    if design == "tmle":
        tmle_warns = []
        if q.estimand not in ("ATE", "ATT"):
            tmle_warns.append(
                f"TMLE supports ATE / ATT only; declared estimand "
                f"{q.estimand!r} was coerced to 'ATE'."
            )
        if not q.covariates:
            tmle_warns.append(
                "design='tmle' requires covariates=[...] for the outcome "
                "and propensity nuisance models."
            )
        return IdentificationPlan(
            estimator="tmle",
            estimand=q.estimand if q.estimand in ("ATE", "ATT") else "ATE",
            identification_story=(
                "Targeted Maximum Likelihood (van der Laan & Rubin 2006) "
                "with Super Learner nuisance: doubly robust + "
                "semiparametrically efficient under conditional "
                "ignorability; the targeting step solves the efficient "
                "influence-function score equation exactly."
            ),
            assumptions=[
                "conditional exchangeability given covariates",
                "positivity (propensity bounded away from 0/1)",
                "no interference",
                "Super Learner library rich enough for Q and g",
            ],
            fallback_estimators=["aipw", "dml"],
            warnings=tmle_warns,
        )
    if design == "metalearner":
        # Method targets CATE = tau(x); the SCALAR returned by
        # sp.metalearner is the population ATE (mean of estimated
        # CATEs via the AIPW influence function, v1.11.4+). The plan's
        # estimand reflects what `EstimationResult.estimate` represents
        # — i.e. ATE — to keep result labels honest. Per-unit CATEs
        # are accessible via `result.underlying.model_info['cate']`.
        meta_warns = []
        if not q.covariates:
            meta_warns.append(
                "design='metalearner' requires covariates=[...] — these "
                "are the effect modifiers used to estimate tau(x)."
            )
        return IdentificationPlan(
            estimator="metalearner",
            estimand="ATE",
            identification_story=(
                "Meta-learner for heterogeneous treatment effects "
                "(Künzel et al. 2019, Nie & Wager 2021): estimates "
                "tau(x) = E[Y(1) - Y(0) | X=x] via S/T/X/R/DR-Learner "
                "stages. The reported scalar is the population ATE "
                "(mean over units of estimated tau(x)) with the AIPW "
                "(doubly robust) influence-function SE; per-unit CATEs "
                "are available via result.underlying.model_info['cate']."
            ),
            assumptions=[
                "conditional exchangeability given X",
                "positivity / overlap",
                "no interference",
                "ML nuisance learners converge fast enough for the chosen "
                "learner family (R/DR require o_p(n^{-1/4}))",
            ],
            fallback_estimators=["causal_forest", "dml", "aipw", "tmle"],
            warnings=meta_warns,
        )
    if design == "causal_forest":
        # Two-layer estimation: the honest causal forest provides
        # heterogeneous tau(x) (per-unit CATEs accessible via
        # cf.effect(X)); the population-ATE point and SE come from the
        # cross-fit AIPW influence function — semiparametrically
        # efficient and B-independent. Same pattern as
        # grf::average_treatment_effect in R. Binary treatment only;
        # for continuous use design='dml'.
        cf_warns = []
        if not q.covariates:
            cf_warns.append(
                "design='causal_forest' requires covariates=[...] as "
                "effect modifiers."
            )
        return IdentificationPlan(
            estimator="causal_forest",
            estimand="ATE",
            identification_story=(
                "Generalised Random Forest / Causal Forest "
                "(Athey, Tibshirani & Wager 2019): honest random-forest "
                "estimator of tau(x). Per-unit CATEs and pointwise GRF "
                "intervals via result.underlying.effect(X) / "
                ".effect_interval(X). The reported scalar ATE point "
                "and SE come from the cross-fit AIPW influence "
                "function (van der Laan & Robins 2003; Chernozhukov et "
                "al. 2018) — doubly robust, semiparametrically "
                "efficient, B-independent."
            ),
            assumptions=[
                "conditional exchangeability given X",
                "positivity / overlap",
                "no interference",
                "honest splitting "
                "(separate sub-samples for partition vs leaf estimates)",
                "binary treatment (for AIPW-IF inference)",
            ],
            fallback_estimators=["metalearner", "dml", "aipw"],
            warnings=cf_warns,
        )
    # selection_on_observables
    # When the user asks for heterogeneous effects (CATE) AND has
    # covariates declared, promote metalearner; otherwise AIPW remains
    # the doubly robust default. The CATE→metalearner promotion gates
    # on covariates so identify() and estimate() agree (Bug 1).
    if q.estimand == "CATE" and q.covariates:
        return IdentificationPlan(
            estimator="metalearner",
            estimand="ATE",
            identification_story=(
                "Conditional ignorability given covariates; meta-learner "
                "(DR-Learner default) targets tau(x) under doubly robust "
                "moments. The reported scalar is the population ATE "
                "(mean of estimated CATEs) with AIPW influence-function "
                "SE; per-unit CATEs are in "
                "result.underlying.model_info['cate']."
            ),
            assumptions=[
                "conditional exchangeability given covariates",
                "positivity (overlap in propensity score)",
                "no interference",
            ],
            fallback_estimators=["causal_forest", "dml", "aipw", "tmle"],
        )
    if q.estimand == "CATE" and not q.covariates:
        # Promised CATE but no effect modifiers — AIPW is the right
        # primary, but flag that CATE was dropped.
        return IdentificationPlan(
            estimator="aipw",
            estimand="ATE",
            identification_story=(
                f"Conditional ignorability given {q.covariates}; AIPW "
                "(doubly robust). Declared estimand 'CATE' requires "
                "covariates as effect modifiers; with none supplied the "
                "scalar ATE is the only quantity identified."
            ),
            assumptions=[
                "conditional exchangeability given covariates",
                "positivity (overlap in propensity score)",
                "no interference",
            ],
            fallback_estimators=[
                "dml",
                "tmle",
                "ipw",
                "regress",
                "match",
                "ebalance",
                "causal_forest",
            ],
            warnings=[
                "estimand='CATE' was requested but no covariates were "
                "declared as effect modifiers — falling back to ATE via "
                "AIPW. Pass covariates=[...] to enable a CATE estimator."
            ],
        )
    return IdentificationPlan(
        estimator="aipw",
        estimand=q.estimand,
        identification_story=(
            f"Conditional ignorability given {q.covariates}; AIPW "
            "(doubly robust) is consistent if either the propensity score "
            "or outcome model is correctly specified."
        ),
        assumptions=[
            "conditional exchangeability given covariates",
            "positivity (overlap in propensity score)",
            "no interference",
        ],
        fallback_estimators=[
            "dml",
            "tmle",
            "ipw",
            "regress",
            "match",
            "ebalance",
            "causal_forest",
        ],
    )


def _auto_design(q: CausalQuestion) -> str:
    """Pick a design from the declared fields.

    Order of precedence:
      1. Explicit instruments → IV.
      2. Running variable + cutoff → RD.
      3. Panel / pre-post + time variable → DiD.
      4. Longitudinal → longitudinal_observational.
      5. Estimand=CATE with covariates → metalearner (heterogeneous effects).
      6. Otherwise → selection_on_observables (AIPW).
    """
    if q.instruments:
        return "iv"
    if q.running_variable is not None and q.cutoff is not None:
        return "regression_discontinuity"
    if q.time_structure in ("panel", "pre_post") and q.time is not None:
        return "did"
    if q.time_structure == "longitudinal":
        return "longitudinal_observational"
    if q.estimand == "CATE" and q.covariates:
        return "metalearner"
    return "selection_on_observables"


# --------------------------------------------------------------------------- #
#  Dispatcher: plan -> estimate
# --------------------------------------------------------------------------- #


def _dispatch_bayes_estimator(
    q: CausalQuestion,
    plan: IdentificationPlan,
    data: pd.DataFrame,
    n: int,
    **kwargs: Any,
) -> EstimationResult:
    """Route ``engine='bayes'`` questions to a Bayesian estimator.

    Only designs whose ``CausalQuestion`` fields map cleanly to a Bayesian
    estimator are supported here; the rest fail loud with a pointer to the
    direct ``sp.bayes_*`` entry point. Regression discontinuity maps cleanly
    (``running_variable`` + ``cutoff``); designs needing fields the question
    does not carry (e.g. synthetic control's treated_unit / treatment_time, or
    DiD's post indicator) are deferred.
    """
    design = q.design
    if design == "regression_discontinuity":
        if q.running_variable is None or q.cutoff is None:
            raise MethodIncompatibility(
                "design='regression_discontinuity' with engine='bayes' "
                "requires running_variable=... and cutoff=....",
                diagnostics={
                    "running_variable": q.running_variable,
                    "cutoff": q.cutoff,
                },
            )
        from ..bayes import bayes_rd

        if q.covariates:
            warnings.warn(
                f"sp.bayes_rd has no covariates: {list(q.covariates)} are declared "
                "in the question and not used in the estimate.",
                UserWarning,
                stacklevel=5,
            )
        res = bayes_rd(
            data,
            y=q.outcome,
            running=q.running_variable,
            cutoff=float(q.cutoff),
            **kwargs,
        )
        return EstimationResult(
            estimand=plan.estimand,
            estimator="bayes_rd",
            estimate=float(res.posterior_mean),
            se=float(res.posterior_sd),
            ci=(float(res.hdi_lower), float(res.hdi_upper)),
            n=n,
            underlying=res,
            plan=plan,
        )
    raise MethodIncompatibility(
        f"engine='bayes' via the causal_question facade is not yet wired for "
        f"design={design!r}. Supported: 'regression_discontinuity'. For other "
        "designs call the Bayesian estimator directly (e.g. sp.bayes_did, "
        "sp.bayes_synth, sp.bayes_its, sp.bayes_iv).",
        diagnostics={"design": design, "engine": "bayes"},
    )


def _dispatch_estimator(
    q: CausalQuestion, plan: IdentificationPlan, **kwargs: Any
) -> EstimationResult:
    import statspai as sp

    est_name = plan.estimator
    if q.data is None:
        raise DataInsufficient(
            "CausalQuestion.data must be set before estimate().",
            recovery_hint="Pass data=... when constructing the question.",
        )
    data = _require_dataframe(q.data, "data")
    n = int(len(data))
    res: Any

    if getattr(q, "engine", "ols") == "bayes":
        return _dispatch_bayes_estimator(q, plan, data, n, **kwargs)

    if est_name == "regress":
        formula_parts = [q.outcome, "~", q.treatment]
        if q.covariates:
            formula_parts += ["+"] + [" + ".join(q.covariates)]
        formula = " ".join(formula_parts)
        res = sp.regress(formula, data=data, **kwargs)
        est = float(res.params.get(q.treatment, float("nan")))
        se = float(res.std_errors.get(q.treatment, float("nan")))
        ci_lo = float(res.conf_int_lower.get(q.treatment, float("nan")))
        ci_hi = float(res.conf_int_upper.get(q.treatment, float("nan")))
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=(ci_lo, ci_hi),
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "aipw":
        res = sp.aipw(
            data=data,
            y=q.outcome,
            treat=q.treatment,
            covariates=list(q.covariates),
            **kwargs,
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "iv":
        # 2SLS via formula interface
        from ..iv import fit as _iv_fit

        instrs = " + ".join(q.instruments)
        covs = " + " + " + ".join(q.covariates) if q.covariates else ""
        formula = f"{q.outcome} ~ ({q.treatment} ~ {instrs}){covs}"
        res = _iv_fit(formula, data=data, **kwargs)
        if hasattr(res, "params") and q.treatment in res.params:
            est = float(res.params.get(q.treatment, float("nan")))
            se = float(res.std_errors.get(q.treatment, float("nan")))
            ci = (
                float(res.conf_int_lower.get(q.treatment, float("nan"))),
                float(res.conf_int_upper.get(q.treatment, float("nan"))),
            )
        else:
            est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "did":
        if q.time is None:
            raise MethodIncompatibility(
                "design='did' requires time=....",
                diagnostics={"time": q.time},
            )
        # cohort= names the first-treatment period of a staggered design;
        # that column, not the 0/1 (or dose) treatment, is what sp.did
        # reads as the adoption timing
        did_treat = q.cohort or q.treatment
        did_columns = [q.outcome, q.treatment, did_treat, q.time]
        if q.id is not None:
            did_columns.append(q.id)
        _require_columns_present(data, list(dict.fromkeys(did_columns)), "did")
        did_kwargs = _with_covariates(q, data, kwargs, "covariates", "did")
        res = sp.did(
            data=data,
            y=q.outcome,
            treat=did_treat,
            time=q.time,
            id=q.id,
            **did_kwargs,
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "rdrobust":
        if q.running_variable is None or q.cutoff is None:
            raise MethodIncompatibility(
                "design='regression_discontinuity' requires "
                "running_variable=... and cutoff=....",
                diagnostics={
                    "running_variable": q.running_variable,
                    "cutoff": q.cutoff,
                },
            )
        _require_columns_present(data, [q.outcome, q.running_variable], "rdrobust")
        fuzzy = q.treatment if q.treatment in data.columns else None
        if fuzzy is None:
            warnings.warn(
                f"The data have no column {q.treatment!r}, so the design is "
                "estimated as a sharp RD: everybody on the treated side of the "
                "cutoff is taken to be treated.",
                UserWarning,
                stacklevel=4,
            )
        res = sp.rdrobust(
            data=data,
            y=q.outcome,
            x=q.running_variable,
            c=q.cutoff,
            fuzzy=fuzzy,
            **_with_covariates(q, data, kwargs, "covs", "rdrobust"),
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "synth":
        if q.id is None or q.time is None or q.cutoff is None:
            raise MethodIncompatibility(
                "design='synthetic_control' requires id=..., time=..., "
                "and cutoff=... as the treated unit's first treatment time.",
                diagnostics={"id": q.id, "time": q.time, "cutoff": q.cutoff},
            )
        _require_columns_present(data, [q.outcome, q.id, q.time], "synth")
        res = sp.synth(
            data=data,
            outcome=q.outcome,
            unit=q.id,
            time=q.time,
            treated_unit=q.treatment,
            treatment_time=q.cutoff,
            **_with_covariates(q, data, kwargs, "covariates", "synth"),
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "longitudinal.analyze":
        if q.id is None or q.time is None:
            raise MethodIncompatibility(
                "design='longitudinal_observational' requires id=... " "and time=....",
                diagnostics={"id": q.id, "time": q.time},
            )
        _require_columns_present(
            data,
            [q.outcome, q.treatment, q.id, q.time] + list(q.covariates),
            "longitudinal.analyze",
        )
        from ..longitudinal import analyze as _long_analyze

        res = _long_analyze(
            data=data,
            id=q.id,
            time=q.time,
            treatment=q.treatment,
            outcome=q.outcome,
            time_varying=q.covariates or [],
            **kwargs,
        )
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=float(res.estimate),
            se=float(res.se),
            ci=(float(res.ci[0]), float(res.ci[1])),
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "event_study":
        if q.id is None or q.time is None:
            raise MethodIncompatibility(
                "design='event_study' requires id=... and time=....",
                diagnostics={"id": q.id, "time": q.time},
            )
        treat_time = q.cohort or q.treatment
        es_columns = [q.outcome, q.treatment, treat_time, q.time, q.id]
        _require_columns_present(data, list(dict.fromkeys(es_columns)), "event_study")
        es_kwargs = _with_covariates(q, data, kwargs, "covariates", "event_study")
        res = sp.event_study(
            data=data,
            y=q.outcome,
            treat_time=treat_time,
            time=q.time,
            unit=q.id,
            **es_kwargs,
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "dml":
        if not q.covariates:
            raise MethodIncompatibility(
                "design='dml' requires covariates=[...] (DML orthogonalises "
                "Y and D against X; an empty X is not a DML problem).",
                diagnostics={"design": "dml", "covariates": q.covariates},
            )
        _reject_reserved_kwargs(
            kwargs,
            "dml",
            reserved=("data", "y", "treat", "covariates"),
        )
        # Pick PLR/IRM/PLIV/IIVM from declared fields. Caller can still
        # override via kwargs['model']; if so, we honour their choice and
        # only forward `instrument=` when the chosen model supports it.
        if "model" in kwargs:
            model = kwargs.pop("model")
        elif q.instruments:
            # IIVM requires BOTH a single binary instrument AND a
            # binary treatment (LATE for binary D, binary Z). When
            # either is non-binary, fall through to PLIV. Float-typed
            # binary columns are handled via dropna().nunique().
            if len(q.instruments) == 1:
                z_col = q.instruments[0]
                if z_col not in data.columns:
                    raise ColumnNotFound.from_missing(
                        {"instruments[0]": z_col},
                        list(data.columns),
                        context="CausalQuestion.estimate",
                        extra_diagnostics={"missing_column": z_col},
                    )
                z_binary = data[z_col].dropna().nunique() == 2
                d_binary = data[q.treatment].dropna().nunique() == 2
                model = "iivm" if (z_binary and d_binary) else "pliv"
            else:
                model = "pliv"
        else:
            d = data[q.treatment].dropna()
            model = "irm" if d.nunique() == 2 else "plr"
        is_iv_model = model in ("pliv", "iivm")
        # IV-flavoured models REQUIRE an instrument; non-IV models must
        # NOT receive one (sp.dml will reject the kwarg). This is the
        # collision Bug 2/6 — gate strictly.
        if is_iv_model and not q.instruments:
            raise MethodIncompatibility(
                f"DML model={model!r} requires instruments=[...] on the "
                "CausalQuestion; none were declared.",
                diagnostics={"model": model, "instruments": q.instruments},
            )
        # sp.dml's PLIV / IIVM expect a single scalar instrument. Reject
        # multi-instrument up-front with a pointer to the scalar
        # projection helper, instead of letting sp.dml's error surface
        # deep inside the dispatch.
        if is_iv_model and q.instruments and len(q.instruments) > 1:
            raise MethodIncompatibility(
                f"DML model={model!r} accepts a single scalar instrument; "
                f"got {len(q.instruments)}: {list(q.instruments)!r}. For "
                "multiple instruments, build a scalar first-stage index "
                "first via sp.scalar_iv_projection(data, treat=..., "
                "instruments=[...], covariates=[...]), then declare it "
                "as the single instrument on the CausalQuestion.",
                diagnostics={
                    "model": model,
                    "instruments": list(q.instruments),
                },
            )
        if is_iv_model:
            instrument = kwargs.pop(
                "instrument",
                q.instruments[0] if len(q.instruments) == 1 else list(q.instruments),
            )
        else:
            # Non-IV model: drop any incoming instrument (from the
            # question's declaration or kwargs). Warn loudly when the
            # user's explicit model override clashes with declared
            # instruments — that's almost always a mistake.
            instrument = None
            if q.instruments:
                warnings.warn(
                    f"DML model={model!r} does not accept instruments; "
                    f"the declared instruments {list(q.instruments)!r} "
                    "are being ignored. Use model='pliv' or 'iivm' to "
                    "include them.",
                    UserWarning,
                    stacklevel=2,
                )
            kwargs.pop("instrument", None)
        res = sp.dml(
            data=data,
            y=q.outcome,
            treat=q.treatment,
            covariates=list(q.covariates),
            model=model,
            instrument=instrument,
            **kwargs,
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "tmle":
        if not q.covariates:
            raise MethodIncompatibility(
                "design='tmle' requires covariates=[...] for the outcome "
                "and propensity nuisance models.",
                diagnostics={"design": "tmle", "covariates": q.covariates},
            )
        _reject_reserved_kwargs(
            kwargs,
            "tmle",
            reserved=("data", "y", "treat", "covariates"),
        )
        # plan.estimand has already been normalised to ATE/ATT by
        # _pick_plan; respect any explicit kwargs['estimand'] override.
        tmle_estimand = kwargs.pop("estimand", plan.estimand)
        if tmle_estimand not in ("ATE", "ATT"):
            tmle_estimand = "ATE"
        res = sp.tmle(
            data=data,
            y=q.outcome,
            treat=q.treatment,
            covariates=list(q.covariates),
            estimand=tmle_estimand,
            **kwargs,
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "metalearner":
        if not q.covariates:
            raise MethodIncompatibility(
                "design='metalearner' requires covariates=[...] — these "
                "are the effect modifiers used to estimate tau(x).",
                diagnostics={
                    "design": "metalearner",
                    "covariates": q.covariates,
                },
            )
        _reject_reserved_kwargs(
            kwargs,
            "metalearner",
            reserved=("data", "y", "treat", "covariates"),
        )
        # sp.metalearner does not accept `random_state` directly. When
        # the user passes one via q.estimate(), translate it into
        # seeded outcome / propensity nuisance models so the AIPW SE
        # path becomes reproducible (the KFold inside
        # `_cross_fit_aipw_phi` uses a fixed seed already; the GBM
        # nuisance fits are the remaining source of randomness).
        meta_random_state = kwargs.pop("random_state", None)
        if meta_random_state is not None:
            from sklearn.ensemble import (
                GradientBoostingClassifier,
                GradientBoostingRegressor,
            )

            from ..core._unit_learners import tree_units

            kwargs.setdefault(
                "outcome_model",
                tree_units(
                    GradientBoostingRegressor(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        random_state=meta_random_state,
                    )
                ),
            )
            kwargs.setdefault(
                "propensity_model",
                tree_units(
                    GradientBoostingClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        random_state=meta_random_state,
                    )
                ),
            )
        # learner='dr' is sp.metalearner's default; SE comes from the
        # AIPW influence function regardless of learner family
        # (v1.11.4+ behaviour).
        res = sp.metalearner(
            data=data,
            y=q.outcome,
            treat=q.treatment,
            covariates=list(q.covariates),
            **kwargs,
        )
        est, se, ci = _extract_generic(res)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=est,
            se=se,
            ci=ci,
            n=n,
            underlying=res,
            plan=plan,
        )

    if est_name == "causal_forest":
        if not q.covariates:
            raise MethodIncompatibility(
                "design='causal_forest' requires covariates=[...] as "
                "effect modifiers.",
                diagnostics={
                    "design": "causal_forest",
                    "covariates": q.covariates,
                },
            )
        _reject_reserved_kwargs(
            kwargs,
            "causal_forest",
            reserved=("data", "Y", "T", "X", "formula"),
        )
        # All kwargs flow through to sp.causal_forest except the two the
        # ATE summary needs. ``aipw_n_folds`` is accepted for backward
        # compatibility and ignored: the doubly-robust ATE now comes from the
        # fitted forest's own out-of-bag nuisances (see below).
        kwargs.pop("aipw_n_folds", None)
        alpha = kwargs.pop("alpha", 0.05)
        Y = data[q.outcome].to_numpy()
        T_raw = data[q.treatment].to_numpy()
        X = data[list(q.covariates)].to_numpy()
        # AIPW-IF for ATE assumes binary D. Validate early so the user
        # gets a pointed error instead of an opaque sklearn classifier
        # failure deep inside sp.causal_forest's nuisance fit. Cast
        # defensively (non-numeric strings raise here with the
        # binary-treatment hint, not a cryptic NumPy error). After
        # validation forward the cleaned numeric array — otherwise a
        # numeric-string column (e.g. '0'/'1') would crash the forest.
        try:
            T_numeric = np.asarray(T_raw).astype(float)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                "design='causal_forest' requires a numeric binary "
                "treatment (0/1) for AIPW-IF inference; got a "
                f"non-numeric column ({exc!s}). For continuous "
                "treatments use design='dml'.",
                alternative_functions=["sp.causal_question"],
            ) from exc
        T_unique = np.unique(T_numeric[~np.isnan(T_numeric)])
        if not set(T_unique.tolist()) <= {0.0, 1.0}:
            raise MethodIncompatibility(
                "design='causal_forest' requires a binary treatment "
                "(0/1) for AIPW-IF inference; for continuous treatments "
                "use design='dml'.",
                diagnostics={"treatment_values": T_unique.tolist()},
            )
        # Use the cleaned numeric array everywhere downstream.
        T = T_numeric
        cf = sp.causal_forest(Y=Y, T=T, X=X, **kwargs)
        # The population ATE is the forest's own doubly-robust (AIPW) average
        # over its out-of-bag CATE and nuisance predictions -- the estimand
        # grf::average_treatment_effect reports on top of a causal forest.
        # Until 1.31 this branch fitted the forest and then reported a
        # *separate* cross-fit AIPW with its own nuisance learners, so the
        # estimate, SE and interval did not depend on the forest at all (the
        # number of trees had no effect on them), and a coverage study of
        # this design measured a different estimator from sp.causal_forest.
        summary = cf.average_treatment_effect(target_sample="all")
        ate = float(summary["estimate"])
        se = float(summary["se"])
        from .._deferred import stats as _st

        z = float(_st.norm.ppf(1 - alpha / 2))
        ci = (ate - z * se, ate + z * se)
        return EstimationResult(
            estimand=plan.estimand,
            estimator=est_name,
            estimate=ate,
            se=se,
            ci=ci,
            n=n,
            underlying=cf,
            plan=plan,
        )

    raise NotImplementedError(f"Dispatch for estimator {est_name!r} not implemented.")


def _reject_reserved_kwargs(
    kwargs: dict[str, Any], design: str, *, reserved: tuple[str, ...]
) -> None:
    """Raise a clear TypeError if user kwargs collide with positional
    arguments the dispatcher fills from the CausalQuestion fields.

    Plain ``**kwargs`` forwarding would otherwise produce
    ``TypeError: <fn>() got multiple values for keyword argument 'y'``
    far from the user's call site; this guard catches it early.
    """
    bad = [k for k in reserved if k in kwargs]
    if bad:
        raise MethodIncompatibility(
            f"design={design!r}: the following kwargs collide with the "
            f"CausalQuestion fields and cannot be passed to estimate(): "
            f"{bad!r}. They are populated from "
            "the CausalQuestion's treatment/outcome/covariates/data.",
            diagnostics={"design": design, "reserved_kwargs": bad},
        )


def _extract_generic(res: Any) -> tuple[float, float, tuple[float, float]]:
    """Pull (estimate, se, ci) from a heterogeneous result."""
    est = float(getattr(res, "estimate", float("nan")))
    se = float(getattr(res, "se", float("nan")))
    ci = getattr(res, "ci", None)
    if ci is None or (isinstance(ci, tuple) and any(c is None for c in ci)):
        ci = (est - Z95 * se, est + Z95 * se)
    return est, se, (float(ci[0]), float(ci[1]))


# --------------------------------------------------------------------------- #
#  Report rendering
# --------------------------------------------------------------------------- #


def _render_report(
    q: CausalQuestion,
    plan: IdentificationPlan,
    result: EstimationResult,
    *,
    fmt: str = "markdown",
) -> str:
    lo, hi = result.ci
    if fmt == "markdown":
        return (
            "## Causal Question\n\n"
            f"**Treatment:** {q.treatment}  \n"
            f"**Outcome:** {q.outcome}  \n"
            f"**Population:** {q.population or 'not specified'}  \n"
            f"**Estimand:** {plan.estimand}  \n"
            f"**Design:** {q.design}  \n"
            f"**Time structure:** {q.time_structure}\n\n"
            "## Identification\n\n"
            f"{plan.identification_story}\n\n"
            "Required assumptions:\n"
            + "\n".join(f"- {a}" for a in plan.assumptions)
            + "\n\n"
            "## Estimation\n\n"
            f"Estimator: `sp.{plan.estimator}`  \n"
            f"Estimate = **{result.estimate:+.4f}**, "
            f"{level_label(result.alpha)} CI [{lo:+.4f}, {hi:+.4f}], "
            f"SE = {result.se:.4f}, n = {result.n}.\n"
        )
    if fmt == "text":
        return (
            f"Causal Question: {q.treatment} -> {q.outcome}\n"
            f"Estimand: {plan.estimand} via sp.{plan.estimator}\n"
            f"Estimate = {result.estimate:+.4f} "
            f"({level_label(result.alpha)} CI [{lo:+.4f}, {hi:+.4f}], SE = {result.se:.4f})\n"
            f"Identification: {plan.identification_story}\n"
            "Assumptions: " + "; ".join(plan.assumptions)
        )
    raise MethodIncompatibility(
        "fmt must be 'markdown' or 'text'",
        diagnostics={"fmt": fmt},
    )
