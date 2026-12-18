"""
Unified exception taxonomy for StatsPAI.

Every exception in this module carries a ``recovery_hint`` that tells
agents (and humans) how to react — not just *what* went wrong. The
taxonomy exists so that agent code can ``except`` on a *kind of
failure* (identification, convergence, data, numerical stability)
without having to pattern-match on error messages.

Hierarchy
---------

::

    StatsPAIError
    ├── AssumptionViolation          # parallel trends, exclusion, overlap, …
    │   └── IdentificationFailure    # stronger: no valid estimand
    ├── DataInsufficient             # n too small, too few clusters, thin support
    │   └── ColumnNotFound           # named column absent (+ MethodIncompatibility)
    ├── ConvergenceFailure           # optimizer / MCMC / EM did not converge
    ├── NumericalInstability         # singular design, near-zero variance, NaN
    ├── MethodIncompatibility        # method ≠ data design / options conflict
    └── MissingDependencyError       # optional extra missing (also an ImportError)

Each instance exposes:

* ``recovery_hint`` — short, actionable instruction
* ``diagnostics`` — dict of machine-readable details
* ``alternative_functions`` — ranked list of ``sp.xxx`` alternatives

Agent-oriented example
----------------------

>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> from statspai.exceptions import MethodIncompatibility, StatsPAIError
>>> rng = np.random.default_rng(0)
>>> x = rng.uniform(-1, 1, 200)
>>> df = pd.DataFrame({"x": x, "y": 0.5 * (x >= 0) + rng.normal(size=200)})
>>> try:
...     result = sp.rd(df, y="y", x="x", method="not_a_method")
... except StatsPAIError as e:
...     err = e
>>> isinstance(err, MethodIncompatibility), isinstance(err, ValueError)
(True, True)
>>> print(err.recovery_hint)
Choose one of the supported RD method strings.
>>> err.diagnostics["method"]
'not_a_method'
>>> err.alternative_functions[:2]
['sp.rd', 'sp.rdrobust']
>>> sorted(err.to_dict())[:3]
['alternative_functions', 'class', 'diagnostics']

Raising a structured error from your own code:

>>> from statspai.exceptions import AssumptionViolation
>>> e = AssumptionViolation(
...     "Pre-trends reject parallel trends",
...     recovery_hint="Run sp.pretrends_test(...) or use sp.honest_did",
...     diagnostics={"test": "pretrends", "pvalue": 0.003},
...     alternative_functions=["sp.callaway_santanna"],
... )
>>> e.to_dict()["class"], e.diagnostics["pvalue"]
('AssumptionViolation', 0.003)

Note
----
Most estimators in StatsPAI **still raise** ``ValueError`` /
``RuntimeError`` for historical reasons. This module is intentionally
additive — new code should raise a ``StatsPAIError`` subclass, and old
code will be migrated to the taxonomy without breaking the old catches
(``ValueError`` subclasses are preserved; see each class below).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union


class StatsPAIError(Exception):
    """Base class for all StatsPAI exceptions.

    Agents should catch this to handle any StatsPAI-specific failure
    while letting genuinely unexpected errors (e.g. ``AttributeError``
    from misuse) propagate.

    Parameters
    ----------
    message : str
        Human-readable error message.
    recovery_hint : str, optional
        One-sentence, actionable suggestion for how to recover.
    diagnostics : dict, optional
        Machine-readable details (test statistic, threshold, variable
        names, etc.) so an agent can branch on specifics.
    alternative_functions : list of str, optional
        Ranked list of ``sp.xxx`` names the caller may try next.

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.StatsPAIError(
    ...         "estimation failed", recovery_hint="check inputs"
    ...     )
    ... except sp.StatsPAIError as e:
    ...     print(type(e).__name__, "|", e.recovery_hint)
    StatsPAIError | check inputs
    """

    #: Short identifier surfaced in ``to_dict()`` and agent summaries.
    code: str = "statspai_error"

    def __init__(
        self,
        message: str,
        *,
        recovery_hint: str = "",
        diagnostics: Optional[Dict[str, Any]] = None,
        alternative_functions: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.recovery_hint = recovery_hint
        self.diagnostics: Dict[str, Any] = dict(diagnostics or {})
        self.alternative_functions: List[str] = list(alternative_functions or [])

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.recovery_hint:
            return f"{self.message}\n  -> recovery: {self.recovery_hint}"
        return self.message

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dict for agent consumption."""
        return {
            "kind": self.code,
            "class": type(self).__name__,
            "message": self.message,
            "recovery_hint": self.recovery_hint,
            "diagnostics": dict(self.diagnostics),
            "alternative_functions": list(self.alternative_functions),
        }


# --------------------------------------------------------------------- #
#  Domain-specific errors
# --------------------------------------------------------------------- #


class AssumptionViolation(StatsPAIError, ValueError):
    """An identifying assumption is violated by the data.

    Typical triggers:

    * DID → parallel trends rejected
    * RD → bunching / manipulation at the cutoff
    * IV → weak instrument / exclusion restriction failure
    * Matching / IPW → insufficient overlap / extreme weights

    Subclasses :class:`ValueError` for backwards compatibility with
    code that already catches ``ValueError``.

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.AssumptionViolation("overlap fails for treated units")
    ... except sp.StatsPAIError as e:
    ...     print(type(e).__name__)
    AssumptionViolation
    """

    code = "assumption_violation"


class IdentificationFailure(AssumptionViolation):
    """The target estimand is not identified under the chosen design.

    Stronger than :class:`AssumptionViolation`: no amount of re-tuning
    within the current method will fix it — the caller must switch
    method or add structure.

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.IdentificationFailure("estimand not identified")
    ... except sp.AssumptionViolation as e:
    ...     print(type(e).__name__, isinstance(e, sp.StatsPAIError))
    IdentificationFailure True
    """

    code = "identification_failure"


class DataInsufficient(StatsPAIError, ValueError):
    """Sample or design is too small / sparse for the chosen method.

    Typical triggers:

    * n below the method's minimum (e.g. CS DID with 1 period)
    * too few clusters for cluster-robust inference
    * thin support near the RD cutoff
    * too few treated units for synthetic control

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.DataInsufficient("too few clusters for cluster-robust SE")
    ... except sp.StatsPAIError as e:
    ...     print(type(e).__name__)
    DataInsufficient
    """

    code = "data_insufficient"


class ConvergenceFailure(StatsPAIError, RuntimeError):
    """An iterative algorithm did not converge.

    Covers optimizer (BFGS / IPOPT), EM, MCMC (rhat / ESS thresholds),
    iterative HDFE demeaning, and cross-fitting loops.

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.ConvergenceFailure("optimizer did not converge")
    ... except sp.StatsPAIError as e:
    ...     print(type(e).__name__, isinstance(e, RuntimeError))
    ConvergenceFailure True
    """

    code = "convergence_failure"


class NumericalInstability(StatsPAIError, RuntimeError, ValueError):
    """Computation hit a numerical corner case.

    Covers singular / near-singular design matrices, near-zero weight
    denominators, NaNs in sandwich variance, and similar.

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.NumericalInstability("singular design matrix")
    ... except sp.StatsPAIError as e:
    ...     print(type(e).__name__, isinstance(e, RuntimeError),
    ...           isinstance(e, ValueError))
    NumericalInstability True True
    """

    code = "numerical_instability"


class MethodIncompatibility(StatsPAIError, ValueError):
    """The requested method is incompatible with the data / options.

    Typical triggers:

    * panel method called on cross-section
    * staggered estimator called with only one treatment cohort
    * ``robust="hac"`` with no time index

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.MethodIncompatibility("panel method on cross-section")
    ... except sp.StatsPAIError as e:
    ...     print(type(e).__name__)
    MethodIncompatibility
    """

    code = "method_incompatibility"


class ColumnNotFound(DataInsufficient, MethodIncompatibility):
    """A column named in the call is not present in the DataFrame.

    Raised by the shared column validators (``statspai._input_validation``
    and the ``sp.did`` front door).  It is *both* a
    :class:`DataInsufficient` and a :class:`MethodIncompatibility` (and
    therefore a :class:`ValueError`), because the two validators it
    replaces historically raised one or the other — every existing
    ``except`` clause keeps catching it.

    ``diagnostics`` carries ``missing_columns``, ``available_columns`` and
    ``did_you_mean`` (``{argument_or_column: closest_existing_column}``),
    so an agent can repair the call without parsing the message.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> from statspai.exceptions import ColumnNotFound
    >>> df = pd.DataFrame({"y": [1.0, 2.0], "d": [0, 1], "t": [0, 1]})
    >>> try:
    ...     sp.did(df, y="yy", treat="d", time="t")
    ... except ColumnNotFound as e:
    ...     err = e
    >>> err.to_dict()["kind"], err.diagnostics["did_you_mean"]
    ('column_not_found', {'y': 'y'})
    >>> isinstance(err, sp.MethodIncompatibility), isinstance(err, ValueError)
    (True, True)
    """

    code = "column_not_found"

    @classmethod
    def from_missing(
        cls,
        missing: Union[Mapping[str, Any], Sequence[Any]],
        available: Sequence[Any],
        *,
        message: Optional[str] = None,
        recovery_hint: Optional[str] = None,
        extra_diagnostics: Optional[Dict[str, Any]] = None,
        context: Optional[str] = None,
        extra_hint: Optional[str] = None,
    ) -> "ColumnNotFound":
        """Build the error (with did-you-mean suggestions) from the gap.

        Parameters
        ----------
        missing : mapping or sequence
            ``{argument_label: column}`` (preferred; labels are what the
            caller typed, e.g. ``"y"``) or a plain list of column names.
        available : sequence
            The DataFrame's columns.
        message : str, optional
            Override the default ``"Column(s) not found in data: ..."``
            message.
        recovery_hint : str, optional
            Override the generated hint.  By default the hint names every
            suggestion, e.g. ``"y='yy' not found; did you mean 'y'?"``.
        extra_diagnostics : dict, optional
            Merged into ``diagnostics``.
        context : str, optional
            Name of the calling function; prefixes the default message
            (``"sp.rdrobust: Column(s) not found in data: ..."``).  Ignored
            when ``message`` is given.
        extra_hint : str, optional
            Appended to the generated hint (e.g. ``"Pass the frame the
            model was fitted on."``), so site-specific advice and the
            did-you-mean suggestions both survive.
        """
        if isinstance(missing, Mapping):
            pairs = [(str(k), v) for k, v in missing.items()]
            missing_diag: Any = {str(k): v for k, v in missing.items()}
        else:
            pairs = [(str(c), c) for c in missing]
            missing_diag = [str(c) for c in missing]
        avail = [str(c) for c in available]
        suggestions = suggest_columns([c for _, c in pairs], avail)
        did_you_mean = {
            label: suggestions[str(col)]
            for label, col in pairs
            if suggestions.get(str(col)) is not None
        }
        details = ", ".join(
            f"{label}={col!r}" if label != str(col) else repr(col)
            for label, col in pairs
        )
        if message is None:
            shown = ", ".join(sorted(avail)[:10])
            message = (
                f"Column(s) not found in data: {details}. "
                f"Available: {shown}" + (" ..." if len(avail) > 10 else "")
            )
            if context:
                message = f"{context}: {message}"
        if recovery_hint is None:
            bits = []
            for label, col in pairs:
                sug = did_you_mean.get(label)
                where = f"{label}={col!r}" if label != str(col) else f"{col!r}"
                if sug is not None:
                    bits.append(f"{where} not found; did you mean {sug!r}?")
                else:
                    bits.append(f"{where} not found")
            joined = "; ".join(bits)
            if not joined.endswith("?"):
                joined += "."
            recovery_hint = (
                f"{joined} Check the column-name arguments against data.columns."
            )
            if extra_hint:
                recovery_hint = f"{recovery_hint} {extra_hint}"
        diagnostics: Dict[str, Any] = {
            "missing_columns": missing_diag,
            "available_columns": avail,
            "did_you_mean": did_you_mean,
        }
        if extra_diagnostics:
            diagnostics.update(extra_diagnostics)
        return cls(message, recovery_hint=recovery_hint, diagnostics=diagnostics)


class PreflightFailed(MethodIncompatibility):
    """The guard refused an estimator call because its preflight failed.

    Raised only under ``sp.guard("strict")`` (or ``STATSPAI_GUARD=strict``),
    before the estimator runs, when :func:`statspai.preflight` returns
    ``FAIL`` for the data and arguments of the call. ``diagnostics`` carries
    the full preflight payload under ``"preflight"``. It is a
    :class:`MethodIncompatibility`, and therefore a :class:`ValueError`.

    Examples
    --------
    >>> import statspai as sp
    >>> try:
    ...     raise sp.PreflightFailed("preflight failed")
    ... except sp.MethodIncompatibility as e:
    ...     print(e.to_dict()["kind"])
    preflight_failed
    """

    code = "preflight_failed"


class MissingDependencyError(StatsPAIError, ImportError):
    """An optional dependency needed by this function is not installed.

    Subclasses :class:`ImportError` so ``except ImportError`` keeps
    working.  ``diagnostics`` carries ``package`` (the importable module),
    ``extra`` (the StatsPAI extra that pulls it in, if any) and
    ``install`` (the exact ``pip install`` command to run).

    Examples
    --------
    >>> from statspai.exceptions import MissingDependencyError
    >>> e = MissingDependencyError.for_package("pyfixest", extra="fixest")
    >>> e.diagnostics["install"]
    'pip install "statspai[fixest]"'
    >>> isinstance(e, ImportError), e.to_dict()["kind"]
    (True, 'missing_dependency')
    """

    code = "missing_dependency"

    @classmethod
    def for_package(
        cls,
        package: str,
        *,
        extra: Optional[str] = None,
        pip_name: Optional[str] = None,
        purpose: str = "",
    ) -> "MissingDependencyError":
        """Build the error for a missing importable module ``package``.

        Parameters
        ----------
        package : str
            Importable module name, e.g. ``"pyfixest"``.
        extra : str, optional
            StatsPAI optional-dependency group that installs it
            (``pip install "statspai[<extra>]"``).
        pip_name : str, optional
            PyPI distribution name when it differs from ``package``.
        purpose : str, optional
            What the package is needed for (appears in the message).
        """
        install = (
            f'pip install "statspai[{extra}]"'
            if extra
            else f"pip install {pip_name or package}"
        )
        alt = f"pip install {pip_name or package}"
        what = f" for {purpose}" if purpose else ""
        message = f"{package} is required{what} but is not installed."
        hint = f"Install it with: {install}" + (f" (or: {alt})" if extra else "")
        return cls(
            message,
            recovery_hint=hint,
            diagnostics={
                "package": package,
                "extra": extra,
                "install": install,
            },
        )


def suggest_columns(
    wanted: Sequence[Any], available: Sequence[Any], *, cutoff: float = 0.6
) -> Dict[str, Optional[str]]:
    """Closest existing column for each requested-but-missing name.

    A case-insensitive exact match wins; otherwise :mod:`difflib` picks the
    closest name with similarity ``>= cutoff``.  Names with no candidate map
    to ``None``.

    Examples
    --------
    >>> from statspai.exceptions import suggest_columns
    >>> suggest_columns(["Wage", "yy", "zzz"], ["wage", "y", "id"])
    {'Wage': 'wage', 'yy': 'y', 'zzz': None}
    """
    import difflib

    avail = [str(c) for c in available]
    lower: Dict[str, str] = {}
    for c in avail:
        lower.setdefault(c.lower(), c)
    out: Dict[str, Optional[str]] = {}
    for w in wanted:
        key = str(w)
        hit = lower.get(key.lower())
        if hit is None:
            close = difflib.get_close_matches(key, avail, n=1, cutoff=cutoff)
            if not close:
                low = difflib.get_close_matches(
                    key.lower(), list(lower), n=1, cutoff=cutoff
                )
                close = [lower[low[0]]] if low else []
            hit = close[0] if close else None
        out[key] = hit
    return out


# --------------------------------------------------------------------- #
#  Warnings
# --------------------------------------------------------------------- #


class StatsPAIWarning(UserWarning):
    """Base warning class for soft (non-raising) StatsPAI diagnostics.

    Instances are not exceptions; they are raised via ``warnings.warn``.
    A warning carries the same ``recovery_hint`` / ``diagnostics`` shape
    as an error so agent code can handle both consistently via
    ``warnings.catch_warnings``.

    Examples
    --------
    >>> import statspai as sp
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as w:
    ...     warnings.simplefilter("always")
    ...     warnings.warn("soft diagnostic", sp.StatsPAIWarning)
    ...     print(issubclass(w[-1].category, Warning))
    True
    """

    #: Short identifier surfaced in agent summaries.
    code: str = "statspai_warning"

    def __init__(
        self,
        message: str = "",
        *,
        recovery_hint: str = "",
        diagnostics: Optional[Dict[str, Any]] = None,
        alternative_functions: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.recovery_hint = recovery_hint
        self.diagnostics: Dict[str, Any] = dict(diagnostics or {})
        self.alternative_functions: List[str] = list(alternative_functions or [])

    def to_dict(self) -> Dict[str, Any]:  # pragma: no cover - mirrors error
        return {
            "kind": self.code,
            "class": type(self).__name__,
            "message": self.message,
            "recovery_hint": self.recovery_hint,
            "diagnostics": dict(self.diagnostics),
            "alternative_functions": list(self.alternative_functions),
        }


class ConvergenceWarning(StatsPAIWarning):
    """Soft convergence warning — fit produced output but diagnostics
    suggest instability (e.g. rhat > 1.01, ESS < 400).

    Examples
    --------
    >>> import statspai as sp
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as w:
    ...     warnings.simplefilter("always")
    ...     warnings.warn("ess below 400", sp.ConvergenceWarning)
    ...     print(issubclass(w[-1].category, sp.StatsPAIWarning))
    True
    """

    code = "convergence_warning"


class AssumptionWarning(StatsPAIWarning):
    """Soft assumption warning — a test flags concern but the caller
    chose to proceed (e.g. borderline pre-trend p-value).

    Examples
    --------
    >>> import statspai as sp
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as w:
    ...     warnings.simplefilter("always")
    ...     warnings.warn("borderline pre-trend", sp.AssumptionWarning)
    ...     print(issubclass(w[-1].category, sp.StatsPAIWarning))
    True
    """

    code = "assumption_warning"


# --------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------- #


def warn(category: type, message: str, *, stacklevel: int = 2, **kwargs: Any) -> None:
    """Emit a :class:`StatsPAIWarning` with the rich-payload shape.

    Mirrors :func:`warnings.warn` but constructs the warning instance
    so the ``recovery_hint`` / ``diagnostics`` / ``alternative_functions``
    fields survive the round-trip through :mod:`warnings`.

    Parameters
    ----------
    category : type
        A :class:`StatsPAIWarning` subclass.
    message : str
        Human-readable message.
    stacklevel : int, default 2
        Passed through to :func:`warnings.warn`.
    **kwargs
        Forwarded to the warning constructor
        (``recovery_hint`` / ``diagnostics`` / ``alternative_functions``).
    """
    if not (isinstance(category, type) and issubclass(category, StatsPAIWarning)):
        raise TypeError(
            "category must be a StatsPAIWarning subclass; " f"got {category!r}"
        )
    warnings.warn(category(message, **kwargs), stacklevel=stacklevel)


__all__ = [
    "StatsPAIError",
    "AssumptionViolation",
    "IdentificationFailure",
    "DataInsufficient",
    "ConvergenceFailure",
    "NumericalInstability",
    "MethodIncompatibility",
    "ColumnNotFound",
    "PreflightFailed",
    "MissingDependencyError",
    "suggest_columns",
    "StatsPAIWarning",
    "ConvergenceWarning",
    "AssumptionWarning",
    "warn",
]
