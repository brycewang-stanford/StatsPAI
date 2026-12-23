"""Preflight before every estimator call, audit after it.

``sp.guard()`` switches on a mode in which each call of a guarded estimator
(``sp.regress``, ``sp.feols``, ``sp.did``, ``sp.callaway_santanna``,
``sp.rdrobust``, ``sp.ivreg``, ``sp.iv``, ``sp.match``, ``sp.dml``,
``sp.synth`` and the others in :data:`GUARDED`) does three things around the
fit:

1. Before it, :func:`statspai.preflight` runs on the same data and
   arguments. Under ``"strict"`` a ``FAIL`` verdict refuses the call with
   :class:`statspai.PreflightFailed` and the estimator does not run.
2. After it, :func:`statspai.audit` reads the fitted result.
3. Both are attached to the result as ``result.guard`` (a
   :class:`GuardReport`) and printed to standard error as lines that start
   with ``[statspai guard]``: one line for a clean fit, a short block when a
   check failed, a check is missing or the report is not the conventional
   one.

Setting the environment variable ``STATSPAI_GUARD`` (``warn``, ``strict``)
switches the mode on at ``import statspai``. The StatsPAI plugin for Claude
Code sets it for every command an agent runs, so the agent reads the guard
lines in the command output before it reports an estimate.

The guard never changes an estimate. It does not alter the arguments, and
the estimator runs exactly as it would without it. When the guard is off,
or was never switched on, nothing in this module runs.

Calls are seen through the ``statspai`` namespace: ``sp.feols(...)`` and a
name imported as ``from statspai import feols`` after the guard was switched
on. A function imported from a submodule (``from statspai.fixest import
feols``) is not seen. A guarded estimator that calls another guarded
estimator is checked once, at the outer call.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import os
import sys
import threading
import warnings
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import pandas as pd

GuardMode = Literal["warn", "strict", "off"]

#: Public estimator -> preflight check table. Entries whose value is
#: ``None`` choose the table from the call (see ``_preflight_call``).
GUARDED: Dict[str, Optional[str]] = {
    "regress": "regress",
    "feols": "feols",
    "hdfe_ols": "hdfe_ols",
    "panel": "panel",
    "did": None,
    "did_2x2": "did_2x2",
    "did_analysis": None,
    "callaway_santanna": "callaway_santanna",
    "sun_abraham": "sun_abraham",
    "did_imputation": "did_imputation",
    "rdrobust": "rdrobust",
    "ivreg": "ivreg",
    "ebalance": "ebalance",
    "match": "match",
    "sbw": "sbw",
    "dml": "dml",
    "synth": "synth",
    "sdid": "sdid",
}

#: Callable modules (``sp.iv(...)``, ``sp.rd(...)``) delegate to a module
#: function looked up at call time; the guard wraps that function so the
#: module objects, and ``sp.iv.<submodule>`` access, stay as they are.
_DISPATCHERS: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("statspai.iv", "_dispatch"): ("iv", "iv"),
    ("statspai.rd", "_rd_dispatch"): ("rd", "rd"),
}

_PREFIX = "[statspai guard]"
_ENV = "STATSPAI_GUARD"
_MODES = ("warn", "strict", "off")
_ENV_VALUES = {
    "1": "warn",
    "on": "warn",
    "true": "warn",
    "yes": "warn",
    "warn": "warn",
    "strict": "strict",
    "0": "off",
    "off": "off",
    "false": "off",
    "no": "off",
    "": "off",
}
#: Audit actions that need no reader attention beyond the estimate.
_CLEAN_ACTIONS = ("report", "no_rule")
#: Missing audit checks listed in the printed block (all are in
#: ``result.guard``).
_MAX_LISTED = 4
_MAX_TEXT = 320

_LOCK = threading.Lock()
_LOCAL = threading.local()
_STATE: Dict[str, Any] = {"mode": "off", "quiet": False, "installed": False}
_MARK = "_statspai_guard_wrapper"
#: (namespace, name, estimator, wrapper) for every name the guard replaced
_ORIGINALS: List[Tuple[Dict[str, Any], str, Callable[..., Any], Any]] = []


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------


class GuardReport(dict):
    """What the guard found for one estimator call.

    A ``dict`` with keys ``call`` (``"sp.did"``), ``mode``, ``preflight``
    (the :func:`statspai.preflight` payload, or ``None`` when the call's
    arguments are not ones preflight checks), ``audit`` (the
    :func:`statspai.audit` report, or ``None`` when the call raised or was
    refused), ``action`` (the audit verdict's action: ``"report"``,
    ``"report_adjusted"``, ``"report_with_caveat"``, ``"do_not_report"``,
    ``"review_failed_checks"`` or ``"no_rule"``) and ``outcome``
    (``"fitted"``, ``"refused"`` or the name of the exception the call
    raised). Printing it gives the lines the guard writes to standard
    error.
    """

    @property
    def clean(self) -> bool:
        """``True`` when nothing in the report needs the reader's attention."""
        pre = self.get("preflight")
        if pre is not None and pre.get("verdict") != "PASS":
            return False
        if self.get("outcome") != "fitted":
            return False
        if self.get("action") not in _CLEAN_ACTIONS:
            return False
        return not _attention_checks(self.get("audit"))

    def lines(self, brief: bool = False) -> List[str]:
        """The report as ``[statspai guard]`` lines.

        ``brief=True`` gives the header line alone.
        """
        pre = self.get("preflight")
        audit = self.get("audit")
        parts = [self.get("call", "sp.?")]
        if pre is None:
            parts.append("preflight not applicable")
        else:
            parts.append(f"preflight {pre.get('verdict')}")
            if pre.get("data_warnings"):
                parts.append(f"data issues {len(pre['data_warnings'])}")
        outcome = self.get("outcome")
        if outcome == "refused":
            parts.append("refused (strict mode)")
        elif outcome != "fitted":
            parts.append(f"raised {outcome}")
        else:
            parts.append(f"audit {self.get('action') or 'n/a'}")
            summary = (audit or {}).get("summary") or {}
            if summary.get("n_total"):
                parts.append(f"checks {summary.get('passed', 0)}/{summary['n_total']}")
        out = [f"{_PREFIX} " + " | ".join(str(p) for p in parts)]
        if brief:
            return out
        detail: List[str] = []
        if pre is not None:
            for chk in pre.get("checks") or []:
                if chk.get("status") in ("failed", "warning"):
                    status = "FAIL" if chk["status"] == "failed" else "warn"
                    detail.append(
                        f"preflight {status} {chk.get('name')}: "
                        + _short(chk.get("message"))
                    )
            for msg in pre.get("data_warnings") or []:
                detail.append("data: " + _short(_message(msg)))
        if audit is not None and outcome == "fitted":
            verdict = audit.get("verdict") or {}
            if self.get("action") not in _CLEAN_ACTIONS and verdict.get("reason"):
                detail.append("audit: " + _short(verdict["reason"]))
            listed = _attention_checks(audit)
            for chk in listed[:_MAX_LISTED]:
                fn = chk.get("suggest_function")
                tail = f" -> {fn}" if fn else ""
                detail.append(f"{chk.get('status')} {chk.get('name')}{tail}")
            if len(listed) > _MAX_LISTED:
                detail.append(f"... {len(listed) - _MAX_LISTED} more in result.guard")
        if detail:
            out.extend(f"{_PREFIX}   " + d for d in detail)
            if outcome == "fitted":
                out.append(f"{_PREFIX}   full preflight and audit: result.guard")
        return out

    def __str__(self) -> str:
        return "\n".join(self.lines())

    __repr__ = __str__


def _message(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("message") or item)
    return str(item)


def _short(text: Any) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 3] + "..."


def _attention_checks(audit: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Failed checks, then missing high / medium importance ones."""
    if not audit:
        return []
    checks = audit.get("checks") or []
    failed = [c for c in checks if c.get("status") == "failed"]
    missing = [
        c
        for c in checks
        if c.get("status") == "missing"
        and c.get("importance") in ("high", "medium")
        and c.get("suggest_function")
    ]
    return failed + missing


# --------------------------------------------------------------------------
# Preflight arguments
# --------------------------------------------------------------------------


def _named_arguments(
    fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """The call's arguments by parameter name, ``None`` if they do not bind.

    Resolves the spellings the estimator accepts on top of its signature:
    ``@accepts_aliases`` keywords (``id=`` for ``group=``) and, for a
    data-first estimator, a formula passed first (``@accepts_formula_first``).
    """
    aliases = getattr(fn, "__statspai_aliases__", None) or {}
    if aliases:
        kwargs = dict(kwargs)
        for alias, target in aliases.items():
            if alias in kwargs and target not in kwargs:
                kwargs[target] = kwargs.pop(alias)
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params = list(signature.parameters)
    if (
        args
        and isinstance(args[0], str)
        and params[:1] == ["data"]
        and "formula" in params
        and "formula" not in kwargs
    ):
        kwargs = dict(kwargs, formula=args[0])
        args = args[1:]
    try:
        bound = signature.bind_partial(*args, **kwargs)
    except TypeError:
        return None
    named: Dict[str, Any] = {}
    for key, value in bound.arguments.items():
        kind = bound.signature.parameters[key].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            named.update(value)
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        else:
            named[key] = value
    return named


def _binary(series: pd.Series) -> bool:
    values = set(series.dropna().unique())
    return values <= {0, 1, True, False}


def _did_table(named: Dict[str, Any], data: pd.DataFrame) -> Optional[str]:
    """The check table for an ``sp.did`` / ``sp.did_analysis`` call.

    Follows the dispatch of ``sp.did(method='auto')``: a 0/1 treatment is
    the two-group design, a cohort column with a unit id is staggered.
    """
    treat = named.get("treat")
    method = str(named.get("method") or "auto").lower()
    if not isinstance(treat, str) or treat not in data.columns:
        return "did"  # the column checks report what is wrong
    if method in ("cs", "callaway_santanna"):
        return "callaway_santanna"
    if method not in ("auto", "2x2", "classic", "twfe"):
        return "did" if _binary(data[treat]) else None
    if _binary(data[treat]):
        return "did"
    return "callaway_santanna" if named.get("id") is not None else "did"


def _preflight_call(
    name: str, named: Dict[str, Any], data: pd.DataFrame
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """``(check table, preflight kwargs)`` for this call, or ``None`` when
    its arguments are not a shape preflight checks."""
    table = GUARDED.get(name) if name in GUARDED else name
    kw = {k: v for k, v in named.items() if k not in ("data", "method")}
    if name in ("did", "did_analysis"):
        table = _did_table(named, data)
        if table is None:
            return None
        if table == "callaway_santanna":
            kw = {
                "y": named.get("y"),
                "g": named.get("treat"),
                "t": named.get("time"),
                "i": named.get("id"),
                "covariates": named.get("covariates"),
            }
        elif name == "did_analysis" and named.get("id") is not None:
            # The did_analysis table adds the unit id that its staggered
            # path needs; a two-period call without one is the 2x2 design.
            table = "did_analysis"
    elif name == "did_2x2":
        if named.get("treat") is None or named.get("time") is None:
            return None
    elif name == "sbw":
        if named.get("y") is None:
            return None  # balancing weights without an outcome
    elif name == "dml":
        if kw.get("treat") is None and named.get("d") is not None:
            kw["treat"] = named["d"]
        if kw.get("covariates") is None and named.get("X") is not None:
            kw["covariates"] = named["X"]
    elif name in ("iv",):
        if not (named.get("formula") or named.get("instruments")):
            return None
    elif name in ("rd",):
        if named.get("y") is None or named.get("x") is None:
            return None
    return str(table), kw


def _run_preflight(
    name: str, fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Preflight for one call. Never raises."""
    named = _named_arguments(fn, args, kwargs)
    if named is None:
        return None
    data = named.get("data")
    if data is None:
        return None
    try:
        from .._frame_input import convert

        data = convert(data)
        if not isinstance(data, pd.DataFrame):
            return None
        call = _preflight_call(name, named, data)
        if call is None:
            return None
        table, kw = call
        from .preflight import preflight

        return preflight(data, table, **kw)
    except Exception as exc:  # the guard must not fail the user's call
        from ..workflow._degradation import record_degradation

        record_degradation(
            None,
            section="guard preflight",
            exc=exc,
            detail=f"sp.{name} ran without its preflight",
        )
        return None


def _run_audit(name: str, result: Any) -> Optional[Dict[str, Any]]:
    """Audit of a fitted result. Never raises."""
    try:
        from .audit import audit

        return audit(result)
    except Exception as exc:  # the guard must not fail the user's call
        from ..workflow._degradation import record_degradation

        record_degradation(
            None,
            section="guard audit",
            exc=exc,
            detail=f"the result of sp.{name} carries no audit",
        )
        return None


# --------------------------------------------------------------------------
# The wrapper
# --------------------------------------------------------------------------


def _emit(report: GuardReport) -> None:
    if _STATE["quiet"]:
        return
    lines = report.lines(brief=report.clean)
    try:
        sys.stderr.write("\n".join(lines) + "\n")
        sys.stderr.flush()
    except (OSError, ValueError, AttributeError):
        # stderr closed or replaced by an object without write(): the
        # report is still on result.guard.
        pass


def _refusal(name: str, pre: Dict[str, Any]) -> Exception:
    from ..exceptions import PreflightFailed

    failed = [c for c in pre.get("checks") or [] if c.get("status") == "failed"]
    reasons = "; ".join(f"{c.get('name')}: {c.get('message')}" for c in failed)
    return PreflightFailed(
        f"sp.{name} was not run: its preflight failed ({reasons}).",
        recovery_hint=(
            "Fix the failed checks (the full preflight is in "
            "e.diagnostics['preflight']), or switch the guard to "
            "sp.guard('warn') to fit anyway and read the warnings."
        ),
        diagnostics={"preflight": pre, "call": f"sp.{name}"},
        alternative_functions=["sp.preflight", "sp.recommend"],
    )


def _depth() -> int:
    return getattr(_LOCAL, "depth", 0)


def _wrap(
    name: str, fn: Callable[..., Any], module: str = "statspai", attr: str = ""
) -> Callable[..., Any]:
    @functools.wraps(fn)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        mode = _STATE["mode"]
        if mode == "off" or _depth() > 0:
            return fn(*args, **kwargs)
        pre = _run_preflight(name, fn, args, kwargs)
        report = GuardReport(call=f"sp.{name}", mode=mode, preflight=pre)
        if mode == "strict" and pre is not None and pre.get("verdict") == "FAIL":
            report.update(audit=None, action=None, outcome="refused")
            _emit(report)
            raise _refusal(name, pre)
        _LOCAL.depth = _depth() + 1
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            report.update(audit=None, action=None, outcome=type(exc).__name__)
            if pre is not None and pre.get("verdict") != "PASS":
                _emit(report)  # the preflight may say why the call failed
            raise
        finally:
            _LOCAL.depth = _depth() - 1
        audit = _run_audit(name, result)
        action = ((audit or {}).get("verdict") or {}).get("action")
        report.update(audit=audit, action=action, outcome="fitted")
        try:
            setattr(result, "guard", report)
        except (AttributeError, TypeError):
            # Results without an attribute dict (a tuple, a frozen object):
            # the printed lines are the only copy.
            pass
        _emit(report)
        return result

    setattr(guarded, _MARK, True)
    # pickle looks a function up as module.qualname: name the place where the
    # wrapper sits, or joblib and process pools cannot send sp.regress.
    guarded.__module__ = module
    guarded.__qualname__ = attr or name
    return guarded


# --------------------------------------------------------------------------
# Switching it on and off
# --------------------------------------------------------------------------


def _install() -> None:
    """Wrap the guarded estimators. Idempotent."""
    import statspai

    with _LOCK:
        if _STATE["installed"]:
            return
        namespace = statspai.__dict__
        for name in GUARDED:
            try:
                fn = getattr(statspai, name)
            except AttributeError:
                continue
            if callable(fn) and not getattr(fn, _MARK, False):
                namespace[name] = _wrap(name, fn)
                _ORIGINALS.append((namespace, name, fn, namespace[name]))
        for (module_name, attr), (name, _table) in _DISPATCHERS.items():
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue
            fn = module.__dict__.get(attr)
            if callable(fn) and not getattr(fn, _MARK, False):
                place = module.__dict__
                place[attr] = _wrap(name, fn, module_name, attr)
                _ORIGINALS.append((place, attr, fn, place[attr]))
        _STATE["installed"] = True


def _uninstall() -> None:
    """Put the estimators back, so that ``sp.bjs is sp.did_imputation`` again.

    A wrapper someone imported while the guard was on keeps working and
    passes straight through. A name that was rebound since is left alone.
    """
    with _LOCK:
        for place, attr, fn, wrapper in _ORIGINALS:
            if place.get(attr) is wrapper:
                place[attr] = fn
        _ORIGINALS.clear()
        _STATE["installed"] = False


class GuardSwitch:
    """Returned by :func:`guard`; a context manager that restores the
    previous mode on exit.

    Attributes
    ----------
    mode : str
        The mode now in force.
    previous : str
        The mode before the call.
    """

    def __init__(self, mode: str, previous: str, quiet: bool, prev_quiet: bool):
        self.mode = mode
        self.previous = previous
        self._quiet = quiet
        self._prev_quiet = prev_quiet

    def __enter__(self) -> "GuardSwitch":
        return self

    def __exit__(self, *exc: Any) -> None:
        _set(self.previous, self._prev_quiet)

    def __repr__(self) -> str:
        return f"GuardSwitch(mode={self.mode!r}, previous={self.previous!r})"


def _set(mode: str, quiet: bool) -> None:
    if mode != "off":
        _install()
    else:
        _uninstall()
    _STATE["mode"] = mode
    _STATE["quiet"] = quiet


def guard(mode: GuardMode = "warn", *, quiet: bool = False) -> GuardSwitch:
    """Run ``sp.preflight`` before every estimator call and audit the result.

    While the guard is on, each call of a guarded estimator (``sp.regress``,
    ``sp.feols``, ``sp.hdfe_ols``, ``sp.panel``, ``sp.did``, ``sp.did_2x2``,
    ``sp.did_analysis``, ``sp.callaway_santanna``, ``sp.sun_abraham``,
    ``sp.did_imputation``, ``sp.rdrobust``, ``sp.rd``, ``sp.ivreg``,
    ``sp.iv``, ``sp.ebalance``, ``sp.match``, ``sp.sbw``, ``sp.dml``,
    ``sp.synth``, ``sp.sdid``) first runs :func:`statspai.preflight` on the
    same data and arguments, then fits, then runs :func:`statspai.audit` on
    the result. Both land on the result as ``result.guard`` and are printed
    to standard error as lines starting with ``[statspai guard]``: one line
    when nothing needs attention, a short block otherwise. Estimates are
    never changed.

    Setting the environment variable ``STATSPAI_GUARD`` to ``warn`` or
    ``strict`` before ``import statspai`` switches the guard on for the
    whole process; the StatsPAI plugin for Claude Code does this for every
    command an agent runs.

    Parameters
    ----------
    mode : {"warn", "strict", "off"}, default "warn"
        ``"warn"`` fits whatever preflight says and reports it.
        ``"strict"`` refuses a call whose preflight verdict is ``FAIL``:
        it raises :class:`statspai.PreflightFailed` before the estimator
        runs. ``"off"`` switches the guard off.
    quiet : bool, default False
        Attach ``result.guard`` without printing.

    Returns
    -------
    GuardSwitch
        Holds ``mode`` and ``previous``; used as a context manager
        (``with sp.guard("strict"): ...``) it restores the previous mode on
        exit.

    Raises
    ------
    MethodIncompatibility
        ``mode`` is not one of the three values (a ``ValueError``).

    Notes
    -----
    Calls are seen through the ``statspai`` namespace (``sp.feols(...)``,
    or ``from statspai import feols`` after the guard is on). A function
    imported from a submodule is not seen. When one guarded estimator calls
    another, only the outer call is checked. Preflight and audit failures
    never fail the call: they are recorded as a
    ``WorkflowDegradedWarning`` and the fit is returned.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=200)})
    >>> df["y"] = 1.0 + 0.5 * df["x"] + rng.normal(size=200)
    >>> with sp.guard(quiet=True):
    ...     fit = sp.regress("y ~ x", data=df)
    >>> fit.guard["preflight"]["verdict"]
    'PASS'
    >>> try:
    ...     with sp.guard("strict", quiet=True):
    ...         sp.regress("y ~ x + z", data=df)
    ... except sp.PreflightFailed as e:
    ...     print(e.diagnostics["preflight"]["verdict"])
    FAIL
    """
    if mode not in _MODES:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"sp.guard: mode must be one of {_MODES}; got {mode!r}.",
            recovery_hint="Pass 'warn', 'strict' or 'off'.",
            diagnostics={"mode": mode},
        )
    previous = _STATE["mode"]
    prev_quiet = _STATE["quiet"]
    _set(mode, bool(quiet))
    return GuardSwitch(mode, previous, bool(quiet), prev_quiet)


def _install_from_env() -> None:
    """Switch the guard on from ``STATSPAI_GUARD`` (read at import)."""
    raw = os.environ.get(_ENV, "")
    mode = _ENV_VALUES.get(raw.strip().lower())
    if mode is None:
        from ..exceptions import StatsPAIWarning

        warnings.warn(
            f"{_ENV}={raw!r} is not one of warn, strict or off; the guard "
            "stays off.",
            StatsPAIWarning,
            stacklevel=3,
        )
        return
    if mode != "off":
        _set(mode, False)


__all__ = ["guard", "GuardReport", "GuardSwitch", "GUARDED"]
