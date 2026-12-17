"""Record direct library calls in a specification ledger.

The MCP server records the calls an agent makes through it. A script or
a notebook calls ``sp.feols(...)`` directly, and those calls leave no
line. :class:`LedgerRecording` closes that gap for the span in which it
is active.

How it works. While a recording is active, every public function of the
``statspai`` namespace (``sp.<name>``) is replaced by a thin wrapper that
calls the original and then, when the call was an estimation call,
appends one ``estimate`` record. On stop the originals are put back.
Nothing in this module runs, and no estimator code path changes, when
no recording is active.

What is and is not recorded.

* A call made as ``sp.<name>(...)``. A function bound earlier with
  ``from statspai import feols`` is the original and is not seen.
  Methods of result objects and classes are not seen either.
* One record per public call. When a recorded function calls another
  public function through the ``statspai`` namespace, the outer call is
  the record. If the outer call is not an estimation call, the inner
  ones are written instead, in the order they finished.
* A call that raises is recorded as failed and the exception is raised
  again unchanged.
* The input table is named by its shape only. A DataFrame in memory has
  no file to hash, so ``data.hash_status`` is ``not_hashed``.
* Arguments are written by value only when they are plain scalars,
  lists of names (up to 50), or lists of up to 10 other scalars (options
  such as quantiles or cut-offs). A longer list of numbers is data and
  is written as its type and length. Arrays, frames, callables and other
  objects are written as their type and shape, never their contents.

The patch is process-wide: calls from other threads are recorded while a
recording is active. One recording at a time.
"""

from __future__ import annotations

import functools
import inspect
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import _ledger
from ._ledger import LedgerError

_MAX_TEXT = 2000
_MAX_ITEMS = 50
#: A list with values other than text is written out only up to this
#: length. Longer ones (``sp.ttest([...])`` on raw numbers) are data.
_MAX_VALUES = 10

_ACTIVE: List["LedgerRecording"] = []
_ACTIVE_LOCK = threading.Lock()
_LOCAL = threading.local()


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------


def _is_table(value: Any) -> bool:
    shape = getattr(value, "shape", None)
    return (
        isinstance(shape, tuple)
        and len(shape) == 2
        and hasattr(value, "columns")
        and not isinstance(value, type)
    )


def _placeholder(value: Any) -> str:
    shape = getattr(value, "shape", None)
    name = type(value).__name__
    if isinstance(shape, tuple) and all(isinstance(n, int) for n in shape):
        return f"<{name} shape={shape}>"
    if callable(value):
        return f"<{name} {getattr(value, '__name__', '')}>".replace(" >", ">")
    return f"<{name}>"


def _safe(value: Any, depth: int = 0) -> Any:
    """``value`` as something that may be written: a plain scalar, a
    short list or dict of plain scalars, or a description of its type."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= _MAX_TEXT else value[:_MAX_TEXT] + "..."
    item = getattr(value, "item", None)
    if callable(item) and getattr(value, "shape", None) == ():
        try:
            return _safe(item(), depth + 1)
        except (TypeError, ValueError):
            return _placeholder(value)
    if (
        depth < 2
        and isinstance(value, (list, tuple))
        and len(value) <= _MAX_ITEMS
        and (len(value) <= _MAX_VALUES or all(isinstance(v, str) for v in value))
    ):
        return [_safe(v, depth + 1) for v in value]
    if depth < 2 and isinstance(value, dict) and len(value) <= _MAX_ITEMS:
        return {str(k): _safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, dict)):
        return f"<{type(value).__name__} len={len(value)}>"
    return _placeholder(value)


def _arguments(
    fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Tuple[Dict[str, Any], Optional[Tuple[int, int]]]:
    """Named, writable arguments of the call, and the shape of its table."""
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        named: Dict[str, Any] = {}
        for key, value in bound.arguments.items():
            kind = bound.signature.parameters[key].kind
            if kind is inspect.Parameter.VAR_KEYWORD:
                named.update(value)
            elif kind is inspect.Parameter.VAR_POSITIONAL:
                named.update({f"{key}{i}": v for i, v in enumerate(value)})
            else:
                named[key] = value
    except (TypeError, ValueError):
        named = {f"arg{i}": v for i, v in enumerate(args)}
        named.update(kwargs)
    shape: Optional[Tuple[int, int]] = None
    out: Dict[str, Any] = {}
    for key, value in named.items():
        if _is_table(value):
            if shape is None:
                shape = (int(value.shape[0]), int(value.shape[1]))
            continue
        out[str(key)] = _safe(value)
    return out, shape


# --------------------------------------------------------------------------
# One record
# --------------------------------------------------------------------------


def _error_kind(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    return code if isinstance(code, str) and code else "exception"


def _record(
    recording: "LedgerRecording",
    name: str,
    fn: Callable[..., Any],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    result: Any,
    exc: Optional[BaseException],
    duration_ms: float,
) -> Optional[Dict[str, Any]]:
    """The record of this call, or ``None`` when it is not an estimation
    call."""
    payload: Optional[Dict[str, Any]] = None
    if exc is not None:
        payload = {
            "error": f"{type(exc).__name__}: {exc}",
            "error_kind": _error_kind(exc),
        }
    if not _ledger.is_estimation_call(name, payload, result):
        return None
    arguments, shape = _arguments(fn, args, kwargs)
    if payload is None:
        from .tools._helpers import _default_serializer

        payload = _default_serializer(result, detail="standard")
        if not isinstance(payload, dict):
            payload = {}
        payload.pop("replay", None)
    record = _ledger.record_from_call(
        name,
        arguments,
        payload,
        recording.data_provenance,
        result_obj=result,
        data_shape=shape,
        duration_ms=duration_ms,
    )
    record["actor"] = dict(recording.actor)
    record["engine"].pop("adapter", None)
    restriction = recording.restriction
    if restriction is not None:
        record["sample"]["restrictions"] = list(restriction[1])
        if "spec" in record:
            record["spec"]["sample"] = restriction[0]
            record["spec_key"] = _ledger.spec_key(record["spec"])
    if shape is not None and recording.data_provenance is None:
        record["data"]["note"] = "a table in memory, not hashed"
    ext = record["ext"]["statspai"]
    ext.pop("tool", None)
    ext["entry"] = "library"
    if recording.step is not None:
        ext["step"] = recording.step
    alternatives = getattr(result, "_ledger_alternatives", None)
    if isinstance(alternatives, list) and alternatives:
        # Estimates this one call also made and reports beside its headline.
        ext["alternatives"] = alternatives[:_MAX_ITEMS]
    return record


def _settle(
    recording: "LedgerRecording",
    name: str,
    fn: Callable[..., Any],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    result: Any,
    exc: Optional[BaseException],
    started: float,
    pending: List[Dict[str, Any]],
    stack: List[List[Dict[str, Any]]],
) -> None:
    """Decide what this call leaves behind. Never raises."""
    try:
        own = _record(
            recording,
            name,
            fn,
            args,
            kwargs,
            result,
            exc,
            (time.monotonic() - started) * 1000.0,
        )
        out = [own] if own is not None else pending
        if stack:
            stack[-1].extend(out)
            return
        from ._ledger_file import link

        for record in out:
            written = _ledger.append(
                recording.path, record, fill=link(recording.path, recording.reason)
            )
            recording.n_written += 1
            recording.last = written
    except Exception as err:  # recording must never fail the user's call
        from ..workflow._degradation import record_degradation

        recording.n_failed += 1
        record_degradation(
            None,
            section="specification ledger",
            exc=err,
            detail=(
                f"sp.{name} was not recorded in "
                f"{os.path.basename(recording.path)}; its result is unaffected"
            ),
        )


def _wrappable(name: str, obj: Any) -> bool:
    return (
        inspect.isfunction(obj)
        and not name.startswith(("_", "ledger_"))
        and not getattr(obj, "_statspai_ledger_wrapper", False)
    )


# --------------------------------------------------------------------------
# The recording
# --------------------------------------------------------------------------


class LedgerRecording:
    """An active or startable recording. Returned by ``sp.ledger_record``.

    Use it as a context manager, or call :meth:`start` and :meth:`stop`.

    Attributes
    ----------
    path : str
        The ledger file.
    actor : dict
        The ``actor`` block written on each record.
    n_written : int
        Records appended so far.
    n_failed : int
        Calls whose record could not be written. Each one also raised a
        ``WorkflowDegradedWarning``.
    """

    def __init__(
        self,
        path: str,
        actor: Optional[Dict[str, Any]] = None,
        reason: Optional[str] = None,
    ) -> None:
        self.path = path
        self.reason = reason
        #: Set by ``sp.run_protocol``, which read the table from a file it
        #: hashed and knows the step and the rows each call used.
        self.data_provenance: Optional[Dict[str, Any]] = None
        self.restriction: Optional[Tuple[str, List[str]]] = None
        self.step: Optional[str] = None
        self.last: Optional[Dict[str, Any]] = None
        if actor is None:
            actor = {"type": "script", "id": "script"}
        if not isinstance(actor, dict) or actor.get("type") not in (
            "human",
            "agent",
            "script",
        ):
            raise LedgerError(
                "actor must be a dict whose 'type' is 'human', 'agent' or 'script'"
            )
        self.actor: Dict[str, Any] = {"session": _ledger._SESSION, **actor}
        self.n_written = 0
        self.n_failed = 0
        self._originals: Dict[str, Any] = {}
        self._getattr: Any = None
        self._namespace: Optional[Dict[str, Any]] = None

    @property
    def active(self) -> bool:
        return self._namespace is not None

    def _wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        recording = self

        @functools.wraps(fn)
        def recorded(*args: Any, **kwargs: Any) -> Any:
            stack = getattr(_LOCAL, "stack", None)
            if stack is None:
                stack = _LOCAL.stack = []
            pending: List[Dict[str, Any]] = []
            stack.append(pending)
            started = time.monotonic()
            try:
                try:
                    result = fn(*args, **kwargs)
                finally:
                    # Off the stack before _settle, which files the record
                    # under the caller; KeyboardInterrupt etc. are not
                    # recorded.
                    stack.pop()
            except Exception as exc:  # recorded, then re-raised unchanged
                _settle(
                    recording,
                    name,
                    fn,
                    args,
                    kwargs,
                    None,
                    exc,
                    started,
                    pending,
                    stack,
                )
                raise
            _settle(
                recording, name, fn, args, kwargs, result, None, started, pending, stack
            )
            return result

        recorded._statspai_ledger_wrapper = True  # type: ignore[attr-defined]
        return recorded

    def _lazy(self, name: str) -> Any:
        """Stand-in for the package ``__getattr__`` while recording."""
        obj = self._getattr(name)
        namespace = self._namespace
        if namespace is not None and _wrappable(name, obj):
            wrapped = self._wrap(name, obj)
            self._originals[name] = obj
            namespace[name] = wrapped
            return wrapped
        return obj

    def start(self) -> "LedgerRecording":
        """Begin recording. Raises if a recording is already active."""
        import statspai

        with _ACTIVE_LOCK:
            if _ACTIVE:
                raise LedgerError(
                    "a ledger recording is already active "
                    f"({os.path.basename(_ACTIVE[0].path)}); stop it first"
                )
            namespace = statspai.__dict__
            for name in list(getattr(statspai, "__all__", ())):
                obj = namespace.get(name)
                if obj is not None and _wrappable(name, obj):
                    self._originals[name] = obj
                    namespace[name] = self._wrap(name, obj)
            self._getattr = namespace.get("__getattr__")
            if callable(self._getattr):
                namespace["__getattr__"] = self._lazy
            self._namespace = namespace
            _ACTIVE.append(self)
        return self

    def stop(self) -> None:
        """Stop recording and put the original functions back."""
        with _ACTIVE_LOCK:
            namespace = self._namespace
            if namespace is None:
                return
            for name, original in self._originals.items():
                current = namespace.get(name)
                if getattr(current, "_statspai_ledger_wrapper", False):
                    namespace[name] = original
            if callable(self._getattr):
                namespace["__getattr__"] = self._getattr
            self._originals = {}
            self._getattr = None
            self._namespace = None
            if self in _ACTIVE:
                _ACTIVE.remove(self)

    def __enter__(self) -> "LedgerRecording":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def __repr__(self) -> str:
        state = "active" if self.active else "stopped"
        return (
            f"LedgerRecording({os.path.basename(self.path)!r}, {state}, "
            f"written={self.n_written}, failed={self.n_failed})"
        )
