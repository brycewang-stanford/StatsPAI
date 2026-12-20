"""Hand tables back as polars when the user asks for it.

StatsPAI computes with pandas. :mod:`statspai._frame_input` lets every
``sp.*`` function take a polars frame; this module covers the other
direction. After ``sp.set_frame_output("polars")`` the tables a user's own
code receives are polars ``DataFrame`` objects:

* a ``pandas.DataFrame`` returned by a public ``sp.*`` function, also when
  it is a value of a returned ``dict`` or an item of a returned ``list`` /
  ``tuple`` (``sp.itcv(fit, "x")["impacts"]``);
* the ``tidy()`` and ``glance()`` tables of result objects;
* ``result.matched_data`` of the matching estimators.

The conversion happens at the boundary only. When StatsPAI itself calls
one of these (``regtable`` reads ``tidy()``, ``pstest`` reads
``matched_data``) it still gets pandas, so nothing inside the package has
to handle two frame types. "Itself" means code in a file of the installed
package; a notebook, a script, a test or a doctest is the user's code.

A pandas index that carries information (a name, labels that are not row
numbers, several levels) becomes a column, since polars has no index: the
control names of ``sp.itcv(...)["impacts"]`` arrive as a ``control``
column. An unnamed integer index is the row number and is dropped.

The default is ``"pandas"``, the behaviour of every earlier release. In
that mode the functions here return their argument unchanged after one
comparison, and polars is never imported.
"""

from __future__ import annotations

import functools
import os
import sys
from contextvars import ContextVar
from types import TracebackType
from typing import Any, Callable, Literal, Optional, Type, TypeVar, cast

import pandas as pd

__all__ = [
    "set_frame_output",
    "get_frame_output",
    "at_boundary",
    "boundary_method",
    "wrap_table_methods",
    "BoundaryFrame",
    "shim_out",
]

FrameOutput = Literal["pandas", "polars"]
_KINDS = ("pandas", "polars")

#: The process-wide choice made by ``sp.set_frame_output(...)``.
_GLOBAL: str = "pandas"
#: A ``with sp.set_frame_output(...)`` block overrides it for its own
#: thread or task only.
_SCOPED: ContextVar[Optional[str]] = ContextVar("statspai_frame_output", default=None)

#: Code in a file under this directory is StatsPAI calling itself.
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

F = TypeVar("F", bound=Callable[..., Any])


def _current_output() -> str:
    # The public getter itself goes through shim_out, so the shim needs
    # an unwrapped way to read the same setting.
    return _SCOPED.get() or _GLOBAL


def get_frame_output() -> FrameOutput:
    """The DataFrame type StatsPAI hands back to user code right now.

    ``'pandas'`` (the default) or ``'polars'``; see
    :func:`set_frame_output`.

    Returns
    -------
    str
        ``'pandas'`` or ``'polars'``.

    Examples
    --------
    >>> import statspai as sp
    >>> sp.get_frame_output()
    'pandas'
    """
    return cast(FrameOutput, _current_output())


class _FrameOutputSetting:
    """What :func:`set_frame_output` returns: already applied, and a context
    manager that makes the choice local to its block."""

    kind: str
    previous: str

    def __init__(self, kind: FrameOutput) -> None:
        global _GLOBAL
        self.kind = kind
        self.previous = _current_output()
        self._changed_global = _SCOPED.get() is None
        self._token: Any = None
        if self._changed_global:
            _GLOBAL = kind
        else:
            # Inside a block even a bare setter is local. Keep the token
            # from this first change so a nested block restores its parent.
            self._token = _SCOPED.set(kind)

    def __enter__(self) -> "_FrameOutputSetting":
        # Undo the setter's session-wide change once. Each block carries
        # its own setting in the current thread / task.
        global _GLOBAL
        if self._changed_global:
            _GLOBAL = self.previous
            self._changed_global = False
        if self._token is None:
            self._token = _SCOPED.set(self.kind)
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        _SCOPED.reset(self._token)
        self._token = None

    def __repr__(self) -> str:
        return f"<frame output {self.kind!r}>"


def set_frame_output(kind: FrameOutput) -> _FrameOutputSetting:
    """Choose the DataFrame type StatsPAI hands back: pandas or polars.

    StatsPAI accepts polars input everywhere but builds its tables with
    pandas. ``sp.set_frame_output("polars")`` makes the tables your own code
    receives polars ``DataFrame`` objects: tables returned by ``sp.*``
    functions (also inside a returned ``dict``, ``list`` or ``tuple``), the
    ``tidy()`` and ``glance()`` tables of results, and ``matched_data``
    after matching. Other attributes of a result (``params``, ``vcov()``,
    ``model_info``) stay pandas, and so does everything StatsPAI passes to
    itself.

    A pandas index that carries information becomes a column, since polars
    has no index: a named index keeps its name (``control`` in
    ``sp.itcv(fit, "x")["impacts"]``), an unnamed one of labels is called
    ``index``. An unnamed integer index is the row number and is dropped.

    Parameters
    ----------
    kind : {'pandas', 'polars'}
        ``'pandas'`` is the default and the behaviour of earlier releases.

    Returns
    -------
    context manager
        The choice takes effect at the call and stays for the session.
        Used in a ``with`` block it applies to that block only (and to its
        own thread or task), and the previous choice returns at the end.

    Raises
    ------
    MethodIncompatibility
        For a kind other than ``'pandas'`` or ``'polars'``.
    ImportError
        For ``'polars'`` when polars (with pyarrow) is not installed, so
        that the choice fails at once rather than at the first table.

    See Also
    --------
    get_frame_output : the current choice.

    Notes
    -----
    A table that polars cannot hold (a column of mixed Python objects)
    raises ``MethodIncompatibility`` naming the call, rather than coming
    back as pandas unannounced.

    Examples
    --------
    >>> import polars as pl
    >>> import statspai as sp
    >>> df = pl.DataFrame({"y": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
    ...                    "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    >>> fit = sp.regress("y ~ x", data=df)
    >>> type(fit.tidy()).__module__.split(".")[0]
    'pandas'
    >>> with sp.set_frame_output("polars"):
    ...     table = fit.tidy()
    >>> type(table).__module__.split(".")[0]
    'polars'
    >>> table.get_column("term").to_list()
    ['Intercept', 'x']
    >>> sp.get_frame_output()
    'pandas'
    """
    if kind not in _KINDS:
        from .exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"set_frame_output: {kind!r} is not a frame type; use "
            "'pandas' or 'polars'.",
            recovery_hint="sp.set_frame_output('polars') or "
            "sp.set_frame_output('pandas').",
            diagnostics={"given": repr(kind), "known": list(_KINDS)},
        )
    if kind == "polars":
        try:
            import polars  # noqa: F401
            import pyarrow  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "sp.set_frame_output('polars') needs polars and pyarrow: "
                "pip install polars pyarrow"
            ) from exc
    return _FrameOutputSetting(kind)


def _called_from_user(depth: int) -> bool:
    """Whether the frame ``depth`` levels above the caller of this function
    belongs to code outside the installed package."""
    try:
        frame: Any = sys._getframe(depth + 1)
    except ValueError:  # pragma: no cover - stack shallower than expected
        return True
    filename = os.path.abspath(frame.f_code.co_filename)
    return not filename.startswith(_PACKAGE_DIR)


def _as_polars(frame: pd.DataFrame, where: str) -> Any:
    import polars as pl

    out = frame
    index = out.index
    informative = (
        isinstance(index, pd.MultiIndex)
        or any(name is not None for name in index.names)
        or not pd.api.types.is_integer_dtype(index.dtype)
    )
    if informative:
        out = out.reset_index()
    elif not isinstance(index, pd.RangeIndex):
        out = out.reset_index(drop=True)
    if not all(isinstance(c, str) for c in out.columns):
        out = out.copy(deep=False)
        out.columns = [str(c) for c in out.columns]
    try:
        # Polars orders NaN above finite numbers. Use null for missing
        # values so e.g. _weight > 0 excludes unmatched controls.
        return pl.from_pandas(out, nan_to_null=True)
    except (TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        # pyarrow's ArrowInvalid / ArrowTypeError subclass ValueError /
        # TypeError; polars raises its own PolarsError subclasses.
        from .exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"{where}: this table cannot be converted to polars "
            f"({type(exc).__name__}: {exc}).",
            recovery_hint="Wrap the call in sp.set_frame_output('pandas') "
            "for this table, or convert the columns yourself.",
            diagnostics={"columns": [str(c) for c in frame.columns]},
        ) from exc


def _convert(value: Any, where: str) -> Any:
    # Exact container types only: a result class that subclasses dict or
    # tuple (RITestResult, EquivalenceResult) is a result, not a bundle.
    if isinstance(value, pd.DataFrame):
        return _as_polars(value, where)
    kind = type(value)
    if kind is dict:
        if not any(isinstance(v, pd.DataFrame) for v in value.values()):
            return value
        return {
            k: (_as_polars(v, f"{where}[{k!r}]") if isinstance(v, pd.DataFrame) else v)
            for k, v in value.items()
        }
    if kind is list or kind is tuple:
        if not any(isinstance(v, pd.DataFrame) for v in value):
            return value
        items = [
            _as_polars(v, f"{where}[{i}]") if isinstance(v, pd.DataFrame) else v
            for i, v in enumerate(value)
        ]
        return items if kind is list else tuple(items)
    return value


def at_boundary(value: Any, depth: int = 1, where: str = "result") -> Any:
    """``value`` with its tables as polars when user code is receiving it.

    ``depth`` counts frames above the caller of this function: 1 is the
    caller's caller, the code that is about to receive ``value``. Returns
    ``value`` itself in pandas mode and for calls from inside the package.
    """
    if _current_output() == "pandas":
        return value
    if not _called_from_user(depth + 1):
        return value
    return _convert(value, where)


def boundary_method(fn: F) -> F:
    """Decorator for result methods that return a table (``tidy``,
    ``glance``): polars for user code in polars mode."""
    if getattr(fn, "__statspai_frame_output__", False):
        return fn

    @functools.wraps(fn)
    def table_out(*args: Any, **kwargs: Any) -> Any:
        out = fn(*args, **kwargs)
        if _GLOBAL == "pandas" and _SCOPED.get() is None:
            return out
        return at_boundary(out, depth=1, where=f"{fn.__qualname__}()")

    table_out.__statspai_frame_output__ = True  # type: ignore[attr-defined]
    return table_out  # type: ignore[return-value]


def wrap_table_methods(cls: type) -> None:
    """Apply :func:`boundary_method` to ``tidy`` / ``glance`` defined on
    ``cls`` itself (called from ``__init_subclass__`` of the result bases)."""
    for name in ("tidy", "glance"):
        method = cls.__dict__.get(name)
        if callable(method) and not isinstance(method, (staticmethod, classmethod)):
            setattr(cls, name, boundary_method(method))


class BoundaryFrame:
    """Data descriptor for a table stored on a result instance
    (``matched_data``): pandas inside the package, polars for user code in
    polars mode. The value lives in the instance ``__dict__`` under the
    same name, so pickles from earlier releases still load."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, obj: Any, owner: Optional[type] = None) -> Any:
        if obj is None:
            return self
        try:
            value = obj.__dict__[self.name]
        except KeyError:
            raise AttributeError(
                f"{type(obj).__name__!r} object has no attribute {self.name!r}"
            ) from None
        if _GLOBAL == "pandas" and _SCOPED.get() is None:
            return value
        return at_boundary(value, depth=1, where=f".{self.name}")

    def __set__(self, obj: Any, value: Any) -> None:
        obj.__dict__[self.name] = value

    def __delete__(self, obj: Any) -> None:
        try:
            del obj.__dict__[self.name]
        except KeyError:
            raise AttributeError(self.name) from None


def shim_out(value: Any, fn: Callable[..., Any]) -> Any:
    """Return step of the ``sp.*`` frame-input shim (:mod:`._frame_input`).

    Frames: this function, the shim, then the caller of ``sp.<fn>``.
    """
    if _current_output() == "pandas":
        return value
    if not _called_from_user(2):
        return value
    return _convert(value, f"sp.{getattr(fn, '__name__', 'function')}()")
