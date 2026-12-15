"""Methods that people read as attributes: ``result.residuals`` and friends.

On :class:`statspai.core.results.EconometricResults`, ``residuals``,
``fitted_values`` and ``vcov`` are methods (they take arguments such as
``as_series=``), while statsmodels and several StatsPAI time-series
results hold the same things as attributes. Read without the call, a
bound method used to travel on until something far away failed:
``np.asarray(fit.vcov)`` was a 0-d object array, ``df['e'] = fit.residuals``
stored the method in every row and the next regression said the outcome
"holds text".

:class:`array_method` keeps the method exactly as it was when called, and
makes the uncalled object refuse to be used as data (converted to an
array, iterated, indexed, measured, or used in arithmetic) with a message
that names the call.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

import numpy as np


class _BoundArrayMethod:
    """A bound method that refuses to stand in for the data it returns."""

    __slots__ = ("__func__", "__self__", "_name", "_hint", "__dict__")

    def __init__(self, func: Callable[..., Any], obj: Any, name: str, hint: str):
        self.__func__ = func
        self.__self__ = obj
        self._name = name
        self._hint = hint
        functools.update_wrapper(self, func)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.__func__(self.__self__, *args, **kwargs)

    @property
    def __signature__(self) -> inspect.Signature:
        sig = inspect.signature(self.__func__)
        return sig.replace(parameters=list(sig.parameters.values())[1:])

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        owner = type(self.__self__).__name__
        raise TypeError(
            f"{owner}.{self._name} is a method, not data: call it, "
            f"result.{self._name}(){self._hint}."
        )

    def __getattr__(self, attr: str) -> Any:
        # Only reached for a name the method does not have: ``.mean()``,
        # ``.values``. AttributeError keeps hasattr() and duck typing as is.
        if attr.startswith("_"):
            raise AttributeError(attr)
        owner = type(self.__self__).__name__
        raise AttributeError(
            f"{owner}.{self._name} is a method and has no attribute {attr!r}: "
            f"call it first, result.{self._name}().{attr}{self._hint}."
        )

    # used as data: an array, a sequence, or a number
    __array__ = _refuse
    __iter__ = _refuse
    __len__ = _refuse
    __getitem__ = _refuse
    __add__ = __radd__ = __sub__ = __rsub__ = _refuse
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _refuse
    __pow__ = __rpow__ = __matmul__ = __rmatmul__ = _refuse
    __neg__ = __abs__ = __float__ = _refuse

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, _BoundArrayMethod)
            and other.__func__ is self.__func__
            and other.__self__ is self.__self__
        )

    def __hash__(self) -> int:
        return hash((self.__func__, id(self.__self__)))

    def __repr__(self) -> str:
        owner = type(self.__self__).__name__
        return f"<bound method {owner}.{self._name} of {owner} object>"


class array_method:
    """Decorator: a method whose uncalled form refuses to act as data.

    Calling is unchanged. On the class the plain function is returned, so
    introspection and subclass overrides see an ordinary method; an
    instance attribute of the same name still wins (non-data descriptor).

    Parameters
    ----------
    hint : str, optional
        Appended to the message, e.g. ``" (as_series=True for a Series)"``.
    """

    def __init__(self, func: Optional[Callable[..., Any]] = None, *, hint: str = ""):
        self._hint = hint
        self.func: Optional[Callable[..., Any]] = None
        self.name = ""
        if func is not None:
            self._wrap(func)

    def _wrap(self, func: Callable[..., Any]) -> "array_method":
        self.func = func
        self.name = func.__name__
        functools.update_wrapper(self, func)  # type: ignore[arg-type]
        return self

    def __call__(self, func: Callable[..., Any]) -> "array_method":
        # used as @array_method(hint=...)
        return self._wrap(func)

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, obj: Any, objtype: Optional[type] = None) -> Any:
        if obj is None:
            return self.func
        assert self.func is not None
        return _BoundArrayMethod(self.func, obj, self.name, self._hint)


class CallableArray(np.ndarray):
    """An array that may also be called: ``fit.residuals`` is ``fit.residuals()``.

    For results whose ``residuals`` has always been an array
    (``sp.rlasso``), so that the spelling of :class:`EconometricResults`
    works there too, ``as_series=`` included. Arithmetic gives plain arrays.
    """

    _labels: Any = None

    @classmethod
    def wrap(cls, values: Any, labels: Any = None) -> "CallableArray":
        out: CallableArray = np.asarray(values, dtype=float).view(cls)
        out._labels = labels
        return out

    def __array_wrap__(self, out: Any, context: Any = None, *args: Any) -> Any:
        # ufunc and reduction results: the base array, scalars as scalars
        plain = np.asarray(out)
        return plain if plain.ndim else plain[()]

    def __call__(self, as_series: bool = False) -> Any:
        plain = np.asarray(self)
        if not as_series:
            return plain
        from ._fitted_series import sample_series

        # a slice or copy of the array has no labels and is refused
        return sample_series(plain, self._labels, "residuals", "residuals()")

    def __deepcopy__(self, memo: Any) -> "CallableArray":
        return CallableArray.wrap(np.array(self), self._labels)

    def __reduce__(self) -> Any:
        return (CallableArray.wrap, (np.asarray(self), self._labels))


__all__ = ["CallableArray", "array_method"]
