"""Special functions that accept a complex-step argument.

The likelihoods of the mixture, extended-regression and latent-variable
models are differentiated by the complex step: with ``f`` real analytic,
``Im f(x + ih) / h`` is ``f'(x)`` to rounding for ``h = 1e-30``. numpy's
elementary functions accept complex input, but ``scipy.special`` has no
complex version of several distribution functions, and others lose the
relative accuracy of a 1e-30 imaginary part. Each function here evaluates
the real function at the real part and carries the imaginary part with the
known derivative,

    f(x + i d) = f(x) + i d f'(x),

which is what a first-order complex step needs and nothing more: do not use
them with imaginary parts that are not infinitesimal.
"""

from __future__ import annotations

from typing import Any, Callable, cast

import numpy as np
from scipy import special

_LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _lift(
    f: Callable[[np.ndarray], np.ndarray], df: Callable[[np.ndarray], np.ndarray]
) -> Callable[[Any], np.ndarray]:
    def g(z: Any) -> np.ndarray:
        if not np.iscomplexobj(z):
            return cast(np.ndarray, f(np.asarray(z, dtype=float)))
        x = np.real(z)
        return cast(np.ndarray, f(x) + 1j * np.imag(z) * df(x))

    return g


def _pdf(x: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, np.exp(-0.5 * x * x - _LOG_SQRT_2PI))


def _mills(x: np.ndarray) -> np.ndarray:
    """``phi(x) / Phi(x)``, finite in the lower tail."""
    return cast(np.ndarray, np.exp(-0.5 * x * x - _LOG_SQRT_2PI - special.log_ndtr(x)))


def _log1mexp(x: np.ndarray) -> np.ndarray:
    """``log(1 - exp(-x))`` for ``x > 0``."""
    with np.errstate(divide="ignore"):
        return np.where(x > 0.693, np.log1p(-np.exp(-x)), np.log(-np.expm1(-x)))


def _expit_d(x: np.ndarray) -> np.ndarray:
    p = special.expit(x)
    return cast(np.ndarray, p * special.expit(-x))


def trigamma(x: np.ndarray) -> np.ndarray:
    """``polygamma(1, x)`` for ``x > 0``, to 1e-14 relative: eight steps of
    the recurrence and the asymptotic series. scipy goes through the Hurwitz
    zeta function and takes about ten times as long."""
    head = np.zeros_like(x)
    z = np.array(x, dtype=float, copy=True)
    for _ in range(8):
        head += 1.0 / (z * z)
        z += 1.0
    u = 1.0 / (z * z)
    tail = u * (
        1.0 / 6.0
        - u
        * (
            1.0 / 30.0
            - u
            * (
                1.0 / 42.0
                - u
                * (
                    1.0 / 30.0
                    - u * (5.0 / 66.0 - u * (691.0 / 2730.0 - u * (7.0 / 6.0)))
                )
            )
        )
    )
    return cast(np.ndarray, head + (1.0 + 0.5 / z + tail) / z)


norm_pdf = _lift(_pdf, lambda x: -x * _pdf(x))
norm_cdf = _lift(special.ndtr, _pdf)
norm_logcdf = _lift(special.log_ndtr, _mills)
#: ``phi(x) / Phi(x)``; its derivative is ``-m (x + m)``.
norm_mills = _lift(_mills, lambda x: -_mills(x) * (x + _mills(x)))
gammaln = _lift(special.gammaln, special.digamma)
digamma = _lift(special.digamma, trigamma)
expit = _lift(special.expit, _expit_d)
softplus = _lift(lambda x: np.logaddexp(0.0, x), special.expit)
#: ``log(1 - exp(-x))`` for ``x > 0``.
log1mexp = _lift(_log1mexp, lambda x: 1.0 / np.expm1(x))
