"""
Conditional moment tests for probit, tobit and duration fits.

Both models are consistent only if the latent error is normal and
homoskedastic, and neither leaves a residual to look at: the probit
error is never observed, the tobit error only above the limit. The
tests of Newey (1985) and Tauchen (1985) replace every power of the
unobserved error by its expectation given what is observed and ask
whether the resulting sample moments are zero.

With ``M`` the ``(n, J)`` moment contributions, ``G`` the scores, ``H``
the Hessian and ``W = d m / d theta'``, the statistic is

    m' [(M - G H^{-1} W')' (M - G H^{-1} W')]^{-1} m  ~  chi2(J)

(Skeels and Vella 1999, eq. 2.13). ``opg=True`` replaces ``H`` and ``W``
by their outer-product estimates, which turns the statistic into the
explained sum of squares of a regression of ones on ``[G, M]``; that
version is easy to compute by hand and over-rejects in small samples.

For a duration model the tested object is the generalised residual
``e = -log S(t | x)``, a unit exponential variable at the true model and
censored where the duration is: ``E e^k = k!``, and for a censored row
``E(e^k | e > c) = sum_j (k! / j!) c^j``. The RESET test uses the score
with respect to the index, times powers of the fitted index; it is the
(robust) score test of adding those powers as regressors, and is defined
for all three models.

References
----------
[@newey1985maximum], [@tauchen1985diagnostic], [@pagan1989diagnostic],
[@skeels1999monte]
"""

from functools import partial
from math import factorial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import special

from .._deferred import stats
from ..exceptions import MethodIncompatibility

__all__ = ["cmtest"]

_TESTS = ("normality", "heterosc", "skewness", "kurtosis", "reset")
_DURATION_TESTS = ("exponential", "reset")
_ALIASES = {
    "heteroskedasticity": "heterosc",
    "heteroscedasticity": "heterosc",
    "het": "heterosc",
    "unit_exponential": "exponential",
    "unit-exponential": "exponential",
}
_LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))

ObsFn = Callable[[np.ndarray], np.ndarray]


def _log_phi(z: np.ndarray) -> np.ndarray:
    return np.asarray(-_LOG_SQRT_2PI - 0.5 * z * z)


def _probit_pieces(
    y: np.ndarray, X: np.ndarray, test: str
) -> Tuple[ObsFn, ObsFn, List[str]]:
    q = 2.0 * y - 1.0

    def obs(t: np.ndarray) -> np.ndarray:
        return np.asarray(special.log_ndtr(q * (X @ t)))

    def psi(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xb = X @ t
        return xb, q * np.exp(_log_phi(xb) - special.log_ndtr(q * xb))

    # E(eps^k | y, x) = (k - 1) E(eps^(k-2) | .) + (-xb)^(k-1) psi, so the
    # k-th moment condition is xb^(k-1) psi up to terms that vanish.
    def mom(t: np.ndarray) -> np.ndarray:
        xb, g = psi(t)
        if test == "heterosc":
            return np.asarray((xb * g)[:, None] * X[:, 1:])
        cols = {"skewness": [xb**2 * g], "kurtosis": [xb**3 * g]}.get(
            test, [xb**2 * g, xb**3 * g]
        )
        return np.column_stack(cols)

    return obs, mom, []


def _tobit_pieces(
    y: np.ndarray,
    X: np.ndarray,
    ll: Optional[float],
    ul: Optional[float],
    test: str,
) -> Tuple[ObsFn, ObsFn, List[str]]:
    k = X.shape[1]
    lo = y <= ll if ll is not None else np.zeros(len(y), dtype=bool)
    hi = y >= ul if ul is not None else np.zeros(len(y), dtype=bool)
    mid = ~lo & ~hi

    def obs(t: np.ndarray) -> np.ndarray:
        xb = X @ t[:k]
        s = np.exp(t[k])
        out = np.zeros(len(y), dtype=np.result_type(t, float))
        out[mid] = _log_phi((y[mid] - xb[mid]) / s) - t[k]
        if lo.any():
            out[lo] = special.log_ndtr((ll - xb[lo]) / s)
        if hi.any():
            out[hi] = special.log_ndtr((xb[hi] - ul) / s)
        return out

    def eps_moment(t: np.ndarray, order: int) -> Tuple[np.ndarray, Any]:
        """E(eps^order | observed): the power itself when uncensored, the
        truncated-normal moment (by recursion) when censored."""
        xb = X @ t[:k]
        s = np.exp(t[k])
        dtype = np.result_type(t, float)
        out = np.zeros(len(y), dtype=dtype)
        out[mid] = (y[mid] - xb[mid]) ** order
        for mask, limit, sign in ((lo, ll, -1.0), (hi, ul, 1.0)):
            if not mask.any():
                continue
            # eps <= a (left limit) or eps >= a (right limit), a = limit - xb.
            a = limit - xb[mask]
            ratio = np.exp(_log_phi(a / s) - special.log_ndtr(-sign * a / s))
            m_prev = np.ones(int(mask.sum()), dtype=dtype)
            m_cur = sign * s * ratio
            for j in range(2, order + 1):
                m_prev, m_cur = (
                    m_cur,
                    (j - 1) * s * s * m_prev + sign * s * a ** (j - 1) * ratio,
                )
            out[mask] = m_cur if order >= 1 else m_prev
        return out, s

    def mom(t: np.ndarray) -> np.ndarray:
        if test == "heterosc":
            m2, s = eps_moment(t, 2)
            return np.asarray((m2 - s * s)[:, None] * X[:, 1:])
        cols = []
        if test in ("normality", "skewness"):
            cols.append(eps_moment(t, 3)[0])
        if test in ("normality", "kurtosis"):
            m4, s = eps_moment(t, 4)
            cols.append(m4 - 3.0 * s**4)
        return np.column_stack(cols)

    return obs, mom, []


def _exponential_moments(fit: Any, powers: Sequence[int]) -> ObsFn:
    """``E(e^k | observed) - k!`` of the generalised residual."""

    def mom(t: np.ndarray) -> np.ndarray:
        e = fit.cumulated_hazard(t)
        cols = []
        for k in powers:
            tail = sum(factorial(k) / factorial(j) * e**j for j in range(k + 1))
            cols.append(np.where(fit.events, e**k, tail) - factorial(k))
        return np.column_stack(cols)

    return mom


def _reset_pieces(
    d: Dict[str, Any], powers: Sequence[int]
) -> Tuple[ObsFn, np.ndarray, int]:
    """Log likelihood with the powers of the fitted index added to the
    regressors, its parameter vector at the fit (zero for the powers) and
    the position of the added coefficients."""
    if d["model"] == "duration":
        X, theta = d["fit"].X, np.asarray(d["fit"].theta, dtype=float)
    else:
        X, theta = d["X"], np.asarray(d["theta"], dtype=float)
    k = X.shape[1]
    xb = X @ theta[:k]
    spread = float(np.std(xb))
    if spread <= 1e-10 * max(1.0, float(np.max(np.abs(xb)))):
        raise MethodIncompatibility(
            "cmtest(test='reset'): the fitted index does not vary (the model "
            "has no regressor); its powers are constants.",
            recovery_hint="Fit the model with at least one regressor.",
        )
    # a rescaled power gives the same statistic
    P = np.column_stack([(xb / spread) ** p for p in powers])
    wide = np.column_stack([X, P])
    at = np.concatenate([theta[:k], np.zeros(len(powers)), theta[k:]])
    obs: ObsFn
    if d["model"] == "duration":
        fit = d["fit"]
        obs = partial(fit.obs, X=wide)
    elif d["model"] == "probit":
        obs = _probit_pieces(d["y"], wide, "normality")[0]
    else:
        obs = _tobit_pieces(d["y"], wide, d.get("ll"), d.get("ul"), "normality")[0]
    return obs, at, k


def _design_of(result: Any) -> Dict[str, Any]:
    design = getattr(result, "_cm_design", None)
    if design is not None:
        names = design["fit"].names if "fit" in design else design["names"]
        if not {"Intercept", "_cons"} & set(names):
            raise MethodIncompatibility(
                "cmtest: the fit has no constant ('- 1' in the formula); the "
                "moment conditions here are those of a model with one.",
                recovery_hint="Refit with a constant.",
            )
        return dict(design)
    info = getattr(result, "model_info", None) or {}
    data = getattr(result, "data_info", None) or {}
    if info.get("family") == "binomial" and info.get("link") == "probit":
        if info.get("weights") is not None:
            raise MethodIncompatibility(
                "cmtest: the probit was fitted with weights; the test is "
                "derived for an unweighted likelihood."
            )
        X, y = data.get("X"), data.get("y")
        if X is None or y is None:
            raise MethodIncompatibility(
                "cmtest: this probit result does not carry its design matrix."
            )
        names = list(data.get("var_names") or [])
        return {
            "model": "probit",
            "y": np.asarray(y, dtype=float),
            "X": np.asarray(X, dtype=float),
            "names": names,
            "theta": np.asarray(result.params.values, dtype=float),
        }
    if info.get("shared") or info.get("n_groups"):
        raise MethodIncompatibility(
            "cmtest: a duration model with a frailty shared by a group has "
            "dependent residuals; the test needs independent observations.",
            recovery_hint="Test the fit without shared=.",
        )
    raise MethodIncompatibility(
        "cmtest: needs a fit from sp.probit or sp.tobit, or from sp.survreg. "
        "The moment conditions are those of a normal latent error or of a "
        "parametric duration; a logit has no counterpart, and other models "
        "are not covered.",
        diagnostics={"model_type": info.get("model_type") or info.get("method")},
    )


def _checked_powers(powers: Any, least: int) -> List[int]:
    out: List[Any] = [powers] if np.isscalar(powers) else list(powers)
    if (
        not out
        or any(int(p) != p or not least <= p <= 6 for p in out)
        or len(set(out)) < len(out)
    ):
        raise MethodIncompatibility(
            f"cmtest: powers must be distinct whole numbers from {least} to 6, "
            f"got {powers!r}.",
            recovery_hint="The usual choice is powers=(2, 3).",
        )
    return [int(p) for p in out]


def cmtest(
    result: Any,
    test: Optional[str] = None,
    opg: bool = False,
    powers: Sequence[int] = (2, 3),
) -> Dict[str, Any]:
    """
    Conditional moment test of a probit, tobit or parametric duration fit.

    Parameters
    ----------
    result
        A fit returned by :func:`statspai.probit`, :func:`statspai.tobit`
        (unweighted) or :func:`statspai.survreg` (without ``shared=``).
    test : {'normality', 'heterosc', 'skewness', 'kurtosis', 'reset', \
'exponential'}, optional
        For a probit or tobit, ``'normality'`` (the default) tests the
        third and fourth moments of the latent error jointly (2 degrees of
        freedom); ``'skewness'`` and ``'kurtosis'`` test them one at a
        time. ``'heterosc'`` tests ``E[(eps^2 - sigma^2) x_j] = 0`` for
        every regressor. For a duration model, ``'exponential'`` (the
        default) tests that the generalised residual ``-log S(t | x)`` has
        the moments of a unit exponential variable, censoring taken into
        account: the general test of the assumed distribution. ``'reset'``
        tests the index: the score of each observation is uncorrelated
        with the ``powers`` of the fitted index.
    opg : bool, default False
        Use the outer-product-of-the-gradient form. It is the one usually
        shown in textbooks because it needs no derivatives, and it is
        known to over-reject in finite samples; the default uses the
        Hessian and the derivatives of the moments.
    powers : sequence of int, default (2, 3)
        Powers of the index (``'reset'``) or of the generalised residual
        (``'exponential'``), between 2 and 6. Ignored by the other tests.

    Returns
    -------
    dict
        ``statistic``, ``df``, ``pvalue``, ``test``, ``model``, ``opg`` and
        ``moments`` (the sample moments, each divided by n). For the
        one-moment tests ``z`` is the signed square root of the statistic.

    Notes
    -----
    For the probit, the normality moments are ``xb^2 psi`` and
    ``xb^3 psi`` with ``psi`` the generalised residual, which are also the
    moments of the RESET test on the squared and cubed index: the
    outer-product forms of the two are identical, and the default forms
    differ only in that RESET holds the powers of the index fixed. A
    rejection therefore cannot tell non-normality from a misspecified
    index.

    The moments of the generalised residual are heavy-tailed, and the
    ``'exponential'`` test rejects a true model too often in small samples
    (about 15% of the time at a nominal 5% with 400 rows, 8% with 2,000,
    for ``powers=(2, 3)``); ``powers=2`` is close to its nominal size from
    a few hundred rows on.

    A power of one is not offered: the first moment of the generalised
    residual is the score of the constant and is zero at any fit, and so
    is the score times the index.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> df = pd.DataFrame({"wage": rng.normal(size=n), "kids": rng.normal(size=n)})
    >>> df["hours"] = np.maximum(1 + df["wage"] + rng.normal(size=n), 0)
    >>> fit = sp.tobit(df, y="hours", x=["wage", "kids"], ll=0)
    >>> sp.cmtest(fit, test="normality")["df"]
    2
    >>> sp.cmtest(fit, test="reset", powers=2)["df"]
    1

    A lognormal duration fitted as a Weibull:

    >>> df["spell"], df["ended"] = np.exp(df["wage"] + rng.normal(size=n)), 1
    >>> dur = sp.survreg("spell ~ wage", data=df, event="ended")
    >>> bool(sp.cmtest(dur)["pvalue"] < 0.01)
    True

    References
    ----------
    [@newey1985maximum], [@tauchen1985diagnostic], [@pagan1989diagnostic],
    [@skeels1999monte]
    """
    from ..regression._optim_helpers import ml_scores_hessian

    key = None if test is None else str(test).lower()
    key = _ALIASES.get(str(key), key)
    known = set(_TESTS) | set(_DURATION_TESTS)
    if key is not None and key not in known:
        raise MethodIncompatibility(
            f"cmtest: test={test!r} is not available; use one of {sorted(known)}."
        )
    d = _design_of(result)
    duration = d["model"] == "duration"
    key = key or ("exponential" if duration else "normality")
    allowed = _DURATION_TESTS if duration else _TESTS
    if key not in allowed:
        raise MethodIncompatibility(
            f"cmtest: test={key!r} is not defined for a {d['model']} fit; use "
            f"one of {list(allowed)}.",
            recovery_hint="Leave test unset for the general test of the "
            "distributional assumption.",
        )
    used: Optional[List[int]] = None
    if key in ("reset", "exponential"):
        used = _checked_powers(powers, 2)
    if key == "reset":
        obs, at, k = _reset_pieces(d, used or [])
        S, HH = ml_scores_hessian(obs, at)
        new = np.arange(k, k + len(used or []))
        old = np.setdiff1d(np.arange(at.size), new)
        G, H = S[:, old], HH[np.ix_(old, old)]
        M, W = S[:, new], HH[np.ix_(new, old)]
        names: List[str] = []
        n_obs = len(M)
    else:
        if duration:
            fit = d["fit"]
            theta, names = np.asarray(fit.theta, dtype=float), list(fit.names)

            def obs(t: np.ndarray) -> np.ndarray:
                return np.asarray(fit.obs(t, fit.X))

            mom = _exponential_moments(fit, used or [])
        else:
            y, X = d["y"], d["X"]
            theta = np.asarray(d["theta"], dtype=float)
            names = list(d.get("names") or [])
            if d["model"] == "probit":
                obs, mom, _ = _probit_pieces(y, X, key)
            else:
                obs, mom, _ = _tobit_pieces(y, X, d.get("ll"), d.get("ul"), key)
            if key == "heterosc" and X.shape[1] < 2:
                raise MethodIncompatibility(
                    "cmtest: the heteroskedasticity test needs at least one "
                    "regressor."
                )
        G, H = ml_scores_hessian(obs, theta)
        M = np.real(mom(theta.astype(complex)))
        n_obs = len(M)
        h = 1e-30
        W = np.column_stack(
            [
                np.imag(mom(theta + 1j * h * np.eye(theta.size)[j]).sum(axis=0)) / h
                for j in range(theta.size)
            ]
        )
    m = M.sum(axis=0)
    if opg:
        A = M - G @ np.linalg.solve(G.T @ G, G.T @ M)
    else:
        A = M - G @ np.linalg.solve(H, W.T)
    # unit-free: higher powers are orders of magnitude larger
    size = np.sqrt(np.einsum("ij,ij->j", M, M))
    size = np.where(size > 0, size, 1.0)
    A, m_unit = A / size, m / size
    V = A.T @ A
    if np.linalg.matrix_rank(V, tol=1e-10, hermitian=True) < V.shape[0]:
        raise MethodIncompatibility(
            "cmtest: the moment conditions are collinear with the scores "
            "(a regressor that is a function of the others, such as a full "
            "set of dummies); the statistic is not defined."
        )
    stat = float(m_unit @ np.linalg.solve(V, m_unit))
    df = int(M.shape[1])
    out: Dict[str, Any] = {
        "statistic": stat,
        "df": df,
        "pvalue": float(stats.chi2.sf(stat, df)),
        "test": f"Conditional moment test ({key})",
        "model": d["model"],
        "opg": bool(opg),
        "moments": (m / n_obs).tolist(),
    }
    if used is not None:
        out["powers"] = used
    if df == 1:
        out["z"] = float(np.sign(m[0]) * np.sqrt(stat))
    if key == "heterosc":
        out["variables"] = names[1:] if len(names) == X.shape[1] else None
    return out
