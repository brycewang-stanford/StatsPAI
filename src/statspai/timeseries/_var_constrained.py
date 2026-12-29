"""Linear equality constraints on the coefficients of a VAR.

``sp.var(..., constraints=[...])`` reproduces Stata's ``var ...,
constraints()`` (and the ``varconstraints()`` of ``svar``): the
coefficients satisfy ``C b = q`` and are estimated by iterated seemingly
unrelated regression (the default, which converges to the constrained
maximum-likelihood estimate) or by two-step feasible GLS (``isure=False``,
Stata's ``noisure``).

A constraint is a string such as ``"[fedfunds]L.inflation = 0.375"`` (Stata
syntax) or ``"fedfunds:L1.inflation = 0.375"`` (the names of
``VARResult.params``), or a linear combination of such coefficients:
``"[y]L.x - [y]L2.x = 0"``, ``"2*[y]L.x + [y]L2.x = 1"``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core._reframe import centred
from ..exceptions import ConvergenceFailure, MethodIncompatibility

ConstraintSpec = Union[str, Sequence[str], Mapping[str, float]]

_TERM = re.compile(
    r"""\s*(?P<sign>[+-])?\s*
        (?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(?P<star>\*)?\s*)?
        (?P<ref>\[[^\]]+\][^\s+\-*=]+|[^\W\d][\w.]*:[^\s+\-*=]+)?""",
    re.VERBOSE,
)


def _canonical(ref: str) -> str:
    """``[eq]L.x`` / ``[eq]L3.x`` / ``eq:L.x`` -> ``eq:L1.x`` / ``eq:L3.x``."""
    if ref.startswith("["):
        eq, term = ref[1:].split("]", 1)
    else:
        eq, term = ref.split(":", 1)
    term = term.strip()
    match = re.fullmatch(r"[Ll](\d*)\.(.+)", term)
    if match:
        term = f"L{match.group(1) or '1'}.{match.group(2)}"
    return f"{eq.strip()}:{term}"


def _side(text: str, where: str, who: str) -> Tuple[Dict[str, float], float]:
    coefs: Dict[str, float] = {}
    const = 0.0
    pos = 0
    text = text.strip()
    if not text:
        raise MethodIncompatibility(
            f"{who}: constraint {where!r} has an empty side.",
            recovery_hint='Write it as "[eq]L.x = value".',
        )
    while pos < len(text):
        m = _TERM.match(text, pos)
        if m is None or m.end() == pos or not (m.group("num") or m.group("ref")):
            raise MethodIncompatibility(
                f"{who}: cannot read the constraint {where!r} near " f"{text[pos:]!r}.",
                recovery_hint="Terms are numbers or coefficients such as "
                '"[fedfunds]L2.inflation", joined by + and -, with an '
                "optional 'number *' in front.",
            )
        sign = -1.0 if m.group("sign") == "-" else 1.0
        num = float(m.group("num")) if m.group("num") else 1.0
        if m.group("ref"):
            key = _canonical(m.group("ref"))
            coefs[key] = coefs.get(key, 0.0) + sign * num
        else:
            const += sign * num
        pos = m.end()
    return coefs, const


def parse_constraints(
    constraints: ConstraintSpec, names: List[str], who: str = "sp.var"
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Turn ``constraints`` into ``C b = q`` over the parameters ``names``.

    Returns ``(C, q, labels)``; redundant rows are kept (the fit drops them).
    """
    if isinstance(constraints, Mapping):
        items = [f"{k} = {float(v)!r}" for k, v in constraints.items()]
    elif isinstance(constraints, str):
        items = [constraints]
    else:
        items = [str(c) for c in constraints]
    if not items:
        raise MethodIncompatibility(
            f"{who}: constraints= is empty.",
            recovery_hint="Pass None for an unconstrained VAR.",
        )
    index = {n: i for i, n in enumerate(names)}
    rows, rhs = [], []
    for text in items:
        if text.count("=") != 1:
            raise MethodIncompatibility(
                f"{who}: constraint {text!r} needs exactly one '='.",
                recovery_hint='e.g. "[fedfunds]L.inflation = 0.375".',
            )
        left, right = text.split("=")
        lc, lk = _side(left, text, who)
        rc, rk = _side(right, text, who)
        row = np.zeros(len(names))
        for key, value in list(lc.items()) + [(k, -v) for k, v in rc.items()]:
            if key not in index:
                raise MethodIncompatibility(
                    f"{who}: constraint {text!r} names {key!r}, which is not a "
                    "coefficient of this model.",
                    recovery_hint=f"Coefficient names look like {names[0]!r} "
                    f"(Stata's [eq]term form is accepted too).",
                )
            row[index[key]] += value
        if not np.any(row):
            raise MethodIncompatibility(
                f"{who}: constraint {text!r} involves no coefficient.",
                recovery_hint="Each constraint restricts at least one " "coefficient.",
            )
        rows.append(row)
        rhs.append(rk - lk)
    return np.vstack(rows), np.asarray(rhs, dtype=float), items


def _reparametrise(
    C: np.ndarray, q: np.ndarray, who: str = "sp.var"
) -> Tuple[np.ndarray, np.ndarray, int]:
    """``b = b0 + N gamma`` for every ``b`` with ``C b = q``."""
    u, s, vt = np.linalg.svd(C)
    tol = max(C.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0) * 10
    rank = int(np.sum(s > tol))
    b0 = np.linalg.pinv(C, rcond=1e-10) @ q
    if not np.allclose(C @ b0, q, atol=1e-8 * max(1.0, float(np.abs(q).max()))):
        raise MethodIncompatibility(
            f"{who}: the constraints contradict each other (no coefficient "
            "vector satisfies all of them).",
            recovery_hint="Check for two constraints that fix the same "
            "coefficient to different values.",
        )
    N = vt[rank:].T
    return b0, N, rank


def fit_constrained(
    X: np.ndarray,
    Y: np.ndarray,
    C: np.ndarray,
    q: np.ndarray,
    isure: bool = True,
    tol: float = 1e-12,
    maxiter: int = 5000,
) -> Dict[str, Any]:
    """Constrained SUR of ``Y = X B + E`` with ``C vec(B) = q``.

    ``vec(B)`` stacks the columns of ``B`` (equation by equation). The first
    step is constrained least squares (``Sigma = I``); ``isure=False``
    stops after one feasible-GLS step, ``isure=True`` iterates to
    convergence of ``Sigma``.
    """
    T, k = Y.shape
    m = X.shape[1]
    # A series far from zero (a price index) beside the constant takes the
    # digits of X'X: fit on centred columns, with the constraints rewritten.
    frame = centred(X)
    X = frame.Z
    T_all = np.kron(np.eye(k), frame.T)
    if frame.changed:
        C = C @ T_all
    b0, N, rank = _reparametrise(C, q)
    XtX = X.T @ X
    XtY = X.T @ Y

    def gls(sigma_inv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        M = np.kron(sigma_inv, XtX)
        g = (XtY @ sigma_inv).ravel(order="F")
        A = N.T @ M @ N
        gamma = np.linalg.solve(A, N.T @ (g - M @ b0))
        return b0 + N @ gamma, A

    def sigma_of(b: np.ndarray) -> np.ndarray:
        E = Y - X @ b.reshape((m, k), order="F")
        return np.asarray(E.T @ E / T)

    b, A = gls(np.eye(k))
    sigma = sigma_of(b)
    iterations = 1
    if isure:
        converged = False
        for iterations in range(2, maxiter + 2):
            b_new, A = gls(np.linalg.inv(sigma))
            sigma_new = sigma_of(b_new)
            step = float(np.max(np.abs(b_new - b)) / (1.0 + np.max(np.abs(b))))
            b, sigma = b_new, sigma_new
            if step < tol:
                converged = True
                break
        if not converged:
            raise ConvergenceFailure(
                f"sp.var: iterated SUR did not converge in {maxiter} "
                "iterations under the constraints.",
                recovery_hint="Pass isure=False for the two-step estimator.",
            )
        # at convergence the weighting Sigma is the final one
        _, A = gls(np.linalg.inv(sigma))
    else:
        # two-step: the covariance uses the Sigma that weighted the GLS step
        # (as Stata's ``noisure``); ``sigma`` is then updated from its
        # residuals for the likelihood
        b, A = gls(np.linalg.inv(sigma))
        sigma = sigma_of(b)
        iterations = 2
    V = N @ np.linalg.solve(A, N.T)
    if frame.changed:
        b, V = T_all @ b, T_all @ V @ T_all.T
    return {
        "B": b.reshape((m, k), order="F"),
        "sigma": sigma,
        "vcov": V,
        "rank": rank,
        "iterations": iterations,
    }


def refuse_constrained(result: Any, what: str) -> None:
    """Raise for post-estimation that assumes equation-by-equation OLS."""
    if getattr(result, "_constraints", None):
        raise MethodIncompatibility(
            f"{what} is not available after a VAR fitted with constraints=: "
            "it assumes the unconstrained equation-by-equation OLS fit.",
            recovery_hint="Use sp.test / sp.lincom on result.vcov for Wald "
            "tests, or refit without constraints=.",
        )


def constraint_labels(result: Any) -> Optional[List[str]]:
    """The constraints of a fit, as given."""
    return getattr(result, "_constraints", None)
