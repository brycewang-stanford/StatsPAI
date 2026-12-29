"""Variance regressors (``variance_exog=``) and linear constraints
(``linear_constraints=``) of :func:`statspai.garch`.

Both belong to the extended path (:mod:`._garch_ext`). Variance regressors
turn the constant of the variance equation into a series ``omega_t``:

* ``'multiplicative'``: ``omega_t = exp(ln_omega + z_t' g)``, Stata's
  ``arch ..., het(z)``;
* ``'additive'``: ``omega_t = omega + z_t' g``, the ``external.regressors``
  of rugarch's variance model.

EGARCH models the log variance, so its constant is additive there under
both.

Linear constraints are rows ``C theta = d``. They join the fixed values and
the integrated model's identity in the affine map ``theta = A r + b`` of the
free parameters ``r``, so the covariance is ``A V_r A'`` as Stata's
``constraints()`` reports it.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility

FORMS = ("multiplicative", "additive")


# -- variance regressors ----------------------------------------------------
def check_form(form: object) -> str:
    if form not in FORMS:
        raise MethodIncompatibility(
            f"garch: variance_form={form!r} is not one of {list(FORMS)}.",
            recovery_hint="'multiplicative' is Stata's het(), 'additive' "
            "rugarch's external.regressors.",
            diagnostics={"allowed": list(FORMS)},
        )
    return str(form)


def _columns(spec: Any) -> List[str]:
    return [spec] if isinstance(spec, str) else list(spec)


def read_all(
    y: object, exog: Any, variance_exog: Any, data: Optional[pd.DataFrame]
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str], np.ndarray, List[str]]:
    """The series, the regressors of the mean (None without ``exog``) and
    those of the variance, over the same rows."""
    from ._garch_exog import series_and_regressors

    if data is not None:
        n_mean = 0 if exog is None else len(_columns(exog))
        both: Any = ([] if exog is None else _columns(exog)) + _columns(variance_exog)
        y_arr, M, names = series_and_regressors(y, both, data)
    else:
        y_arr, Z, z_names = series_and_regressors(y, variance_exog, None)
        n_mean, M, names = 0, Z, z_names
        if exog is not None:
            y_arr, X, x_names = series_and_regressors(y, exog, None)
            n_mean = X.shape[1]
            M, names = np.column_stack([X, Z]), x_names + z_names
    X_mean = M[:, :n_mean] if exog is not None else None
    Z = M[:, n_mean:]
    T = Z.shape[0]
    design = np.column_stack([np.ones(T), Z])
    size = np.sqrt(np.sum(design**2, axis=0))
    if Z.shape[1] == 0 or np.any(size == 0.0) or (
        _matrix_rank(design / size) < design.shape[1]
    ):  # fmt: skip
        raise MethodIncompatibility(
            "garch: the regressors of the variance are collinear or constant; "
            "with the constant of the variance equation their coefficients are "
            "not identified.",
            recovery_hint="Drop the constant or redundant column of " "variance_exog=.",
        )
    return y_arr, X_mean, names[:n_mean], Z, names[n_mean:]


def omega_path(
    omega: float, coef: np.ndarray, Z: Optional[np.ndarray], n: int, exponential: bool
) -> np.ndarray:
    """``omega_t`` at the rows of ``Z`` (a constant without regressors)."""
    if Z is None or coef.size == 0:
        return np.full(n, np.exp(omega) if exponential else omega)
    lin = omega + Z @ coef
    with np.errstate(over="ignore"):
        out: np.ndarray = np.exp(lin) if exponential else lin
    return out


def future_omega(res: Any, horizon: int, variance_exog: Any) -> Optional[np.ndarray]:
    """``omega_{T+1} .. omega_{T+h}`` of a fitted model, or None when it has
    no variance regressors."""
    names = list(res.variance_exog_names)
    if not names:
        if variance_exog is not None:
            raise MethodIncompatibility(
                "forecast after sp.garch: the model has no variance regressors.",
                recovery_hint="Drop variance_exog=.",
            )
        return None
    if variance_exog is None:
        raise MethodIncompatibility(
            f"forecast: the variance equation has regressors {names}; their "
            "future values are needed.",
            recovery_hint="forecast(h, variance_exog=Z_future) with Z_future of "
            "shape (h, k).",
        )
    if isinstance(variance_exog, pd.DataFrame) and set(names) <= set(
        map(str, variance_exog.columns)
    ):
        variance_exog = variance_exog.rename(columns=str)[names]
    Z = np.asarray(variance_exog, dtype=float)
    if Z.ndim <= 1 and Z.size == horizon * len(names):
        Z = Z.reshape(horizon, len(names))
    if Z.shape != (horizon, len(names)) or not np.all(np.isfinite(Z)):
        raise MethodIncompatibility(
            f"forecast: variance_exog must be a finite ({horizon}, {len(names)}) "
            f"array; got shape {Z.shape}.",
            recovery_hint="One row per forecast period.",
        )
    coef = np.asarray(res.variance_coef, float)
    log_scale = res.variance_form == "multiplicative" and res.model != "egarch"
    const = float(np.log(res.omega)) if log_scale else float(res.omega)
    return omega_path(const, coef, Z, horizon, log_scale)


# -- linear constraints -----------------------------------------------------
_STATA = (
    (re.compile(r"\[ARCH\]\s*L(\d*)\.arch", re.I), "alpha"),
    (re.compile(r"\[ARCH\]\s*L(\d*)\.garch", re.I), "beta"),
)


def _linear(node: ast.AST, n: int, where: str) -> Tuple[np.ndarray, float]:
    """``(coefficients, constant)`` of a parsed linear expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return np.zeros(n), float(node.value)
    if isinstance(node, ast.Name) and re.fullmatch(r"_p\d+", node.id):
        e = np.zeros(n)
        e[int(node.id[2:])] = 1.0
        return e, 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        c, k = _linear(node.operand, n, where)
        return (-c, -k) if isinstance(node.op, ast.USub) else (c, k)
    if isinstance(node, ast.BinOp):
        (a, ka), (b, kb) = _linear(node.left, n, where), _linear(node.right, n, where)
        if isinstance(node.op, ast.Add):
            return a + b, ka + kb
        if isinstance(node.op, ast.Sub):
            return a - b, ka - kb
        if isinstance(node.op, ast.Mult) and not (np.any(a) and np.any(b)):
            return a * kb + b * ka, ka * kb
        if isinstance(node.op, ast.Div) and not np.any(b) and kb != 0.0:
            return a / kb, ka / kb
    raise MethodIncompatibility(
        f"garch: cannot read the linear constraint {where!r}.",
        recovery_hint="Write sums of number * parameter, such as "
        "'alpha[2] = 2/3 * alpha[1]'.",
    )


def linear_rows(
    constraints: Any, names: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """``C theta = d`` from strings such as ``'alpha[2] = 2/3 *
    alpha[1]'`` or Stata's ``'[ARCH]L2.arch = 2/3*[ARCH]L1.arch'``."""
    items = [constraints] if isinstance(constraints, str) else list(constraints)
    if not items or not all(isinstance(s, str) for s in items):
        raise MethodIncompatibility(
            "garch: linear_constraints= is a string or a list of strings.",
            recovery_hint="linear_constraints=['alpha[2] = 2/3 * alpha[1]'].",
        )
    by_length = sorted(range(len(names)), key=lambda i: -len(names[i]))
    rows, rhs = [], []
    for text in items:
        code = text
        for pattern, kind in _STATA:
            code = pattern.sub(lambda m, kd=kind: f"{kd}[{m[1] or 1}]", code)
        code = re.sub(r"\[ARCH\]\s*_cons", "omega", code, flags=re.I)
        for i in by_length:
            code = re.sub(
                rf"(?<![\w.]){re.escape(names[i])}(?![\w\[])", f" _p{i} ", code
            )
        sides = code.split("=")
        if len(sides) != 2:
            raise MethodIncompatibility(
                f"garch: the linear constraint {text!r} needs exactly one '='.",
                recovery_hint="'alpha[1] + beta[1] = 0.95'.",
            )
        parsed = []
        for side in sides:
            try:
                tree = ast.parse(side.strip(), mode="eval").body
            except SyntaxError as exc:
                raise MethodIncompatibility(
                    f"garch: cannot read the linear constraint {text!r}.",
                    recovery_hint="Parameters of this model: " + ", ".join(names),
                    diagnostics={"parameters": list(names)},
                ) from exc
            for sub in ast.walk(tree):
                if isinstance(sub, ast.Name) and not re.fullmatch(r"_p\d+", sub.id):
                    raise MethodIncompatibility(
                        f"garch: the linear constraint {text!r} names {sub.id!r}, "
                        "which is not a parameter of this model.",
                        recovery_hint="Parameters of this model: " + ", ".join(names),
                        diagnostics={"parameters": list(names)},
                    )
            parsed.append(_linear(tree, len(names), text))
        (cl, kl), (cr, kr) = parsed
        if not np.any(cl - cr):
            raise MethodIncompatibility(
                f"garch: the linear constraint {text!r} restricts no parameter.",
                recovery_hint="Parameters of this model: " + ", ".join(names),
            )
        rows.append(cl - cr)
        rhs.append(kr - kl)
    return np.vstack(rows), np.array(rhs, float), items


def impose(
    A: np.ndarray, b: np.ndarray, free: List[int], C: np.ndarray, d: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    """Solve ``C (A r + b) = d`` for as many coordinates of ``r`` as there
    are independent rows, the last ones first. Returns the new map, the
    remaining free positions and the solved ones."""
    M = C @ A
    rhs = d - C @ b
    M, rhs = M.astype(float).copy(), rhs.astype(float).copy()
    n_rows, n_free = M.shape
    pivots: List[int] = []
    row = 0
    for col in range(n_free - 1, -1, -1):
        if row == n_rows:
            break
        best = row + int(np.argmax(np.abs(M[row:, col])))
        if abs(M[best, col]) <= 1e-12:
            continue
        M[[row, best]], rhs[[row, best]] = M[[best, row]], rhs[[best, row]]
        rhs[row] /= M[row, col]
        M[row] = M[row] / M[row, col]
        for other in range(n_rows):
            if other != row and M[other, col] != 0.0:
                rhs[other] -= M[other, col] * rhs[row]
                M[other] = M[other] - M[other, col] * M[row]
        pivots.append(col)
        row += 1
    if np.any(np.abs(rhs[row:]) > 1e-10):
        raise MethodIncompatibility(
            "garch: the constraints contradict each other (with fixed= and the "
            "model's own restrictions).",
            recovery_hint="Drop one of linear_constraints= / fixed=.",
        )
    keep = [j for j in range(n_free) if j not in pivots]
    if not keep:
        raise MethodIncompatibility(
            "garch: the constraints leave no parameter to estimate.",
            recovery_hint="Drop one of linear_constraints= / fixed=.",
        )
    A2 = A[:, keep] - A[:, pivots] @ M[: len(pivots)][:, keep]
    b2 = b + A[:, pivots] @ rhs[: len(pivots)]
    return A2, b2, [free[j] for j in keep], [free[j] for j in pivots]


def describe(res: Any) -> Dict[str, Any]:
    """What the summary prints about the extensions."""
    out: Dict[str, Any] = {}
    if res.variance_exog_names:
        out["Variance regressors"] = (
            f"{', '.join(res.variance_exog_names)} ({res.variance_form})"
        )
    if res.linear_constraints:
        out["Linear constraints"] = "; ".join(res.linear_constraints)
    return out
