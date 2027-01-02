"""Brant's test of the parallel-regression assumption after ``ologit``.

The ordered logit says the ``J - 1`` cumulative logits ``Pr(y > j)`` share
one slope vector. Brant's test fits them as ``J - 1`` separate binary
logits and asks, by a Wald test, whether their slopes are equal. The
binary fits use the same observations, so their estimates are correlated;
the stacked covariance is

* ``Var(b_j) = (X' W_jj X)^-1``,
* ``Cov(b_j, b_l) = (X' W_jj X)^-1 (X' W_jl X) (X' W_ll X)^-1``,

with ``W_jl = diag(p_il - p_ij p_il)`` for ``j <= l`` and ``p_ij`` the
fitted ``Pr(y_i > j)`` of binary logit ``j`` (the covariance of the two
indicators ``1(y > j)`` and ``1(y > l)``, as ``p_il <= p_ij``). The slopes
(constants excluded) are compared with the first equation's, overall and
one regressor at a time. This is what Stata's ``brant`` (spost13) reports;
before this module ``ologit`` summed squared standardised deviations from
the unweighted mean and ignored the correlation between the fits.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._dict_result import DictResult
from ..exceptions import NumericalInstability
from ._ml_newton import logit_newton


class BrantTest(DictResult):
    """Brant's test: ``{regressor: {'chi2', 'df', 'pvalue'}}`` and
    ``'_omnibus'``.

    ``fit.brant_test`` is an attribute while other results have methods
    (``cox.ph_test()``), so the mapping can also be called:
    ``fit.brant_test()`` is ``fit.brant_test``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=500)})
    >>> d["y"] = np.digitize(d.x + rng.logistic(size=500), [-1, 1])
    >>> fit = sp.ologit("y ~ x", data=d)
    >>> fit.brant_test()["x"] == fit.brant_test["x"]
    True
    >>> list(fit.brant_test().tidy().columns)
    ['term', 'chi2', 'df', 'pvalue']
    """

    _title: ClassVar[str] = "Brant test of the parallel regression assumption"

    def __call__(self) -> "BrantTest":
        return self

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per regressor, the joint test last."""
        rows = [{"term": "all" if k == "_omnibus" else k, **v} for k, v in self.items()]
        return pd.DataFrame(rows, columns=["term", "chi2", "df", "pvalue"])

    def summary(self) -> str:
        table = self.tidy().to_string(index=False, float_format="%.3f")
        return f"{self._title}\n{'=' * len(self._title)}\n{table}"


def _wald(diff: np.ndarray, V: np.ndarray) -> float:
    """``diff' V^-1 diff`` by a symmetric solve (refuses a singular V)."""
    try:
        return float(diff @ np.linalg.solve(V, diff))
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            "brant: the covariance of the slope differences is singular.",
            recovery_hint="A regressor may be (nearly) constant within the "
            "outcome categories; drop it or merge sparse categories.",
        ) from exc


def brant_test(
    X: np.ndarray,
    y_idx: np.ndarray,
    n_cats: int,
    names: Sequence[str],
    back: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Dict[str, Any]], np.ndarray]:
    """Brant (1990) test after an ordered logit.

    Parameters
    ----------
    X : ndarray, shape (n, k)
        Regressors without the constant (the ordered model's design).
    y_idx : ndarray of int
        Outcome as category positions ``0 .. n_cats - 1``.
    n_cats : int
        Number of categories; at least 3 (two categories have one
        cumulative logit and nothing to compare).
    names : sequence of str
        Regressor names, one per column of ``X``.
    back : ndarray, shape (k, k), optional
        When ``X`` holds combinations of the regressors, the matrix that
        takes slopes on ``X`` to slopes on the regressors. The tests and the
        slopes returned are those of the regressors.

    Returns
    -------
    tests : dict
        ``{name: {'chi2', 'df', 'pvalue'}}`` per regressor and
        ``'_omnibus'`` for all slopes together (Stata ``brant``'s "All").
    slopes : ndarray, shape (n_cats - 1, k)
        The binary-logit slopes, row ``j`` for ``y > category j + 1``.
    """
    n, k = X.shape
    m = n_cats - 1
    Xc = np.column_stack([np.ones(n), X])
    p_list: List[np.ndarray] = []
    b_list: List[np.ndarray] = []
    inv_list: List[np.ndarray] = []
    for j in range(m):
        b, inv = logit_newton(Xc, (y_idx > j).astype(float))
        if not np.all(np.isfinite(b)) or not np.all(np.isfinite(inv)):
            raise NumericalInstability(
                f"brant: the binary logit for y > category {j + 1} did not "
                "give finite estimates (separation in that split).",
                recovery_hint="Merge sparse outcome categories.",
            )
        b_list.append(b)
        inv_list.append(inv)
        p_list.append(1.0 / (1.0 + np.exp(-(Xc @ b))))
    kk = k + 1
    V = np.zeros((m * kk, m * kk))
    for j in range(m):
        for l_ in range(j, m):
            if j == l_:
                block = inv_list[j]
            else:
                w = p_list[l_] - p_list[j] * p_list[l_]
                block = inv_list[j] @ ((Xc * w[:, None]).T @ Xc) @ inv_list[l_]
            V[j * kk : (j + 1) * kk, l_ * kk : (l_ + 1) * kk] = block
            V[l_ * kk : (l_ + 1) * kk, j * kk : (j + 1) * kk] = block.T
    slope_pos = np.array([j * kk + 1 + v for j in range(m) for v in range(k)])
    B = np.concatenate([b[1:] for b in b_list])
    Vs = V[np.ix_(slope_pos, slope_pos)]
    # D: b_1 - b_j for j = 2 .. m, all slopes
    D = np.zeros(((m - 1) * k, m * k))
    for r in range(m - 1):
        D[r * k : (r + 1) * k, :k] = np.eye(k)
        D[r * k : (r + 1) * k, (r + 1) * k : (r + 2) * k] = -np.eye(k)
    out: Dict[str, Dict[str, Any]] = {}
    for v, name in enumerate(names):
        rows = [r * k + v for r in range(m - 1)]
        if back is None:
            Dv = D[rows]
        else:
            Dv = np.kron(np.column_stack([np.ones(m - 1), -np.eye(m - 1)]), back[v])
        chi2 = _wald(Dv @ B, Dv @ Vs @ Dv.T)
        out[str(name)] = {
            "chi2": chi2,
            "df": m - 1,
            "pvalue": float(stats.chi2.sf(chi2, m - 1)),
        }
    chi2_all = _wald(D @ B, D @ Vs @ D.T)
    df_all = (m - 1) * k
    out["_omnibus"] = {
        "chi2": chi2_all,
        "df": df_all,
        "pvalue": float(stats.chi2.sf(chi2_all, df_all)),
    }
    slopes = np.vstack([b[1:] for b in b_list])
    return BrantTest(out), slopes if back is None else slopes @ back.T
