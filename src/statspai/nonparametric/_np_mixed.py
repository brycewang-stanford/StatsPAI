"""Mixed continuous / categorical data and their product kernel weights.

``MixedData`` splits named columns into a matrix of continuous variables
and a matrix of category codes; ``ProductKernel`` turns two such sets of
points and a bandwidth vector into the matrix of product kernel weights
and its derivatives in the bandwidths. Used by every multivariate kernel
estimator of the package.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_kernels import continuous_kernel, discrete_kernel, leave_one_out_products

__all__ = ["MixedData", "ProductKernel", "as_name_list", "spread"]


def as_name_list(value: Any, what: str, function: str) -> List[str]:
    """``'x'`` or a sequence of names as a list of names."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    out = list(value)
    if not all(isinstance(v, str) for v in out):
        raise MethodIncompatibility(
            f"{function}: {what} must be a column name or a list of them.",
            recovery_hint="Pass names of columns of the data.",
        )
    if len(set(out)) != len(out):
        raise MethodIncompatibility(
            f"{function}: {what} lists a column twice: {out}.",
            recovery_hint="Name each variable once.",
        )
    return out


def spread(x: np.ndarray) -> np.ndarray:
    """Robust scale per column: ``min(sd, IQR / 1.349)``, or the standard
    deviation where the interquartile range is zero."""
    sd = np.std(x, axis=0, ddof=1) if x.shape[0] > 1 else np.zeros(x.shape[1])
    if x.shape[1] == 0:
        return np.zeros(0)
    q75, q25 = np.percentile(x, [75, 25], axis=0)
    iqr = (q75 - q25) / 1.349
    return np.where(iqr > 0, np.minimum(sd, iqr), sd)


class MixedData:
    """Columns of ``data`` split by type.

    Attributes
    ----------
    names : list of str
        All variables in the order given.
    kinds : list of {'c', 'u', 'o'}
        Continuous, unordered, ordered.
    xc : ndarray (n, q)
        Continuous variables.
    codes : ndarray of int (n, r)
        Category positions of the discrete variables.
    levels : list of ndarray
        Category values of each discrete variable, in order.
    """

    def __init__(
        self,
        names: List[str],
        kinds: List[str],
        xc: np.ndarray,
        codes: np.ndarray,
        levels: List[np.ndarray],
    ) -> None:
        self.names = names
        self.kinds = kinds
        self.xc = xc
        self.codes = codes
        self.levels = levels
        self.c_names = [v for v, k in zip(names, kinds) if k == "c"]
        self.d_names = [v for v, k in zip(names, kinds) if k != "c"]
        self.n = int(xc.shape[0])

    # -- construction ----------------------------------------------------
    @classmethod
    def declare(
        cls,
        data: pd.DataFrame,
        names: List[str],
        unordered: Sequence[str],
        ordered: Sequence[str],
        function: str,
    ) -> List[str]:
        """Type of each variable: as declared, else from its dtype."""
        check_columns(data, {v: v for v in names}, function=function)
        stray = [v for v in [*unordered, *ordered] if v not in names]
        both = sorted(set(unordered) & set(ordered))
        if stray or both:
            raise MethodIncompatibility(
                f"{function}: unordered= / ordered= name {stray or both}, "
                + ("which is not a regressor." if stray else "in both lists."),
                recovery_hint="List every variable among the regressors and "
                "its type at most once.",
            )
        kinds = []
        for v in names:
            col = data[v]
            if v in unordered:
                kinds.append("u")
            elif v in ordered:
                kinds.append("o")
            elif isinstance(col.dtype, pd.CategoricalDtype):
                kinds.append("o" if col.dtype.ordered else "u")
            elif pd.api.types.is_bool_dtype(col) or not pd.api.types.is_numeric_dtype(
                col
            ):
                kinds.append("u")
            else:
                kinds.append("c")
        return kinds

    @classmethod
    def from_frame(
        cls, frame: pd.DataFrame, names: List[str], kinds: List[str], function: str
    ) -> "MixedData":
        """Encode rows without missing values."""
        cont = [v for v, k in zip(names, kinds) if k == "c"]
        require_finite(frame, cont, function=function)
        xc = frame[cont].to_numpy(dtype=float) if cont else np.zeros((len(frame), 0))
        codes, levels = [], []
        for v, k in zip(names, kinds):
            if k == "c":
                continue
            col = frame[v]
            if isinstance(col.dtype, pd.CategoricalDtype):
                present = col.cat.remove_unused_categories()
                lev = np.asarray(present.cat.categories)
                code = np.asarray(present.cat.codes)
            else:
                values = col.to_numpy()
                lev, code = np.unique(values, return_inverse=True)
            codes.append(np.asarray(code, dtype=np.intp).reshape(-1))
            levels.append(lev)
        cmat = np.column_stack(codes) if codes else np.zeros((len(frame), 0), np.intp)
        return cls(names, kinds, xc, cmat, levels)

    def encode(
        self, newdata: pd.DataFrame, function: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(xc, codes, ok)`` of new rows; ``ok`` is False where a value is
        missing. A category that was not in the sample is refused."""
        if not isinstance(newdata, pd.DataFrame):
            raise MethodIncompatibility(
                f"{function}: newdata must be a pandas DataFrame.",
                recovery_hint="It needs the columns " + ", ".join(self.names) + ".",
            )
        check_columns(newdata, {v: v for v in self.names}, function=function)
        ok = newdata[self.names].notna().all(axis=1).to_numpy()
        xc = (
            newdata[self.c_names].to_numpy(dtype=float)
            if self.c_names
            else np.zeros((len(newdata), 0))
        )
        codes = np.zeros((len(newdata), len(self.d_names)), dtype=np.intp)
        for j, (v, lev) in enumerate(zip(self.d_names, self.levels)):
            code = pd.Index(lev).get_indexer(pd.Index(newdata[v].to_numpy()))
            bad = (code < 0) & ok
            if bad.any():
                unseen = pd.unique(newdata[v].to_numpy()[bad])[:5].tolist()
                raise MethodIncompatibility(
                    f"{function}: {v!r} has categories that are not in the "
                    f"estimation sample: {unseen}.",
                    recovery_hint="Predict at categories seen in estimation.",
                )
            codes[:, j] = np.where(code < 0, 0, code)
        return xc, codes, ok

    @property
    def n_cat(self) -> List[int]:
        return [len(v) for v in self.levels]

    @property
    def positions(self) -> List[Optional[np.ndarray]]:
        """Numeric values of the categories of each discrete variable, or
        None where they are labels."""
        return [
            np.asarray(v, dtype=float) if np.issubdtype(v.dtype, np.number) else None
            for v in self.levels
        ]


class ProductKernel:
    """Product kernel over continuous and discrete variables.

    The bandwidth vector ``bw`` lists the continuous bandwidths first and
    the smoothing parameters of the discrete variables after them.
    """

    def __init__(
        self,
        data: MixedData,
        kernel: str = "gaussian",
        order: int = 2,
        unordered_kernel: str = "li-racine",
        ordered_kernel: str = "li-racine",
        function: str = "sp",
    ) -> None:
        self.q = data.xc.shape[1]
        self.ck = continuous_kernel(kernel, order, function)
        kinds = [k for k in data.kinds if k != "c"]
        self.dk = [
            discrete_kernel(
                ordered_kernel if k == "o" else unordered_kernel,
                k == "o",
                c,
                function,
                pos,
            )
            for k, c, pos in zip(kinds, data.n_cat, data.positions)
        ]
        self.size = self.q + len(self.dk)

    @property
    def upper(self) -> np.ndarray:
        """Upper bounds of the discrete smoothing parameters."""
        return np.array([k.upper for k in self.dk])

    def at_zero(self, bw: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Weight of each point on itself."""
        out = np.full(codes.shape[0], float(self.ck(np.zeros(1))[0]) ** self.q)
        for j, k in enumerate(self.dk):
            out *= np.diag(k.table(float(bw[self.q + j])))[codes[:, j]]
        return out

    def weights(
        self,
        x0: np.ndarray,
        c0: np.ndarray,
        x: np.ndarray,
        c: np.ndarray,
        bw: np.ndarray,
    ) -> np.ndarray:
        """``W[i, j] = prod_s K((x_js - x0_is) / h_s) prod_t l(c_jt, c0_it)``
        (no division by the bandwidths)."""
        W: Optional[np.ndarray] = None
        if self.q and self.ck.name == "gaussian" and self.ck.order == 2:
            # one exponential for all the variables
            z0, z = x0 / bw[: self.q], x / bw[: self.q]
            s = np.zeros((x0.shape[0], x.shape[0]))
            for j in range(self.q):
                s += (z[None, :, j] - z0[:, None, j]) ** 2
            W = np.exp(-0.5 * s) * (2.0 * np.pi) ** (-0.5 * self.q)
        else:
            for j in range(self.q):
                k = self.ck((x[None, :, j] - x0[:, None, j]) / bw[j])
                W = k if W is None else W * k
        for j, dk in enumerate(self.dk):
            k = dk.table(float(bw[self.q + j]))[c0[:, j][:, None], c[:, j][None, :]]
            W = k if W is None else W * k
        if W is None:
            W = np.ones((x0.shape[0], x.shape[0]))
        return W

    def weights_and_slopes(
        self,
        x0: np.ndarray,
        c0: np.ndarray,
        x: np.ndarray,
        c: np.ndarray,
        bw: np.ndarray,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """:meth:`weights` with its derivatives in ``log h_s`` (continuous)
        and in ``lam_t`` (discrete)."""
        if self.ck.name == "gaussian" and self.ck.order == 2:
            W = self.weights(x0, c0, x, c, bw)
            cont = [
                W * ((x[None, :, j] - x0[:, None, j]) / bw[j]) ** 2
                for j in range(self.q)
            ]
            if not self.dk:
                return W, cont
            # discrete factors can be zero, so their slopes use the products
            # of the other factors
            z = bw.copy()
            base = np.ones_like(W)
            if self.q:
                only = ProductKernel.__new__(ProductKernel)
                only.q, only.ck, only.dk, only.size = self.q, self.ck, [], self.q
                base = only.weights(x0, c0, x, c, z)
            tabs = [
                dk.table(float(bw[self.q + j]))[c0[:, j][:, None], c[:, j][None, :]]
                for j, dk in enumerate(self.dk)
            ]
            rest = leave_one_out_products(tabs)
            disc = [
                base
                * rest[j]
                * dk.dtable(float(bw[self.q + j]))[c0[:, j][:, None], c[:, j][None, :]]
                for j, dk in enumerate(self.dk)
            ]
            return W, cont + disc
        vals, ders = [], []
        for j in range(self.q):
            u = (x[None, :, j] - x0[:, None, j]) / bw[j]
            vals.append(self.ck(u))
            ders.append(-u * self.ck.deriv(u))
        for j, dk in enumerate(self.dk):
            ix = (c0[:, j][:, None], c[:, j][None, :])
            vals.append(dk.table(float(bw[self.q + j]))[ix])
            ders.append(dk.dtable(float(bw[self.q + j]))[ix])
        if not vals:
            return np.ones((x0.shape[0], x.shape[0])), []
        rest = leave_one_out_products(vals)
        return vals[0] * rest[0], [r * d for r, d in zip(rest, ders)]


def need_rows(n: int, needed: int, function: str) -> None:
    """Refuse a sample too small to fit anything."""
    if n < needed:
        raise DataInsufficient(
            f"{function}: {n} complete observations; at least {needed} are needed.",
            recovery_hint="Check the missing values of the variables used.",
            diagnostics={"n": int(n), "needed": int(needed)},
        )
