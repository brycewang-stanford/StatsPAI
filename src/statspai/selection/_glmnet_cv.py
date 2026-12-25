"""Parts of :func:`statspai.glmnet` shared by its families: fold labels, the
cross-validation table, information criteria, and the sparse design."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._sparse_glm import Design, Solver, deviance

IC_RULES = ("aic", "aicc", "bic")
_BIG = 9.9e35


def penalty_factors(penalty_factor: Any, p: int) -> np.ndarray:
    """Validated multipliers, rescaled to add up to ``p`` as in glmnet."""
    vp = np.asarray(penalty_factor, dtype=float).ravel()
    if len(vp) != p or (vp < 0).any() or not np.isfinite(vp).all():
        raise MethodIncompatibility(
            f"glmnet: penalty_factor needs {p} finite non-negative values.",
            recovery_hint="One multiplier per predictor, in the order of x.",
        )
    if vp.sum() <= 0:
        raise MethodIncompatibility(
            "glmnet: every penalty factor is zero; that is an "
            "unpenalised regression.",
            recovery_hint="Use sp.regress or sp.logit.",
        )
    return np.asarray(vp * p / vp.sum())


def user_lambdas(lambda_: Any) -> np.ndarray:
    """The penalties given by the user, largest first."""
    lambdas = np.sort(np.atleast_1d(np.asarray(lambda_, dtype=float)))[::-1]
    if (lambdas < 0).any() or not np.isfinite(lambdas).all():
        raise MethodIncompatibility("glmnet: lambda_ must be non-negative.")
    return np.asarray(lambdas)


def fold_labels(
    foldid: Any, data: Any, keep: np.ndarray, n: int, n_folds: int, seed: Optional[int]
) -> np.ndarray:
    """Fold codes ``0..K-1`` of the ``n`` rows used."""
    if foldid is None:
        rng = np.random.default_rng(seed)
        folds = rng.permutation(np.arange(n) % int(n_folds))
    else:
        raw = (
            data.loc[keep, foldid].to_numpy()
            if isinstance(foldid, str)
            else np.asarray(foldid)
        )
        if not isinstance(foldid, str) and len(raw) == len(keep):
            raw = raw[keep]
        if len(raw) != n:
            raise MethodIncompatibility(
                f"glmnet: foldid needs one label per row ({n}).",
                recovery_hint="Pass a column name or an aligned vector.",
            )
        folds = pd.factorize(raw, sort=True)[0]
    if int(folds.max()) + 1 < 3:
        raise MethodIncompatibility(
            "glmnet: cross-validation needs at least three folds.",
            recovery_hint="Use n_folds >= 3.",
        )
    return np.asarray(folds)


def cv_summary(
    lambdas: np.ndarray, fold_err: np.ndarray, sizes: np.ndarray, nzero: np.ndarray
) -> Tuple[pd.DataFrame, float, float]:
    """``cv.glmnet``'s table, ``lambda.min`` and ``lambda.1se``."""
    wts = sizes / sizes.sum()
    cvm = wts @ fold_err
    cvsd = np.sqrt(wts @ (fold_err - cvm) ** 2 / (len(sizes) - 1))
    i_min = int(np.argmin(cvm))
    within = cvm <= cvm[i_min] + cvsd[i_min]
    table = pd.DataFrame(
        {
            "lambda": lambdas,
            "cvm": cvm,
            "cvsd": cvsd,
            "cvup": cvm + cvsd,
            "cvlo": cvm - cvsd,
            "nzero": nzero,
        }
    )
    return table, float(lambdas[i_min]), float(lambdas[within].max())


def information_criteria(minus2ll: np.ndarray, df: np.ndarray, n: int) -> pd.DataFrame:
    """AIC, AICc and BIC from ``-2 log L`` and the degrees of freedom."""
    room = n - df - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        aicc = minus2ll + 2.0 * df * n / room
    return pd.DataFrame(
        {
            "aic": minus2ll + 2.0 * df,
            "aicc": np.where(room > 0, aicc, np.inf),
            "bic": minus2ll + np.log(n) * df,
        }
    )


def effective_df(
    Z: np.ndarray, beta: np.ndarray, l2: np.ndarray, w: np.ndarray
) -> float:
    """``1 + tr{(Z_A'WZ_A/n + L2)^-1 Z_A'WZ_A/n}`` over the active set ``A``:
    the number of non-zero coefficients plus one when there is no ridge
    term. ``Z`` and ``beta`` are on the scale the penalty applies to."""
    act = np.flatnonzero(beta)
    if not act.size:
        return 1.0
    if not np.any(l2[act] > 0):
        return float(1 + act.size)
    ZA = Z[:, act]
    ZA = ZA - (w @ ZA) / w.sum()
    G = (ZA * w[:, None]).T @ ZA / len(w)
    return 1.0 + float(np.trace(np.linalg.solve(G + np.diag(l2[act]), G)))


class SparsePath:
    """The penalty path of ``glmnet`` on a scipy sparse design, with the
    interface and the conventions of the dense one (``elastic_net._Path``)."""

    def __init__(
        self,
        X: Design,
        y: np.ndarray,
        family: str,
        alpha: float,
        vp: np.ndarray,
        standardize: bool,
        intercept: bool,
        max_iter: int,
        standardize_response: bool = True,
    ) -> None:
        self.d, self.y, self.family = X, y, family
        self.alpha, self.vp, self.intercept = alpha, vp, intercept
        self.converged, self.failed = True, []  # type: bool, List[float]
        self.unit = X.sd if standardize else np.ones(X.p)
        self.ys = 1.0
        if family == "gaussian":
            sdy = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
            if sdy <= 0:
                raise DataInsufficient(
                    "glmnet with a sparse design: the outcome is constant.",
                    recovery_hint="There is nothing to fit.",
                )
            if standardize_response:
                # not centred without an intercept: root mean square
                self.ys = sdy if intercept else float(np.sqrt(np.mean(y**2)))
        self.s = Solver(X, y, family, intercept=intercept, max_iter=max_iter)
        big = np.where(vp > 0, _BIG, 0.0)
        a, b, _ = self.s.null(vp <= 0)
        self.a_inf, self.b_inf, _ = self.s.fit(a, b, alpha * big, (1.0 - alpha) * big)
        g = np.abs(self.s.gradient(self.s.eta(self.a_inf, self.b_inf)))
        cost = np.where(X.sd > 0, vp * self.unit, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(cost > 0, g / cost, 0.0)
        self.lambda_max = float(ratio.max() / max(alpha, 1e-3))
        if intercept:
            mean = np.full(X.n, float(y.mean()))
        else:
            mean = np.full(X.n, 0.0 if family == "gaussian" else 0.5)
        if family == "binomial":
            with np.errstate(divide="ignore"):
                mean = np.log(mean / (1 - mean))
        self.null_total = deviance(y, mean, family)
        scale = self.ys**2 if family == "gaussian" else 1.0
        self.null_dev = self.null_total / X.n / scale

    def fit(self, lambdas: np.ndarray, auto: bool) -> Dict[str, np.ndarray]:
        a, b = self.a_inf, self.b_inf.copy()
        A: List[float] = []
        B: List[np.ndarray] = []
        devs: List[float] = []
        for k, lam in enumerate(lambdas):
            if not (auto and k == 0):
                l1 = lam * self.alpha * self.vp * self.unit
                l2 = lam / self.ys * (1.0 - self.alpha) * self.vp * self.unit**2
                a, b, ok = self.s.fit(a, b, l1, l2)
                if not ok:
                    self.converged = False
                    self.failed.append(float(lam))
            dev = deviance(self.y, self.s.eta(a, b), self.family)
            devs.append(1.0 - dev / self.null_total)
            A.append(a)
            B.append(b.copy())
            if auto and k >= 4:
                gain = devs[-1] - devs[-2]
                floor = 1e-5 * devs[-1] if self.family == "gaussian" else 1e-5
                if devs[-1] > 0.999 or gain < floor:
                    break
        return {"a0": np.array(A), "beta": np.array(B), "dev": np.array(devs)}
