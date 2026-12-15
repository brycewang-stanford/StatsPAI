"""``sp.glmnet(family="multinomial")``: path, cross-validation and result.

Conventions of ``glmnet`` (GPL; used as a black box): one coefficient per
class and predictor without a reference class, the intercepts centred to add
up to zero, an ungrouped penalty ``sum_jk |b_jk|`` or a grouped one
``sum_j ||b_j.||`` without a factor for the number of classes, and the
binomial rule for the end of the automatic path.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _multinomial_cd as _mn
from ._glmnet_cv import (
    IC_RULES,
    cv_summary,
    fold_labels,
    information_criteria,
    penalty_factors,
    user_lambdas,
)

_BIG = 9.9e35
_PMIN = 1e-5


class MultinomialPath:
    """One penalty path on one sample; ``y`` holds class codes ``0..K-1``."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        K: int,
        alpha: float,
        vp: np.ndarray,
        standardize: bool,
        intercept: bool,
        grouped: bool,
        tol: float,
        max_iter: int,
    ) -> None:
        self.y, self.K, self.alpha, self.vp = y, K, alpha, vp
        self.intercept, self.grouped = intercept, grouped
        self.tol, self.max_iter = tol, max_iter
        n, p = X.shape
        centre = X.mean(axis=0)
        sd = np.sqrt(np.mean((X - centre) ** 2, axis=0))
        rms = np.sqrt(np.mean(X**2, axis=0))
        self.const = sd <= 1e-7 * np.maximum(rms, 1e-300)
        self.mean = centre if intercept else np.zeros(p)
        scale = sd if standardize else np.ones(p)
        self.sd = np.where(self.const, 1.0, scale)
        Z = (X - self.mean) / self.sd
        Z[:, self.const] = 0.0
        self.Z = np.asfortranarray(Z)
        self.converged = True
        self.failed: List[float] = []
        big = np.where(vp > 0, _BIG, 0.0)
        share = np.bincount(y, minlength=K) / n
        a = np.log(share) if intercept else np.zeros(K)
        self.a_inf, self.B_inf, _ = self._solve(
            a, np.zeros((p, K)), alpha * big, (1.0 - alpha) * big
        )
        eta = self.a_inf + self.Z @ self.B_inf
        null = np.tile(a, (n, 1))
        self.null_dev = -2.0 * _mn.log_likelihood(null, y)
        P = np.empty((n, K))
        _mn._probabilities(eta, P)
        P[np.arange(n), y] -= 1.0
        G = self.Z.T @ P / n
        g = np.sqrt((G**2).sum(axis=1)) if grouped else np.abs(G).max(axis=1)
        ratio = np.where(vp > 0, g / np.where(vp > 0, vp, 1.0), 0.0)
        self.lambda_max = float(ratio.max() / max(alpha, 1e-3))

    def _solve(
        self, a: np.ndarray, B: np.ndarray, l1: np.ndarray, l2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        return _mn.solve(
            self.Z,
            self.y,
            a,
            B,
            l1,
            l2,
            self.alpha,
            self.grouped,
            self.intercept,
            self.tol,
            self.max_iter,
        )

    def fit(self, lambdas: np.ndarray, auto: bool) -> Dict[str, np.ndarray]:
        a, B = self.a_inf.copy(), self.B_inf.copy()
        As: List[np.ndarray] = []
        Bs: List[np.ndarray] = []
        devs: List[float] = []
        for k, lam in enumerate(lambdas):
            if not (auto and k == 0):
                pen = float(lam) * self.vp
                a, B, ok = self._solve(a, B, self.alpha * pen, (1 - self.alpha) * pen)
                if not ok:
                    self.converged = False
                    self.failed.append(float(lam))
            ll = _mn.log_likelihood(a + self.Z @ B, self.y)
            devs.append(1.0 + 2.0 * ll / self.null_dev)
            raw = B / self.sd[:, None]
            shift = a - self.mean @ raw
            As.append(shift - shift.mean())
            Bs.append(raw)
            if auto and k >= 4:
                if devs[-1] > 0.999 or devs[-1] - devs[-2] < 1e-5:
                    break
        return {"a0": np.array(As), "beta": np.array(Bs), "dev": np.array(devs)}


def probabilities(eta: np.ndarray) -> np.ndarray:
    e = np.exp(eta - eta.max(axis=-1, keepdims=True))
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


@dataclass
class GlmnetMultinomialResult(ResultProtocolMixin):
    """Result of :func:`glmnet` with ``family="multinomial"``.

    Attributes
    ----------
    params : pandas.DataFrame
        Coefficients at the selected penalty: one row per class, one column
        per predictor. There is no reference class.
    intercept : pandas.Series
        One per class, adding up to zero.
    classes : list
        Outcome values, in the order of the rows.
    penalty, lambda_min, lambda_1se : float
    path : pandas.DataFrame
        ``lambda``, ``df`` (predictors with a non-zero coefficient in some
        class), ``dev_ratio``.
    coefficients : pandas.DataFrame
        The path: one row per penalty, columns ``(class, term)``.
    cv : pandas.DataFrame or None

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.normal(size=(150, 3)), columns=list("abc"))
    >>> d["y"] = (d.a + rng.normal(size=150) > 0) * 1 + (d.b > 0.5) * 1
    >>> fit = sp.glmnet(d, "y", list("abc"), family="multinomial", cv=False)
    >>> fit.params.shape
    (3, 3)
    >>> fit.predict(d).sum(axis=1).round(8).eq(1).all()
    np.True_
    """

    _citation_keys = ("friedman2010regularization",)

    params: pd.DataFrame
    intercept: pd.Series
    classes: List[Any]
    penalty: float
    lambda_min: float
    lambda_1se: float
    path: pd.DataFrame
    coefficients: pd.DataFrame
    cv: Optional[pd.DataFrame]
    alpha: float
    type_multinomial: str
    x: List[str]
    n_obs: int
    family: str = "multinomial"
    model_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_nonzero(self) -> int:
        """Predictors with a non-zero coefficient in at least one class."""
        return int((self.params != 0).any().sum())

    def coef(self, s: Union[None, str, float] = None) -> pd.DataFrame:
        """Coefficients at ``s`` (``'lambda.min'``, ``'lambda.1se'``, a
        penalty on the path, or the selected one): one row per class,
        ``intercept`` first."""
        if s is None:
            lam = self.penalty
        elif isinstance(s, str):
            key = s.replace(".", "_").lower()
            if key not in ("lambda_min", "lambda_1se"):
                raise MethodIncompatibility(
                    f"glmnet: s must be 'lambda.min', 'lambda.1se' or a "
                    f"penalty on the path, got {s!r}.",
                    recovery_hint="Use s='lambda.min'.",
                )
            lam = getattr(self, key)
        else:
            lam = float(s)
        lams = self.path["lambda"].to_numpy()
        i = int(np.argmin(np.abs(lams - lam)))
        if not abs(lams[i] - lam) <= 1e-8 * max(abs(lam), 1e-300):
            raise MethodIncompatibility(
                f"glmnet: {s!r} is not a penalty on the fitted path.",
                recovery_hint="Cross-validate, or refit with lambda_=[...].",
            )
        row = self.coefficients.iloc[i].to_numpy()
        return pd.DataFrame(
            row.reshape(len(self.classes), -1),
            index=pd.Index(self.classes, name="class"),
            columns=["intercept", *self.x],
        )

    @accepts_frames
    def predict(
        self, data: Any, s: Union[None, str, float] = None, type: str = "response"
    ) -> Any:
        """Class probabilities as a DataFrame (``type='response'``), linear
        indices (``'link'``) or the most likely class (``'class'``)."""
        from .gamma_lasso import predictor_matrix

        if type not in ("response", "link", "class"):
            raise MethodIncompatibility(
                "glmnet: type must be 'response', 'link' or 'class'."
            )
        c = self.coef(s).to_numpy()
        M = predictor_matrix(data, self.x, "glmnet")
        eta = c[:, 0] + np.asarray(M @ c[:, 1:].T)
        if type == "class":
            return np.asarray(self.classes)[eta.argmax(axis=1)]
        index = data.index if isinstance(data, pd.DataFrame) else None
        out = eta if type == "link" else probabilities(eta)
        return pd.DataFrame(out, columns=self.classes, index=index)

    def summary(self) -> str:
        lines = [
            f"glmnet: multinomial, {self.type_multinomial}, alpha = {self.alpha:g}",
            "-" * 56,
            f"Observations      : {self.n_obs}",
            f"Classes           : {', '.join(map(str, self.classes))}",
            f"Predictors        : {len(self.x)}",
            f"Penalties on path : {len(self.path)}",
        ]
        if self.cv is not None:
            lines += [
                f"lambda.min        : {self.lambda_min:.6g}",
                f"lambda.1se        : {self.lambda_1se:.6g}",
            ]
        used = self.params.columns[(self.params != 0).any().to_numpy()]
        lines += [
            f"Selected lambda   : {self.penalty:.6g}"
            f"  ({self.model_info.get('rule', '')})",
            f"Predictors kept   : {len(used)}",
            "",
            self.params[used].T.round(5).to_string(),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def class_codes(values: pd.Series) -> Tuple[np.ndarray, List[Any]]:
    """Codes and labels of the outcome: the declared order of a categorical,
    sorted values otherwise (as a factor in R)."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        used = values.cat.remove_unused_categories()
        return used.cat.codes.to_numpy().astype(np.int64), list(used.cat.categories)
    codes, labels = pd.factorize(values, sort=True)
    return codes.astype(np.int64), list(labels)


def check_classes(codes: np.ndarray, K: int, where: str) -> None:
    counts = np.bincount(codes, minlength=K)
    if K < 2 or counts.min() < 1:
        raise DataInsufficient(
            f"glmnet: the multinomial outcome has an empty class in {where}.",
            recovery_hint="Use fewer folds, stratified fold labels, or merge "
            "rare classes.",
        )


def fold_errors(
    path: MultinomialPath,
    X: np.ndarray,
    codes: np.ndarray,
    lambdas: np.ndarray,
    own: Optional[np.ndarray],
) -> np.ndarray:
    """Mean multinomial deviance of held-out rows at each of ``lambdas``.
    ``own`` is the fold's automatic path, read at ``lambdas`` by linear
    interpolation as ``cv.glmnet`` does; ``None`` fits ``lambdas`` itself."""
    if own is None:
        out = path.fit(lambdas, auto=False)
        a0, B = out["a0"], out["beta"]
    else:
        out = path.fit(own, auto=True)
        grid = own[: len(out["dev"])][::-1]
        at = np.interp(lambdas, grid, np.arange(len(grid), dtype=float))
        lo = np.minimum(np.floor(at).astype(int), len(grid) - 1)
        hi = np.minimum(lo + 1, len(grid) - 1)
        f = at - lo
        a_up, B_up = out["a0"][::-1], out["beta"][::-1]
        a0 = a_up[lo] + f[:, None] * (a_up[hi] - a_up[lo])
        B = B_up[lo] + f[:, None, None] * (B_up[hi] - B_up[lo])
    err = np.empty(len(lambdas))
    for t in range(len(lambdas)):
        prob = np.clip(probabilities(a0[t] + X @ B[t]), _PMIN, 1 - _PMIN)
        err[t] = -2.0 * np.mean(np.log(prob[np.arange(len(codes)), codes]))
    return err


def coefficient_table(
    fit: Dict[str, np.ndarray], classes: Sequence[Any], x: Sequence[str]
) -> pd.DataFrame:
    T, p, K = fit["beta"].shape
    block = np.concatenate([fit["a0"][:, :, None], fit["beta"].swapaxes(1, 2)], axis=2)
    cols = pd.MultiIndex.from_product([list(classes), ["intercept", *x]])
    return pd.DataFrame(block.reshape(T, K * (p + 1)), columns=cols)


def fit_multinomial(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    *,
    alpha: float,
    lambda_: Any,
    penalty_factor: Any,
    cv: bool,
    n_folds: int,
    foldid: Any,
    rule: str,
    n_lambda: int,
    lambda_min_ratio: Optional[float],
    standardize: bool,
    intercept: bool,
    seed: Optional[int],
    max_iter: int,
    grouped: bool,
) -> GlmnetMultinomialResult:
    """The multinomial branch of :func:`glmnet`."""
    if not x:
        raise MethodIncompatibility(
            "glmnet(family='multinomial'): at least one predictor is required."
        )
    check_columns(
        data,
        {"y": y, "x": x, "foldid": foldid if isinstance(foldid, str) else None},
        function="glmnet",
    )
    keep = data[[y, *x]].notna().all(axis=1).to_numpy()
    df = data.loc[keep]
    try:
        X = df[x].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            "glmnet: the predictors must be numeric.",
            recovery_hint="Encode categorical predictors as indicators.",
        ) from exc
    n, p = X.shape
    codes, classes = class_codes(df[y])
    K = len(classes)
    if K > 100:
        raise MethodIncompatibility(
            f"glmnet: the multinomial outcome has {K} distinct values; is it "
            "continuous?",
            recovery_hint="For text counts use sp.dmr.",
        )
    check_classes(codes, K, "the sample")
    vp = np.ones(p) if penalty_factor is None else penalty_factors(penalty_factor, p)

    def path_of(rows: Any) -> MultinomialPath:
        return MultinomialPath(
            X[rows],
            codes[rows],
            K,
            alpha,
            vp,
            standardize,
            intercept,
            grouped,
            1e-9,
            max_iter,
        )

    full = path_of(slice(None))
    ratio = (
        float(lambda_min_ratio)
        if lambda_min_ratio is not None
        else (1e-4 if n > p else 1e-2)
    )
    steps = np.exp(np.linspace(0.0, np.log(ratio), int(n_lambda)))
    auto = lambda_ is None
    lambdas = full.lambda_max * steps if auto else user_lambdas(lambda_)
    fit = full.fit(lambdas, auto=auto)
    k = len(fit["dev"])
    lambdas = lambdas[:k]
    converged = full.converged
    live = fit["beta"] != 0
    nzero = live.any(axis=2).sum(axis=1)
    path = pd.DataFrame({"lambda": lambdas, "df": nzero, "dev_ratio": fit["dev"]})
    cv_table: Optional[pd.DataFrame] = None
    lam_min = lam_1se = float("nan")
    if cv and k > 1:
        folds = fold_labels(foldid, data, keep, n, n_folds, seed)
        sizes = np.bincount(folds).astype(float)
        errs = np.empty((len(sizes), k))
        for f in range(len(sizes)):
            test = folds == f
            check_classes(codes[~test], K, "a training fold")
            sub = path_of(~test)
            own = sub.lambda_max * steps if auto else None
            errs[f] = fold_errors(sub, X[test], codes[test], lambdas, own)
            converged = converged and sub.converged
        cv_table, lam_min, lam_1se = cv_summary(lambdas, errs, sizes, nzero)
    if rule in IC_RULES:
        if alpha < 1.0 or grouped:
            raise MethodIncompatibility(
                "glmnet: information criteria for the multinomial model need "
                "the plain lasso (alpha=1, type_multinomial='ungrouped').",
                recovery_hint="Use cross-validation: rule='min'.",
            )
        dfs = live.sum(axis=(1, 2)) + float(K - 1 if intercept else 0)
        ic = information_criteria(n * full.null_dev * (1.0 - fit["dev"]), dfs, n)
        path = pd.concat([path.assign(df_ic=dfs), ic], axis=1)
        chosen, how = float(lambdas[int(np.argmin(ic[rule]))]), rule
    elif cv_table is None:
        chosen, how = float(lambdas[-1]), "last penalty of the path"
    elif rule == "min":
        chosen, how = lam_min, "lambda.min"
    else:
        chosen, how = lam_1se, "lambda.1se"
    if not converged:
        warnings.warn(
            "glmnet: the multinomial fit did not converge at some penalty; "
            "raise max_iter or drop the smallest penalties.",
            ConvergenceWarning,
            stacklevel=4,
        )
    i = int(np.argmin(np.abs(lambdas - chosen)))
    label = pd.Index(classes, name="class")
    return GlmnetMultinomialResult(
        params=pd.DataFrame(fit["beta"][i].T, index=label, columns=x),
        intercept=pd.Series(fit["a0"][i], index=label),
        classes=classes,
        penalty=chosen,
        lambda_min=lam_min,
        lambda_1se=lam_1se,
        path=path,
        coefficients=coefficient_table(fit, classes, x),
        cv=cv_table,
        alpha=alpha,
        type_multinomial="grouped" if grouped else "ungrouped",
        x=list(x),
        n_obs=int(n),
        model_info={
            "rule": how,
            "lambda_max": full.lambda_max,
            "penalty_factor": vp,
            "converged": bool(converged),
            "null_deviance": float(full.null_dev),
            "class_counts": np.bincount(codes, minlength=K).tolist(),
        },
    )
