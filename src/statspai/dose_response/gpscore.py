"""Generalized propensity score of a continuous treatment and its balance.

The normal model of Hirano and Imbens [@hirano2004propensity]: a transform
``g(T)`` of the treatment is normal with mean ``X b`` and variance
``sigma^2``; the score is the density ``r(t, x) = phi((g(t) - x b) / sigma) /
sigma`` at the observed treatment. Balance is checked as in Bia and Mattei
[@bia2008stata]: the treatment range is cut into intervals, the score is
evaluated at one dose per interval for every unit, and within blocks of that
score the covariates of the units inside and outside the interval are
compared. Conventions were settled by running Stata ``gpscore`` (st0150_4)
as a black box:

* the blocks are cut at the largest score of an interval's own units in each
  of their quantile groups, so units outside the interval whose score exceeds
  all of them are not compared;
* a block's difference is outside minus inside, with the equal-variance
  two-sample standard error;
* blocks are weighted by their number of units over the size of the sample.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import optimize, stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._linalg import lstsq as _lstsq
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility

__all__ = ["gpscore", "GPScoreResult"]

TRANSFORMS: Tuple[str, ...] = ("identity", "log", "lnskew0", "bcskew0", "boxcox")
_SQRT_2PI = float(np.sqrt(2.0 * np.pi))


def _quantile(x: np.ndarray, j: int, q: int) -> float:
    """Stata quantile ``j / q``: the mean of two order statistics at a jump."""
    s = np.sort(x)
    i, rest = divmod(len(s) * j, q)
    if rest == 0 and i > 0:
        return float((s[i - 1] + s[min(i, len(s) - 1)]) / 2)
    return float(s[i])


def _boxcox(t: np.ndarray, lam: float) -> np.ndarray:
    if abs(lam) < 1e-10:
        return np.asarray(np.log(t))
    return np.asarray(np.expm1(lam * np.log(t)) / lam)


def _root_of_skewness(
    fn: Callable[[float], np.ndarray], lo: float, hi: float, name: str
) -> float:
    def skew(p: float) -> float:
        return float(stats.skew(fn(p)))

    if skew(lo) * skew(hi) > 0:
        raise MethodIncompatibility(
            f"gpscore: transform={name!r} finds no parameter with zero skewness.",
            recovery_hint="Use transform='log' or 'boxcox'.",
        )
    return float(optimize.brentq(skew, lo, hi, xtol=1e-12))


def fit_transform(
    t: np.ndarray, A: np.ndarray, transform: str
) -> Tuple[Callable[[np.ndarray], np.ndarray], Dict[str, float]]:
    """The treatment transform and its estimated parameter."""
    if transform == "identity":
        return (lambda v: np.asarray(v, dtype=float)), {}
    if transform == "lnskew0":
        sign = 1.0 if stats.skew(t) >= 0 else -1.0
        s = sign * t
        spread = float(s.max() - s.min())
        k = _root_of_skewness(
            lambda p: np.log(s - s.min() + spread * np.exp(p)),
            np.log(1e-6),
            np.log(1e3),
            transform,
        )
        shift = float(s.min() - spread * np.exp(k))
        return (
            lambda v: np.log(sign * np.asarray(v, dtype=float) - shift),
            {"k": shift, "sign": sign},
        )
    if np.any(t <= 0):
        raise MethodIncompatibility(
            f"gpscore: transform={transform!r} needs a positive treatment; "
            f"{int((t <= 0).sum())} values are zero or negative.",
            recovery_hint="Use transform='identity' or 'lnskew0', or restrict the "
            "sample to treated units.",
        )
    if transform == "log":
        return (lambda v: np.log(np.asarray(v, dtype=float))), {}
    if transform == "bcskew0":
        lam = _root_of_skewness(lambda p: _boxcox(t, p), -3.0, 3.0, transform)
    else:
        scale = float(np.exp(np.mean(np.log(t))))
        Q = np.linalg.qr(A)[0]

        def profile(p: float) -> float:
            z = _boxcox(t / scale, p)
            e = z - Q @ (Q.T @ z)
            return float(np.log(e @ e))

        found = optimize.minimize_scalar(
            profile, bounds=(-5.0, 5.0), method="bounded", options={"xatol": 1e-10}
        )
        lam = float(found.x)
    return (lambda v: _boxcox(np.asarray(v, dtype=float), lam)), {"lambda": lam}


class NormalGPS:
    """Maximum-likelihood normal model of ``g(T)`` given ``X``."""

    def __init__(
        self, t: np.ndarray, X: np.ndarray, transform: str, sd: str = "ml"
    ) -> None:
        n = len(t)
        self.A = np.column_stack([np.ones(n), X])
        k = self.A.shape[1]
        if n <= k + 1:
            raise DataInsufficient(
                f"gpscore: {n} rows for {k} coefficients.",
                recovery_hint="Use fewer covariates or more data.",
            )
        self.g, self.transform_params = fit_transform(t, self.A, transform)
        z = self.g(t)
        beta, _, rank, _ = _lstsq(self.A, z, rcond=None)
        if rank < k:
            raise MethodIncompatibility(
                "gpscore: the covariates are collinear.",
                recovery_hint="Drop the redundant covariate (a full set of "
                "dummies next to the constant, or a repeated column).",
                diagnostics={"rank": int(rank), "columns": k},
            )
        self.beta = beta
        self.fitted = self.A @ beta
        self.z = z
        self.resid = z - self.fitted
        #: RSS / n is multiplied by this (1 for maximum likelihood).
        self.inflate = n / (n - k) if sd == "unbiased" else 1.0
        self.sigma = float(np.sqrt(self.inflate * np.mean(self.resid**2)))
        if self.sigma <= 1e-10 * max(float(np.abs(z).max()), 1e-300):
            raise MethodIncompatibility(
                "gpscore: the covariates determine the treatment exactly, so its "
                "conditional density does not exist.",
                recovery_hint="Remove the covariate that is a function of the "
                "treatment.",
            )

    def density(self, dose: Union[float, np.ndarray]) -> np.ndarray:
        """Score ``r(dose, X_i)`` of every unit (a dose per unit if an array)."""
        u = (self.g(np.asarray(dose, dtype=float)) - self.fitted) / self.sigma
        return np.asarray(np.exp(-0.5 * u**2) / (self.sigma * _SQRT_2PI))


def _pooled(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Difference of means ``b - a`` and its equal-variance squared error."""
    na, nb = len(a), len(b)
    dof = na + nb - 2
    if dof < 1:
        return b.mean(axis=0) - a.mean(axis=0), np.zeros(a.shape[1])
    ss = ((a - a.mean(axis=0)) ** 2).sum(axis=0) + ((b - b.mean(axis=0)) ** 2).sum(
        axis=0
    )
    return b.mean(axis=0) - a.mean(axis=0), ss / dof * (1 / na + 1 / nb)


def _balance(
    t: np.ndarray,
    M: np.ndarray,
    names: List[str],
    model: NormalGPS,
    cuts: Sequence[float],
    index: Union[str, float],
    q: int,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Adjusted and raw comparisons for every interval and covariate."""
    n = len(t)
    member = np.searchsorted(np.asarray(cuts, dtype=float), t, side="left")
    rows, intervals = [], []
    for j in range(len(cuts) + 1):
        inside = member == j
        n_in = int(inside.sum())
        if n_in < 2 or n_in > n - 2:
            raise DataInsufficient(
                f"gpscore: treatment interval {j + 1} holds {n_in} of {n} units; "
                "each interval and its complement need two.",
                recovery_hint="Choose other cutpoints=.",
            )
        ti = t[inside]
        if index == "mean":
            dose = float(ti.mean())
        else:
            pct = 50.0 if index == "median" else float(index)
            dose = _quantile(ti, int(round(pct * 1000)), 100000)
        r = model.density(np.full(n, dose))
        own = r[inside]
        tops = [float(own[own <= _quantile(own, k, q)].max()) for k in range(1, q)]
        tops.append(float(own.max()))
        block = np.searchsorted(tops, r, side="left")
        diff = np.zeros(M.shape[1])
        var = np.zeros(M.shape[1])
        used = 0
        compared = 0
        for k in range(q):
            a, b = M[(block == k) & inside], M[(block == k) & ~inside]
            if len(a) == 0 or len(b) == 0 or len(a) + len(b) < 3:
                continue
            share = (len(a) + len(b)) / n
            d, v = _pooled(a, b)
            diff += share * d
            var += share**2 * v
            used += 1
            compared += len(a) + len(b)
        raw, raw_var = _pooled(M[inside], M[~inside])
        intervals.append(
            {
                "interval": j + 1,
                "low": float(ti.min()),
                "high": float(ti.max()),
                "n": n_in,
                "dose": dose,
                "blocks_used": used,
                "n_compared": compared,
            }
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            stat = np.where(var > 0, diff / np.sqrt(var), np.nan)
            raw_stat = np.where(raw_var > 0, raw / np.sqrt(raw_var), np.nan)
        for c, name in enumerate(names):
            rows.append(
                (
                    j + 1,
                    name,
                    float(diff[c]) if used else np.nan,
                    float(np.sqrt(var[c])) if used else np.nan,
                    float(stat[c]) if used else np.nan,
                    float(2 * stats.t.sf(abs(stat[c]), n - 2)) if used else np.nan,
                    float(raw[c]),
                    float(raw_stat[c]),
                )
            )
    table = pd.DataFrame(
        rows,
        columns=[
            "interval",
            "variable",
            "difference",
            "std_error",
            "t",
            "pvalue",
            "difference_raw",
            "t_raw",
        ],
    ).set_index(["interval", "variable"])
    return table, intervals


def _normality(resid: np.ndarray, test: str) -> Dict[str, Any]:
    """Test of normal residuals with Stata's program for the same test."""
    frame = pd.DataFrame({"resid": resid})
    if test == "ksmirnov":
        from ..inference.rank_tests import ksmirnov

        scale = (float(resid.mean()), float(resid.std(ddof=1)))
        out = ksmirnov(frame, "resid", cdf="normal", cdf_params=scale)
        return {
            "test": test,
            "statistic": float(out.statistic),
            "pvalue": float(out.pvalue),
        }
    from ..inference.basic_tests import sktest, swilk

    row = (swilk if test == "swilk" else sktest)(frame, ["resid"]).iloc[0]
    stat, p = ("W", "pvalue") if test == "swilk" else ("chi2", "p_chi2")
    return {"test": test, "statistic": float(row[stat]), "pvalue": float(row[p])}


class GPScoreResult(ResultProtocolMixin):
    """Treatment model, generalized propensity score and balance tests.

    Attributes
    ----------
    gps : pandas.Series
        Score at the observed treatment, indexed like the data.
    fitted : pandas.Series
        Fitted mean of the transformed treatment.
    sigma : float
        Maximum-likelihood standard deviation of the transformed treatment.
    params, std_errors : pandas.Series
        Coefficients of the treatment model and their standard errors.
    balance : pandas.DataFrame
        Per treatment interval and covariate: the block-adjusted difference
        (outside minus inside), its standard error, t statistic and p-value,
        and the unadjusted difference with its t statistic.
    intervals : pandas.DataFrame
        Range, size, evaluation dose and number of usable blocks.
    normality : dict
        Test of the normal residuals.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=300)
    >>> df = pd.DataFrame({"t": 0.5 * x + rng.normal(size=300), "x": x})
    >>> res = sp.gpscore(df, "t", ["x"])
    >>> isinstance(res, sp.GPScoreResult)
    True
    >>> bool(abs(res.balance["t"]).max() < abs(res.balance["t_raw"]).max())
    True
    """

    _citation_keys = ("hirano2004propensity", "bia2008stata")

    def __init__(
        self,
        model: NormalGPS,
        names: List[str],
        index: pd.Index,
        t: np.ndarray,
        balance: pd.DataFrame,
        intervals: pd.DataFrame,
        normality: Dict[str, Any],
        info: Dict[str, Any],
    ) -> None:
        self._model = model
        self.gps = pd.Series(model.density(t), index=index, name="gps")
        self.fitted = pd.Series(model.fitted, index=index, name="fitted")
        self.sigma = model.sigma
        terms = ["Intercept"] + names
        self.params = pd.Series(model.beta, index=terms)
        vcov = model.sigma**2 * np.linalg.inv(model.A.T @ model.A)
        self.std_errors = pd.Series(np.sqrt(np.diag(vcov)), index=terms)
        self.balance = balance
        self.intervals = intervals
        self.normality = normality
        self.model_info = info

    def density(self, dose: float) -> pd.Series:
        """Score ``r(dose, X_i)`` of every unit at one dose."""
        return pd.Series(
            self._model.density(np.full(len(self.gps), float(dose))),
            index=self.gps.index,
            name=f"gps({dose:g})",
        )

    def tidy(self) -> pd.DataFrame:  # type: ignore[override]
        """The balance table with its index as ordinary columns."""
        return self.balance.reset_index()

    def summary(self) -> str:
        """Treatment model, normality test and balance, as text."""
        i = self.model_info
        coef = pd.DataFrame({"coef": self.params, "std_err": self.std_errors})
        worst = float(self.balance["t"].abs().max())
        raw = float(self.balance["t_raw"].abs().max())
        return "\n".join(
            [
                "Generalized propensity score (normal model)",
                "=" * 66,
                f"Treatment: {i['treat']} (transform: {i['transform']})   "
                f"N = {i['n_obs']}   sigma = {self.sigma:.6f}",
                coef.to_string(float_format=lambda v: f"{v:.6f}"),
                "",
                f"Normality of the residuals ({self.normality['test']}): "
                f"p = {self.normality['pvalue']:.4f}",
                "",
                "Balance given the score, by treatment interval",
                self.intervals.to_string(
                    index=False, float_format=lambda v: f"{v:.4g}"
                ),
                self.balance.to_string(float_format=lambda v: f"{v:.4f}"),
                f"Largest |t|: {worst:.3f} (unadjusted {raw:.3f})",
            ]
        )


@_expands_categorical("covariates")
def gpscore(
    data: pd.DataFrame,
    treat: str,
    covariates: List[str],
    *,
    transform: str = "identity",
    cutpoints: Optional[Sequence[float]] = None,
    gps_blocks: int = 5,
    index: Union[str, float] = "median",
    balance_covariates: Optional[Sequence[str]] = None,
    normal_test: str = "ksmirnov",
) -> GPScoreResult:
    """Generalized propensity score of a continuous treatment, with balance tests.

    Fits the normal treatment model of Hirano and Imbens
    [@hirano2004propensity] by maximum likelihood, evaluates the score, tests
    the residuals for normality and checks that the covariates are balanced
    across treatment intervals given the score, as Stata ``gpscore``
    [@bia2008stata]. ``sp.dose_response(method="hirano_imbens")`` uses the
    same model for the dose-response curve.

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing treatment or covariate are dropped.
    treat : str
        Continuous treatment.
    covariates : list of str
        Covariates of the treatment model; categorical columns and the terms
        ``'C(g)'``, ``'I(x**2)'``, ``'x:z'`` are expanded.
    transform : {'identity', 'log', 'lnskew0', 'bcskew0', 'boxcox'}
        Function of the treatment that is modelled as normal: itself, its
        log, ``log(T - k)`` or the Box-Cox power with zero skewness, or the
        Box-Cox power that maximises the likelihood given the covariates
        (Stata ``t_transf(ln)``, ``lnskew0``, ``bcskew0``, ``boxcox``). The
        zero-skewness transforms are solved to rounding; Stata stops at a
        skewness near 1e-4, so its scores differ in the fourth digit.
    cutpoints : sequence of float, optional
        Doses that divide the treatment into intervals ``(c1, c2]``. Default:
        the terciles. Stata's ``cutpoints(v)`` cuts at the distinct values of
        ``v``.
    gps_blocks : int, default 5
        Score blocks per interval, at least 2 (``nq_gps()``).
    index : {'median', 'mean'} or float, default 'median'
        Dose of an interval at which the score is evaluated; a number is a
        percentile (``index(p50)``).
    balance_covariates : sequence of str, optional
        Numeric columns to test instead of the covariates of the model
        (``test_varlist()``).
    normal_test : {'ksmirnov', 'swilk', 'sktest'}, default 'ksmirnov'
        Test of the residuals: Kolmogorov-Smirnov with estimated mean and
        variance (its p-value is then conservative), Shapiro-Wilk, or
        skewness and kurtosis.

    Returns
    -------
    GPScoreResult
        ``.gps``, ``.density(dose)``, ``.params``, ``.std_errors``,
        ``.sigma``, ``.balance``, ``.intervals``, ``.normality``,
        ``.summary()``, ``.tidy()``.

    Notes
    -----
    A block without units on both sides is skipped (Stata stops with an
    error); ``.intervals`` reports the blocks used and the number of units
    compared. Units outside an interval whose score is above the largest one
    inside it are never compared, a sign of weak overlap.

    References
    ----------
    [@hirano2004propensity], [@bia2008stata]

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=300)
    >>> df = pd.DataFrame({"t": np.exp(0.5 * x + rng.normal(size=300)), "x": x})
    >>> res = sp.gpscore(df, "t", ["x"], transform="log")
    >>> res.intervals["n"].tolist()
    [100, 100, 100]
    >>> bool(res.normality["pvalue"] > 0.05)
    True
    """
    covariates = list(covariates)
    extra = list(balance_covariates) if balance_covariates is not None else covariates
    check_columns(
        data,
        {"treat": treat, "covariates": covariates, "balance_covariates": extra},
        function="sp.gpscore",
    )
    _check_choices(transform, gps_blocks, normal_test)
    frame = data[list(dict.fromkeys([treat, *covariates, *extra]))].dropna()
    t = frame[treat].to_numpy(dtype=float)
    if len(np.unique(t)) < 10:
        raise MethodIncompatibility(
            f"gpscore: {treat!r} has {len(np.unique(t))} distinct values; the "
            "normal score is for a continuous treatment.",
            recovery_hint="Use sp.tebalance / sp.multi_treatment for a treatment "
            "with a few levels.",
        )
    model = NormalGPS(t, frame[covariates].to_numpy(dtype=float), transform)
    cuts = _cutpoints(t, cutpoints)
    balance, intervals = _balance(
        t, frame[extra].to_numpy(dtype=float), extra, model, cuts, index, gps_blocks
    )
    table = pd.DataFrame(intervals)
    if int(table["blocks_used"].min()) < gps_blocks:
        warnings.warn(
            "gpscore: some score blocks hold units on one side of a treatment "
            "interval only and were skipped "
            f"(blocks used: {table['blocks_used'].tolist()} of {gps_blocks}).",
            AssumptionWarning,
            stacklevel=3,
        )
    info = {
        "treat": treat,
        "covariates": covariates,
        "transform": transform,
        "transform_params": model.transform_params,
        "cutpoints": [float(c) for c in cuts],
        "gps_blocks": gps_blocks,
        "index": index,
        "n_obs": len(t),
        "max_abs_t": float(balance["t"].abs().max()),
        "max_abs_t_raw": float(balance["t_raw"].abs().max()),
    }
    return GPScoreResult(
        model,
        covariates,
        frame.index,
        t,
        balance,
        table,
        _normality(model.resid, normal_test),
        info,
    )


def _check_choices(transform: str, gps_blocks: int, normal_test: str) -> None:
    if transform not in TRANSFORMS:
        raise MethodIncompatibility(
            f"gpscore: transform must be one of {list(TRANSFORMS)}; got "
            f"{transform!r}."
        )
    if normal_test not in ("ksmirnov", "swilk", "sktest"):
        raise MethodIncompatibility(
            "gpscore: normal_test must be 'ksmirnov', 'swilk' or 'sktest'; got "
            f"{normal_test!r}."
        )
    if int(gps_blocks) != gps_blocks or gps_blocks < 2:
        raise MethodIncompatibility(
            f"gpscore: gps_blocks must be an integer of at least 2; got {gps_blocks!r}."
        )


def _cutpoints(t: np.ndarray, cutpoints: Optional[Sequence[float]]) -> List[float]:
    if cutpoints is None:
        return [_quantile(t, 1, 3), _quantile(t, 2, 3)]
    cuts = sorted({float(c) for c in cutpoints})
    if not cuts or cuts[0] < t.min() or cuts[-1] >= t.max():
        raise MethodIncompatibility(
            f"gpscore: cutpoints must lie inside the range of the treatment "
            f"[{t.min():g}, {t.max():g}); got {cuts}."
        )
    return cuts
