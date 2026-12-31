"""Mixed-frequency vector autoregression in stacked form (Ghysels 2016)."""

from __future__ import annotations

import warnings
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility
from .var import VARResult, var

__all__ = ["mfvar", "MFVARResult"]

_WHO = "sp.mfvar"
_MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


class MFVARResult(VARResult):
    """Fit of :func:`statspai.mfvar`: the VAR of the stacked vector, with
    every method of :class:`~statspai.timeseries.var.VARResult`.

    Attributes
    ----------
    ratio : int
        High-frequency periods per low-frequency period.
    high, low : list of str
        The original series.
    stacked : pandas.DataFrame
        The low-frequency panel the VAR is fitted to: ``x_1, ..., x_m`` for
        a high-frequency ``x``, then the low-frequency series.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, y = rng.normal(size=300), rng.normal(size=100)
    >>> fit = sp.mfvar(pd.DataFrame({"x": x}), pd.DataFrame({"y": y}), ratio=3)
    >>> fit.var_names
    ['x_1', 'x_2', 'x_3', 'y']
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("ghysels2016macroeconomics",)

    ratio: int
    high: List[str]
    low: List[str]
    stacked: pd.DataFrame

    def _columns(self, names: Any, what: str) -> List[str]:
        names = [names] if isinstance(names, str) else list(names)
        out: List[str] = []
        for v in names:
            if v in self.high:
                out += [f"{v}_{j}" for j in range(1, self.ratio + 1)]
            elif v in self.low:
                out.append(v)
            else:
                raise MethodIncompatibility(
                    f"MFVARResult.mixed_granger: {what}={v!r} is not a series "
                    "of the model.",
                    recovery_hint=f"One of {self.high + self.low}.",
                )
        return out

    def mixed_granger(self, causing: Any, caused: Any) -> Dict[str, Any]:
        """Granger causality between series of either frequency.

        Wald test that every lag of every sub-period of ``causing`` has zero
        coefficients in every equation of ``caused``.

        Parameters
        ----------
        causing, caused : str or list of str
            Original names; a high-frequency name stands for all its
            sub-periods.

        Returns
        -------
        dict
            ``statistic``, ``df``, ``pvalue``, ``causing``, ``caused``. The
            reference distribution is chi-squared; with many sub-periods and
            few low-frequency periods it rejects too often.
        """
        source, target = self._columns(causing, "causing"), self._columns(
            caused, "caused"
        )
        if set(source) & set(target):
            raise MethodIncompatibility(
                "MFVARResult.mixed_granger: causing and caused overlap.",
                recovery_hint="Name disjoint sets of series.",
            )
        V = self.vcov
        assert V is not None
        pick = [
            f"{eq}:L{lag}.{v}"
            for eq in target
            for lag in range(1, self.lags + 1)
            for v in source
        ]
        b = self.params[pick].to_numpy()
        stat = float(b @ np.linalg.solve(V.loc[pick, pick].to_numpy(), b))
        return {
            "statistic": stat,
            "df": len(pick),
            "pvalue": float(stats.chi2.sf(stat, len(pick))),
            "causing": causing,
            "caused": caused,
        }

    def mixed_irf(
        self, shock: str, periods: int = 8, orthogonal: bool = True
    ) -> pd.DataFrame:
        """Responses to one innovation, high-frequency series in their own
        time.

        Parameters
        ----------
        shock : str
            Element of the stacked vector, e.g. ``'x_2'`` (the innovation of
            ``x`` in the second sub-period) or a low-frequency series.
        periods : int, default 8
            Low-frequency periods.
        orthogonal : bool, default True
            Cholesky factor in the order of the stacked vector.

        Returns
        -------
        pandas.DataFrame
            ``response``, ``period`` (low-frequency), ``subperiod`` (0 for a
            low-frequency series), ``step`` (time since the start of the
            period of the shock, in high-frequency units) and ``irf``.
        """
        if shock not in self.var_names:
            raise MethodIncompatibility(
                f"MFVARResult.mixed_irf: shock={shock!r} is not in the stacked "
                "vector.",
                recovery_hint=f"One of {self.var_names}.",
            )
        paths = self.irf(periods=periods, impulse=shock, orthogonal=orthogonal)["irf"]
        rows = []
        for v in self.high + self.low:
            parts = self._columns(v, "response")
            for s in range(periods + 1):
                for j, part in enumerate(parts, start=1):
                    sub = j if v in self.high else 0
                    step = s * self.ratio + (j if v in self.high else self.ratio)
                    value = float(paths[f"{shock} -> {part}"][s])
                    rows.append((v, s, sub, step, value))
        return pd.DataFrame(
            rows, columns=["response", "period", "subperiod", "step", "irf"]
        )


def _frame(data: Any, columns: Optional[Sequence[str]], what: str) -> pd.DataFrame:
    if isinstance(data, pd.Series):
        data = data.to_frame(name=data.name if data.name is not None else what)
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{_WHO}: {what} must be a DataFrame or a Series, got "
            f"{type(data).__name__}.",
            recovery_hint="One column per series, in time order.",
        )
    if columns is not None:
        columns = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in columns if c not in data.columns]
        if missing:
            raise MethodIncompatibility(
                f"{_WHO}: {what} has no column(s) {missing}.",
                recovery_hint="Check the names.",
            )
        data = data[columns]
    else:
        data = data.select_dtypes(include=[np.number])
    if data.shape[1] == 0:
        raise MethodIncompatibility(
            f"{_WHO}: {what} has no numeric column.", recovery_hint="Check dtypes."
        )
    return data.rename(columns=str)


def _periods(index: pd.Index) -> Optional[pd.PeriodIndex]:
    if isinstance(index, pd.PeriodIndex):
        return index
    if isinstance(index, pd.DatetimeIndex) and len(index) > 2:
        rule = _inferred_rule(index)
        if rule is not None:
            return index.to_period(rule)
    return None


def _inferred_rule(index: pd.DatetimeIndex) -> Optional[str]:
    """Period frequency of regular time stamps, at the start or the end of
    the periods: ``QS-FEB`` (from February) is ``Q-JAN``."""
    with warnings.catch_warnings():
        # pandas 3 announces that a later version returns an offset
        warnings.simplefilter("ignore")
        freq = pd.infer_freq(index)
    if freq is None:
        return None
    base, _, anchor = str(getattr(freq, "freqstr", freq)).partition("-")
    if not base.lstrip("0123456789").startswith(("Q", "Y", "A", "M", "W", "B")):
        return base
    if base.endswith("S") and anchor:
        anchor = _MONTHS[_MONTHS.index(anchor) - 1]
    base = base.rstrip("SE")
    if base == "Q" and anchor:
        # Q-SEP and Q-DEC cut the same quarters but label them differently;
        # pandas 2 calls quarter starts QS-OCT (Q-SEP), pandas 3 QS-JAN
        # (Q-DEC). Name them by the calendar: OCT, NOV or DEC year ends
        anchor = _MONTHS[9 + _MONTHS.index(anchor) % 3]
    return f"{base}-{anchor}" if anchor else base


def _align(
    high: pd.DataFrame, low: pd.DataFrame, ratio: Optional[int]
) -> Tuple[np.ndarray, pd.DataFrame, int]:
    """``(T, m, n_high)`` values of the high-frequency series by low period,
    and the matching rows of ``low``."""
    dated = [
        isinstance(f.index, (pd.DatetimeIndex, pd.PeriodIndex)) for f in (high, low)
    ]
    if all(dated):
        low_p = _periods(low.index)
        if low_p is None:
            raise MethodIncompatibility(
                f"{_WHO}: the frequency of the index of low is not regular.",
                recovery_hint="Use a PeriodIndex, e.g. low.index.to_period('Q').",
            )
        if isinstance(high.index, pd.PeriodIndex):
            at = high.index.asfreq(low_p.freq)
        else:
            at = high.index.to_period(low_p.freq)
        if not high.index.is_monotonic_increasing or not low_p.is_monotonic_increasing:
            raise MethodIncompatibility(
                f"{_WHO}: the data are not in time order.",
                recovery_hint="Sort both frames by their index.",
            )
        count = pd.Series(1, index=at).groupby(level=0).sum()
        m = int(count.mode().iloc[0]) if ratio is None else int(ratio)
        full = [i for i, q in enumerate(low_p) if count.get(q, 0) == m]
        if not full or full != list(range(full[0], full[-1] + 1)):
            bad = [str(q) for q in low_p if count.get(q, 0) != m]
            raise MethodIncompatibility(
                f"{_WHO}: low periods {bad[:5]} do not have {m} high-frequency "
                "observations.",
                recovery_hint="Every low-frequency period inside the sample "
                "needs the same number; pass ratio= if the count varies "
                "because of missing dates.",
            )
        low = low.iloc[full]
        keep = np.asarray(at.isin(low_p[full]))
        values = high.to_numpy(dtype=float)[keep]
    else:
        m = int(ratio) if ratio is not None else len(high) // max(len(low), 1)
        if m < 1 or len(high) != m * len(low):
            raise MethodIncompatibility(
                f"{_WHO}: {len(high)} high-frequency rows do not match "
                f"{len(low)} low-frequency rows"
                + (f" at ratio={ratio}." if ratio is not None else "."),
                recovery_hint="Without date indexes the rows are matched by "
                "position: len(high) must be ratio * len(low).",
            )
        values = high.to_numpy(dtype=float)
    if m < 2:
        raise MethodIncompatibility(
            f"{_WHO}: the two frequencies are the same (ratio {m}).",
            recovery_hint="Use sp.var.",
        )
    return values.reshape(len(low), m, -1), low, m


def mfvar(
    high: Union[pd.DataFrame, pd.Series],
    low: Union[pd.DataFrame, pd.Series],
    lags: int = 1,
    *,
    ratio: Optional[int] = None,
    high_vars: Optional[Sequence[str]] = None,
    low_vars: Optional[Sequence[str]] = None,
    order: str = "low_last",
    trend: str = "c",
    alpha: float = 0.05,
    se_df: str = "stata",
) -> MFVARResult:
    """Mixed-frequency VAR: series sampled at two frequencies in one system,
    in the stacked, observation-driven form of Ghysels.

    The ``m`` high-frequency observations inside each low-frequency period
    are separate variables of a low-frequency VAR, ``(x_{t,1}, ..., x_{t,m},
    y_t)``. Nothing is aggregated and there is no latent process: the model
    is estimated by least squares, and impulse responses, variance
    decompositions and tests are those of a VAR.

    Parameters
    ----------
    high : DataFrame or Series
        High-frequency series, e.g. monthly.
    low : DataFrame or Series
        Low-frequency series, e.g. quarterly. With date or period indexes on
        both, each low-frequency period is matched with its high-frequency
        observations and incomplete periods at the ends are dropped;
        otherwise the rows are matched by position.
    lags : int, default 1
        Low-frequency lags.
    ratio : int, optional
        High-frequency observations per low-frequency period (3 for months
        in a quarter). Inferred by default.
    high_vars, low_vars : sequence of str, optional
        Columns to use; default all numeric ones.
    order : {'low_last', 'low_first'}, default 'low_last'
        Position of the low-frequency series in the stacked vector, which
        fixes the Cholesky ordering. ``'low_last'`` lets them respond to the
        shocks of all sub-periods of the same period.
    trend : {'c', 'ct', 'n'}, default 'c'
    alpha : float, default 0.05
    se_df : {'stata', 'ml', 'r', 'unbiased'}, default 'stata'
        As in :func:`statspai.var`.

    Returns
    -------
    MFVARResult

    Notes
    -----
    Each equation has ``lags * (m * n_high + n_low)`` slopes, so the number
    of parameters grows with the square of ``m``. For daily data within a
    quarter use :func:`statspai.midas`. With several high-frequency series
    the stacked vector runs over the sub-periods of the first series, then
    of the second: for a Cholesky ordering by calendar time, reorder the
    columns of ``.stacked`` and call :func:`statspai.var`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> month = pd.period_range("1990-01", periods=360, freq="M")
    >>> quarter = pd.period_range("1990Q1", periods=120, freq="Q")
    >>> x = rng.normal(size=360)
    >>> y = np.r_[0.0, 0.8 * x[2:-3:3]] + 0.3 * rng.normal(size=120)
    >>> fit = sp.mfvar(pd.Series(x, month, name="x"), pd.Series(y, quarter, name="y"))
    >>> z = (fit.params["y:L1.x_3"] - 0.8) / fit.std_errors["y:L1.x_3"]
    >>> bool(abs(z) < 3)
    True
    >>> fit.mixed_granger("x", "y")["pvalue"] < 1e-6
    True

    References
    ----------
    [@ghysels2016macroeconomics]
    """
    hi, lo = _frame(high, high_vars, "high"), _frame(low, low_vars, "low")
    if set(hi.columns) & set(lo.columns):
        raise MethodIncompatibility(
            f"{_WHO}: high and low share the column(s) "
            f"{sorted(set(hi.columns) & set(lo.columns))}.",
            recovery_hint="Rename one of them.",
        )
    if ratio is not None and (isinstance(ratio, bool) or int(ratio) != ratio):
        raise MethodIncompatibility(
            f"{_WHO}: ratio must be an integer, got {ratio!r}.",
            recovery_hint="ratio=3 for months in a quarter.",
        )
    if order not in ("low_last", "low_first"):
        raise MethodIncompatibility(
            f"{_WHO}: order must be 'low_last' or 'low_first', got {order!r}.",
            recovery_hint="Use 'low_last'.",
        )
    blocks, lo, m = _align(hi, lo, ratio)
    high_names, low_names = list(hi.columns), list(lo.columns)
    wide = {
        f"{v}_{j + 1}": blocks[:, j, i]
        for i, v in enumerate(high_names)
        for j in range(m)
    }
    clash = sorted(set(wide) & set(low_names))
    if clash:
        raise MethodIncompatibility(
            f"{_WHO}: the stacked names {clash} are also low-frequency series.",
            recovery_hint="Rename them.",
        )
    part_h = pd.DataFrame(wide, index=lo.index)
    parts = [part_h, lo] if order == "low_last" else [lo, part_h]
    stacked = pd.concat(parts, axis=1)
    k = stacked.shape[1]
    if len(stacked) - int(lags) <= k * int(lags) + 2:
        raise DataInsufficient(
            f"{_WHO}: {len(stacked)} low-frequency periods are too few for "
            f"{k} stacked variables with {lags} lag(s).",
            recovery_hint="Lower lags, use fewer high-frequency series, or "
            "sp.midas.",
        )
    fit = var(
        stacked,
        variables=list(stacked.columns),
        lags=lags,
        trend=trend,
        alpha=alpha,
        se_df=se_df,
    )
    out = MFVARResult.__new__(MFVARResult)
    out.__dict__.update(fit.__dict__)
    out.ratio, out.high, out.low = m, high_names, low_names
    out.stacked = stacked
    return out
