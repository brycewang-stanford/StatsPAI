"""``predict`` of the censored-normal regressions (``sp.tobit``, ``sp.intreg``).

The latent outcome is ``y* = x'b + e`` with ``e ~ N(0, sigma^2)`` (``sigma_i
= exp(z_i'g)`` after ``sp.intreg(het=)``). Stata's ``predict`` statistics
are functions of ``x'b`` and ``ln sigma``; their standard errors come from
the delta method on the joint covariance of ``(b, ln sigma)``, which is what
Stata's ``predictnl ..., se()`` and ``margins, predict()`` report.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special

from .._deferred import stats
from .._frame_input import accepts_frames
from ..core._term_names import INTERCEPT
from ..exceptions import MethodIncompatibility, NumericalInstability
from ._limited_dep_result import LimitedDepResult

__all__ = ["CensoredRegResult", "censored_moments"]

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))
_LIMITS = re.compile(r"^(e|ystar|pr)\s*(?:\(\s*([^,()]*?)\s*,\s*([^,()]*?)\s*\))?$")
_WHAT = ("xb", "e", "ystar", "pr", "stdp", "stdf")


def censored_moments(
    m: np.ndarray, s: np.ndarray, a: float, b: float, what: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A statistic of ``y* ~ N(m, s^2)`` with its derivatives.

    ``what`` is ``'pr'`` (``Pr(a < y* < b)``), ``'e'`` (``E(y* | a < y* <
    b)``) or ``'ystar'`` (``E max(a, min(y*, b))``). Returns the value and
    its derivatives in ``m`` and ``ln s``.
    """
    with np.errstate(all="ignore"):
        lo, hi = (a - m) / s, (b - m) / s
        # Pr = Phi(hi) - Phi(lo) = Q(lo) - Q(hi), on the log scale and from
        # the tail the interval lies in, so that limits many sigmas away
        # from x'b do not underflow
        upper = lo > 0
        big = np.where(upper, special.log_ndtr(-lo), special.log_ndtr(hi))
        small = np.where(upper, special.log_ndtr(-hi), special.log_ndtr(lo))
        log_p = big + np.log1p(-np.exp(small - big))
        prob = np.exp(log_p)
        log_scale = log_p if what == "e" else np.zeros_like(log_p)

        def edge(k: int) -> np.ndarray:
            """``lo^k phi(lo) - hi^k phi(hi)``, over Pr when what is 'e';
            an open limit contributes nothing."""
            out = np.zeros_like(m)
            for z, sign in ((lo, 1.0), (hi, -1.0)):
                fin = np.isfinite(z)
                zf = np.where(fin, z, 0.0)
                term = zf**k * np.exp(-0.5 * zf * zf - log_scale) / _SQRT_2PI
                out = out + np.where(fin, sign * term, 0.0)
            return out

        d0, d1 = edge(0), edge(1)
        if what == "pr":
            value, dm, ds = prob, d0 / s, d1
        elif what == "ystar":
            below = a * special.ndtr(lo) if np.isfinite(a) else 0.0
            above = b * special.ndtr(-hi) if np.isfinite(b) else 0.0
            value = below + above + m * prob + s * d0
            dm, ds = prob, s * d0
        else:
            value = m + s * d0
            dm = 1.0 + d1 - d0 * d0
            ds = s * (d0 + edge(2) - d0 * d1)
    ok = np.isfinite(m) & np.isfinite(s)
    if not np.all(np.isfinite(value[ok])):
        raise NumericalInstability(
            f"predict: the {what} statistic is not finite for some rows: the "
            "limits are too many standard deviations from the prediction.",
            recovery_hint="Check the units of the limits and of the new data.",
            diagnostics={"n_rows": int(np.sum(~np.isfinite(value[ok])))},
        )
    value, dm, ds = (np.where(ok, v, np.nan) for v in (value, dm, ds))
    return value, dm, ds


def _limit(text: str, default: float, what: str) -> float:
    if text in ("", "."):
        return default
    try:
        return float(text)
    except ValueError:
        raise MethodIncompatibility(
            f"predict: cannot read the limit {text!r} in what={what!r}.",
            recovery_hint="Write limits as numbers, '.' for none: 'e(0,.)'.",
        ) from None


class CensoredRegResult(LimitedDepResult):
    """Result of ``sp.tobit`` and ``sp.intreg``: the coefficient table with
    a ``predict`` for Stata's statistics."""

    # theta, V and the terms of x'b and ln sigma; set by the estimator
    _censored_state: Optional[Dict[str, Any]] = None
    _ml_state: Dict[str, Any]

    # -- design ----------------------------------------------------------
    def _design(self, terms: List[str], frame: pd.DataFrame) -> np.ndarray:
        from ..postestimation._design import (
            _simple_part,
            _TermDesign,
            equation_design,
            reject_unseen_levels,
        )

        state = self._censored_state or {}
        reject_unseen_levels(
            state.get("factor_levels"), frame, context=f"{state['model']}: predict()"
        )
        simple = all(_simple_part(p) for t in terms for p in t.split(":"))
        if simple or all(t == INTERCEPT or t in frame.columns for t in terms):
            design: Any = _TermDesign(terms, frame)
        elif state.get("formula"):
            design = equation_design(self, state["formula"], terms, frame)
        else:
            raise MethodIncompatibility(
                f"predict: the terms {terms} are transformations and the fit "
                "did not record its formula.",
                recovery_hint="Create the transformed columns in the data and "
                "fit on them.",
            )
        return np.asarray(design.build(frame), dtype=float)

    def _new_rows(self, data: Any, newdata: Any) -> pd.DataFrame:
        from ._ldv_predict import _frame

        frame = _frame(self, data, newdata)
        if not isinstance(frame, pd.DataFrame):
            raise MethodIncompatibility(
                f"predict: data must be a DataFrame, got {type(frame).__name__}.",
                recovery_hint="Pass one row per prediction with the regressors.",
            )
        return frame

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "xb",
        se: bool = False,
        alpha: float = 0.05,
        *,
        newdata: Optional[pd.DataFrame] = None,
    ) -> Union[np.ndarray, pd.DataFrame]:
        """Predictions after ``sp.tobit`` or ``sp.intreg``.

        Parameters
        ----------
        data : pd.DataFrame, optional
            Rows to predict, with the regressors of the fit. Default: the
            estimation sample.
        what : str, default 'xb'
            Stata's ``predict`` options, for the latent ``y* ~ N(x'b,
            sigma^2)``:

            - ``'xb'``: the linear prediction, the mean of ``y*``;
            - ``'ystar'`` / ``'ystar(a,b)'``: ``E[max(a, min(y*, b))]``,
              the mean of the censored outcome;
            - ``'e'`` / ``'e(a,b)'``: ``E[y* | a < y* < b]``;
            - ``'pr'`` / ``'pr(a,b)'``: ``Pr(a < y* < b)``;
            - ``'stdp'``: the standard error of ``x'b``;
            - ``'stdf'``: the standard error of the forecast,
              ``sqrt(stdp^2 + sigma^2)``.

            ``'.'`` is an open limit. Without limits the censoring limits
            of ``sp.tobit`` are used, so ``'ystar'`` is the mean of the
            observed outcome and ``'pr'`` the probability of not being
            censored; ``sp.intreg`` has no limits of its own.
        se : bool, default False
            Return a DataFrame with columns ``yhat``, ``se``, ``lower``,
            ``upper``: delta-method standard errors with the covariance of
            the fit (Stata ``predictnl ..., se()``), and normal intervals.
        alpha : float, default 0.05
            One minus the level of the intervals.
        newdata : pd.DataFrame, optional
            Alias of ``data``.

        Returns
        -------
        np.ndarray or pd.DataFrame
            One prediction per row, NaN where a regressor is missing; with
            ``se=True`` the DataFrame, on the index of ``data``.
        """
        state = self._censored_state
        if state is None:
            raise MethodIncompatibility(
                "predict: this result does not hold what a prediction needs.",
                recovery_hint="Refit with sp.tobit or sp.intreg.",
            )
        name, a, b = self._parse_what(what, state)
        if not 0 < float(alpha) < 1:
            raise MethodIncompatibility(
                f"predict: alpha must lie in (0, 1), got {alpha!r}.",
                recovery_hint="alpha=0.05 gives 95% intervals.",
            )
        if state["ls_terms"] is None and name not in ("xb", "stdp"):
            raise MethodIncompatibility(
                f"predict: what={what!r} needs the error distribution; "
                "method='scls' estimates only the coefficients.",
                recovery_hint="Use what='xb', or fit by maximum likelihood.",
            )
        if se and name in ("stdp", "stdf"):
            raise MethodIncompatibility(
                f"predict: what={what!r} is itself a standard error; drop se=True."
            )
        in_sample = data is None and newdata is None
        if in_sample:
            X, Z, index = state["X"], state["Z"], state["index"]
        else:
            frame = self._new_rows(data, newdata)
            index = frame.index
            X = self._design(state["terms"], frame)
            ls = state["ls_terms"]
            if ls is None:
                Z = None
            elif ls == [INTERCEPT]:
                Z = np.ones((len(frame), 1))
            else:
                Z = self._design(ls, frame)
        theta, V, k = state["theta"], state["V"], X.shape[1]
        m = X @ theta[:k]
        if name == "xb" and not se:
            return np.asarray(m)
        grad: np.ndarray
        if name in ("xb", "stdp", "stdf"):
            grad = X
            value = m
            V_use = V[:k, :k]
        else:
            s = np.exp(Z @ theta[k:])
            value, dm, ds = censored_moments(m, s, a, b, name)
            if not se:
                return np.asarray(value)
            grad = np.column_stack([X * dm[:, None], Z * ds[:, None]])
            V_use = V
        var = np.einsum("ij,jk,ik->i", grad, V_use, grad)
        if name == "stdf":
            var = var + np.exp(2.0 * (Z @ theta[k:]))
        std = np.sqrt(np.where(var < 0, 0.0, var))
        if name in ("stdp", "stdf"):
            return np.asarray(std)
        crit = float(stats.norm.ppf(1 - float(alpha) / 2))
        return pd.DataFrame(
            {
                "yhat": value,
                "se": std,
                "lower": value - crit * std,
                "upper": value + crit * std,
            },
            index=index,
        )

    def _parse_what(self, what: Any, state: Dict[str, Any]) -> Tuple[str, float, float]:
        text = str(what).strip().lower()
        if text in ("xb", "stdp", "stdf", "mean", "link"):
            return ("xb" if text in ("mean", "link") else text), -np.inf, np.inf
        found = _LIMITS.match(text)
        if found is None:
            raise MethodIncompatibility(
                f"predict after {state['model']}: what={what!r} is not one of "
                f"{list(_WHAT)} (e, ystar and pr also as 'e(a,b)').",
                recovery_hint="The default is what='xb', as in Stata.",
            )
        name = found.group(1)
        if found.group(2) is None:
            a, b = state["limits"]
        else:
            a = _limit(found.group(2), -np.inf, str(what))
            b = _limit(found.group(3), np.inf, str(what))
        if not a < b:
            raise MethodIncompatibility(
                f"predict: the lower limit of what={what!r} must be below the "
                "upper one.",
                recovery_hint="Write 'e(a,b)' with a < b, '.' for an open limit.",
            )
        return name, a, b


def fit_factor_levels(terms: List[str], frame: pd.DataFrame) -> Dict[str, Any]:
    """Levels seen at the fit of every factor with a dummy among ``terms``."""
    from ..postestimation._design import CAT_TERM_RE

    out: Dict[str, Any] = {}
    for term in terms:
        for part in term.split(":"):
            m = CAT_TERM_RE.match(part)
            if m is not None and m.group(1) in frame.columns:
                var = m.group(1)
                if var not in out:
                    seen = pd.unique(frame[var].dropna())
                    out[var] = [v.item() if hasattr(v, "item") else v for v in seen]
    return out
