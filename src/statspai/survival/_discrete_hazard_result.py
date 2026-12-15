"""Result class of :func:`sp.discrete_hazard`: frailty table, posterior type
probabilities, conditional and marginal hazards."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from ..core.results import EconometricResults, SummaryText
from ..exceptions import MethodIncompatibility
from . import _param_common as pc
from ._mestreg_core import logsumexp

__all__ = ["DiscreteHazardResult"]


class DiscreteHazardResult(EconometricResults):
    """Result of :func:`sp.discrete_hazard`.

    ``params`` holds the hazard coefficients followed by the heterogeneity
    parameters: ``ln_varg`` (log of the gamma variance; absent when the
    variance is estimated at zero) or ``m2, ...`` and ``logit_p2, ...``
    (``log(p_z / p_1)``). ``frailty_distribution`` gives the variance, or the
    mass points and probabilities, with delta-method standard errors, and
    ``type_probabilities`` the posterior probability of each type for each
    subject (mass points only).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"weeks": rng.geometric(0.2, 200).clip(max=12)})
    >>> df["exit"] = (df["weeks"] < 12).astype(int)
    >>> fit = sp.discrete_hazard("weeks ~ 1", data=df, event="exit",
    ...                          frailty="none")
    >>> round(float(1 - np.exp(-np.exp(fit.params["_cons"]))), 1)
    0.2
    """

    frailty_distribution: Optional[pd.DataFrame] = None
    type_probabilities: Optional[pd.DataFrame] = None
    _state: Dict[str, Any] = {}

    def summary(self, alpha: Optional[float] = None) -> str:
        """Coefficient table followed by the frailty distribution."""
        text = str(super().summary(alpha))
        info = self.model_info
        if self.frailty_distribution is None:
            return SummaryText(text)
        lines = ["", "Unobserved heterogeneity:"]
        lines.append(self.frailty_distribution.to_string(float_format="%.4f"))
        lines.append(
            f"LR test vs. no heterogeneity: {info['lr_chi2']:.3f}, "
            f"p = {info['lr_pvalue']:.4f} ({info['lr_rule']})"
        )
        return SummaryText(text + "\n".join(lines))

    @accepts_frames
    def predict(  # type: ignore[override]
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "hazard",
        alpha: float = 0.05,
        *,
        newdata: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        """Hazard and survivor functions on person-period rows.

        Parameters
        ----------
        data : pd.DataFrame, optional
            Person-period rows with the covariates, and the subject and
            period columns of the fit for the cumulated quantities; the
            estimation sample by default.
        what : {'hazard', 'survival', 'marginal_hazard', \
'marginal_survival', 'xb'}
            ``'hazard'`` and ``'survival'`` are for a subject with frailty
            one (the mean of the gamma; type 1 with mass points), the
            ``marginal_`` versions average over the frailty distribution
            among the survivors, which is what a life table estimates.
        alpha : float
            Unused; kept for the common ``predict`` signature.
        newdata : pd.DataFrame, optional
            Alias of ``data``.

        Returns
        -------
        pd.Series
        """
        data = newdata if newdata is not None else data
        kinds = ("hazard", "survival", "marginal_hazard", "marginal_survival", "xb")
        if what not in kinds:
            raise MethodIncompatibility(
                f"discrete_hazard.predict(): what must be one of {kinds}; got "
                f"{what!r}."
            )
        st = self._state
        if data is None:
            X, ids, period = st["X"], st["id"], st["time"]
            index = st["index"]
        else:
            X = pc.new_design(
                st["x_main"], st["rhs"], st["levels"], data, "discrete_hazard"
            )
            X = X if st["constant"] else X[:, 1:]
            X = np.column_stack([X, _baseline_columns(data, st)])
            index = data.index
            ids = period = None
            if what in ("survival", "marginal_hazard", "marginal_survival"):
                need = [c for c in (st["id_name"], st["time_name"]) if c]
                absent = [c for c in need if c not in data.columns]
                if absent or len(need) < 2:
                    raise MethodIncompatibility(
                        f"discrete_hazard.predict(what={what!r}) cumulates over "
                        "the periods of a subject and needs the subject and "
                        f"period columns; missing {absent or need}.",
                        recovery_hint="Pass person-period rows with the id and "
                        "time columns of the fit, or what='hazard'.",
                    )
                ids = data[need[0]].to_numpy()
                period = data[need[1]].to_numpy()
        xb = X @ st["beta"]
        if what == "xb":
            return pd.Series(xb, index=index, name="xb")
        risk = np.exp(xb)
        if what == "hazard":
            return pd.Series(-np.expm1(-risk), index=index, name=what)
        order = np.lexsort([period, pd.factorize(ids)[0]])
        code = pd.factorize(ids)[0][order]
        run = pd.Series(risk[order]).groupby(code).cumsum().to_numpy()
        B = np.empty(len(risk))
        B[order] = run
        A = np.maximum(B - risk, 0.0)
        if what == "survival":
            return pd.Series(np.exp(-B), index=index, name=what)
        log_B, log_A = (st["marginal"](B, st), st["marginal"](A, st))
        value = (
            np.exp(log_B) if what == "marginal_survival" else -np.expm1(log_B - log_A)
        )
        return pd.Series(value, index=index, name=what)


def marginal_log_survivor(B: np.ndarray, st: Dict[str, Any]) -> np.ndarray:
    """``log E exp(-v B)`` under the fitted frailty distribution."""
    if st["frailty"] == "gamma" and st["variance"] > 0:
        return np.asarray(-np.log1p(st["variance"] * B) / st["variance"])
    if st["frailty"] == "mass_points":
        parts = st["log_p"] - np.exp(st["mass"]) * B[:, None]
        return logsumexp(parts)
    return np.asarray(-B)


def _baseline_columns(frame: pd.DataFrame, st: Dict[str, Any]) -> np.ndarray:
    """Duration-dependence columns of new person-period rows."""
    names = st["baseline_names"]
    if not names:
        return np.empty((len(frame), 0))
    col = st["time_name"]
    if col not in frame.columns:
        raise MethodIncompatibility(
            f"discrete_hazard.predict(): the period column {col!r} is needed "
            f"for baseline={st['baseline']!r}.",
            recovery_hint="Add the period of each row to the new data.",
        )
    t = frame[col].to_numpy(dtype=float)
    if st["baseline"] == "log":
        return np.asarray(np.log(t)[:, None])
    unknown = sorted(set(t.tolist()) - set(st["periods"]))
    if unknown:
        raise MethodIncompatibility(
            f"discrete_hazard.predict(): no event was observed in period(s) "
            f"{unknown[:5]}; the model has no baseline hazard there.",
            recovery_hint="Use baseline='log' to extrapolate.",
        )
    return np.column_stack([(t == names[c]).astype(float) for c in names])
