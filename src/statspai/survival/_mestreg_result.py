"""Result class of :func:`sp.mestreg`: variance table, empirical Bayes means
and predictions."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from ..core.results import EconometricResults, SummaryText
from ..exceptions import MethodIncompatibility
from . import _families as fam
from . import _param_common as pc
from ._mestreg_core import hermite_rule

__all__ = ["MEStregResult"]


class MEStregResult(EconometricResults):
    """Result of :func:`sp.mestreg`.

    ``params`` / ``std_errors`` hold the fixed effects and the ancillary
    parameter (``ln_p``, ``log(sigma)``, ``log(s)`` or ``gamma``).
    ``variance_components`` is a table of the variances and covariances of
    the random effects with standard errors and intervals,
    ``random_effects`` the empirical Bayes means (and standard deviations)
    by group, and ``vcov_full`` the covariance matrix of all of them.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(40), 6)
    >>> u = rng.normal(0, 0.7, 40)[g]
    >>> df = pd.DataFrame({"t": rng.exponential(np.exp(1 - u)), "d": 1, "g": g})
    >>> fit = sp.mestreg("t ~ 1", data=df, event="d", group="g")
    >>> list(fit.variance_components.index)
    ['var(_cons[g])']
    >>> len(fit.random_effects)
    40
    """

    variance_components: pd.DataFrame
    random_effects: pd.DataFrame
    vcov_full: pd.DataFrame
    _state: Dict[str, Any] = {}

    def summary(self, alpha: Optional[float] = None) -> str:
        """Coefficient table followed by the random-effects variances."""
        text = str(super().summary(alpha))
        info = self.model_info
        lines = ["", "Random effects:"]
        lines.append(self.variance_components.to_string(float_format="%.4f"))
        if info.get("lr_chi2") is not None:
            lines.append(
                f"LR test vs. no random effects: chi2({info['lr_df']}) = "
                f"{info['lr_chi2']:.3f}, p = {info['lr_pvalue']:.4f} "
                f"({info['lr_rule']})"
            )
        return SummaryText(text + "\n".join(lines))

    @accepts_frames
    def predict(  # type: ignore[override]
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "median",
        alpha: float = 0.05,
        *,
        newdata: Optional[pd.DataFrame] = None,
        times: Any = None,
        include_re: bool = False,
        marginal: bool = False,
    ) -> Any:
        """Predicted durations, survivor functions and hazards.

        Parameters
        ----------
        data : pd.DataFrame, optional
            New rows; the estimation sample by default.
        what : {'median', 'mean', 'xb', 'survival', 'hazard'}
            Quantity. ``'survival'`` and ``'hazard'`` need ``times=``.
        alpha : float
            Unused; kept for the common ``predict`` signature.
        newdata : pd.DataFrame, optional
            Alias of ``data``.
        times : sequence of float, optional
            Time points.
        include_re : bool, default False
            Add the empirical Bayes means of the random effects (Stata
            ``conditional(ebmeans)``); zero for a group not in the sample.
            The default sets them to zero (``conditional(fixedonly)``).
        marginal : bool, default False
            For ``what='survival'``, average the survivor function over
            the distribution of the random effects (Stata ``predict,
            surv marginal``).

        Returns
        -------
        pd.Series or pd.DataFrame
            One value per row, or one column per time point.
        """
        data = newdata if newdata is not None else data
        kinds = ("median", "mean", "xb", "survival", "hazard")
        if what not in kinds:
            raise MethodIncompatibility(
                f"mestreg.predict(): what must be one of {kinds}; got {what!r}."
            )
        if marginal and (what != "survival" or include_re):
            raise MethodIncompatibility(
                "mestreg.predict(): marginal=True is for what='survival' "
                "without include_re.",
                recovery_hint="A marginal hazard is the ratio of the marginal "
                "density and survivor function, not an average hazard.",
            )
        st = self._state
        family, metric, anc = st["family"], st["metric"], st["anc"]
        frame = st["frame"] if data is None else data
        X = (
            st["X"]
            if data is None
            else pc.new_design(st["x"], st["rhs"], st["levels"], data, "mestreg")
        )
        eta = X @ st["beta"]
        Z = np.column_stack(
            [frame[v].to_numpy(dtype=float) for v in st["x_random"]]
            + [np.ones(len(frame))]
        )
        if include_re:
            groups = st["groups"]
            keys = (
                frame[groups[-1]]
                if len(groups) == 1
                else pd.MultiIndex.from_frame(frame[groups])
            )
            table = self.random_effects[st["re_columns"]]
            u = table.reindex(keys).fillna(0.0).to_numpy()
            eta = eta + np.sum(u[:, : Z.shape[1]] * Z, axis=1)
            if len(groups) == 2:
                outer = st["outer_means"].reindex(frame[groups[0]]).fillna(0.0)
                eta = eta + outer.to_numpy()
        if what == "xb":
            return pd.Series(eta, index=frame.index, name="xb")
        if what in ("median", "mean"):
            values = fam.distribution_summary(family, metric, eta, anc)[what]
            return pd.Series(values, index=frame.index, name=what)
        if times is None:
            raise MethodIncompatibility(
                f"mestreg.predict(what={what!r}) needs times=.",
                recovery_hint="Pass the time points, e.g. times=[1, 5, 10].",
            )
        grid = np.atleast_1d(np.asarray(times, dtype=float))
        if np.any(grid < 0) or not np.all(np.isfinite(grid)):
            raise MethodIncompatibility(
                "mestreg.predict(): times must be finite and non-negative."
            )
        shifts, weights = np.zeros((len(frame), 1)), np.ones(1)
        if marginal:
            x, lw = hermite_rule(60)
            weights = np.exp(lw - 0.5 * x * x) / np.sqrt(2.0 * np.pi)
            sd = np.sqrt(np.einsum("nq,qr,nr->n", Z, st["G"], Z) + st["var_outer"])
            shifts = sd[:, None] * x
        cols = {}
        for t in grid:
            at = np.full((len(frame), shifts.shape[1]), max(float(t), 1e-300))
            log_f, log_S = fam.family_parts(
                family, metric, at, eta[:, None] + shifts, anc
            )
            value = log_S if what == "survival" else log_f - log_S
            cols[float(t)] = np.exp(value) @ weights
        return pd.DataFrame(cols, index=frame.index)
