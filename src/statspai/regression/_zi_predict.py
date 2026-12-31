"""Result class of the two-part count models with their own ``predict``.

The generic ``EconometricResults.predict`` builds one design from the
parameter names, which for ``zip`` / ``zinb`` / ``hurdle`` mixes the two
equations (it asked for columns called ``inflate_const``). Here each
equation's design is rebuilt from the fit's terms and the predictions are
those of Stata's ``predict`` after ``zip`` / ``zinb`` and R ``pscl``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from pandas import Series
from scipy import special

from ..core._term_names import INTERCEPT, RENAMED_IN_SYSTEMS, relabel_terms
from ..core.results import EconometricResults
from ..exceptions import MethodIncompatibility

_WHAT_ZI = ("mean", "count", "link", "inflate", "pr0")
_WHAT_HURDLE = ("mean", "count", "link", "positive", "pr0")
_WHAT_INFERENCE = ("se", "confidence")
_PR_K = re.compile(r"^\s*pr\s*\(")


_OWNERS = {"zip": "sp.zip_model", "zinb": "sp.zinb"}


def _new_label(name: str, hurdle: bool) -> str:
    """The label of a two-part count coefficient since 1.49.

    ``inflate_z`` / ``hurdle_z`` / ``count_x`` become ``inflate:z`` /
    ``hurdle:z`` / ``count:x`` and every ``const`` is ``Intercept``; the
    count equation of ``zip`` / ``zinb`` keeps bare names (``Intercept``,
    ``x``), as the outcome equation of ``sp.heckprobit`` does.
    """
    for eq in ("inflate", "hurdle", "count"):
        if name.startswith(eq + "_"):
            base = name[len(eq) + 1 :]
            return f"{eq}:{INTERCEPT if base == 'const' else base}"
    if hurdle and name not in (
        "ln_alpha",
        "ln_delta",
    ):  # hurdle's count equation (omitted terms)
        return f"count:{INTERCEPT if name == 'const' else name}"
    return INTERCEPT if name == "const" else name


def truncated_mean(mu: np.ndarray, log_f0: np.ndarray) -> np.ndarray:
    """``E[Y | Y > 0] = mu / (1 - f(0))`` of a count with ``log f(0)`` given.

    Taken from ``log f(0)``: below ``mu`` of about 1e-16 the probability
    itself rounds to one and the ratio was infinite. As ``mu`` goes to zero
    ``-log f(0) / mu`` goes to one and the mean to one.
    """
    above = -np.expm1(log_f0)
    return np.asarray(
        np.divide(mu, above, out=np.ones_like(above), where=above > 0.0), dtype=float
    )


class TwoPartCountResults(EconometricResults):
    """Results of :func:`statspai.zip_model`, :func:`statspai.zinb` and
    :func:`statspai.hurdle`; ``predict`` knows both equations.

    Coefficients are labelled ``Intercept``, ``x``, ``inflate:Intercept``,
    ``inflate:z`` (``zip`` / ``zinb``) or ``hurdle:Intercept``,
    ``hurdle:z``, ``count:Intercept``, ``count:x`` (``hurdle``). The
    labels before 1.49 (``const``, ``inflate_const``, ``hurdle_z``,
    ``count_x``...) still answer on ``params`` with a ``DeprecationWarning``.
    """

    def __init__(
        self,
        params: Series,
        std_errors: Series,
        model_info: Dict[str, Any],
        data_info: Optional[Dict[str, Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> None:
        # warn about missing standard errors under the labels the result ends
        # up with, not the internal ones it is built with
        self._labels_final = False
        super().__init__(params, std_errors, model_info, data_info, diagnostics)
        self._relabel()
        self._labels_final = True
        self._flag_nonfinite_se()

    def _flag_nonfinite_se(self) -> None:
        if getattr(self, "_labels_final", True):
            super()._flag_nonfinite_se()

    def _relabel(self) -> None:
        info = self.data_info if isinstance(self.data_info, dict) else {}
        hurdle = "hurdle_names" in info
        mapping = {
            str(n): _new_label(str(n), hurdle)
            for n in getattr(self, "params", pd.Series(dtype=float)).index
        }
        mapping = {old: new for old, new in mapping.items() if old != new}
        if not mapping:
            return
        owner = _OWNERS.get(str(info.get("zi_kind")), "sp.hurdle")
        relabel_terms(self, mapping, owner, RENAMED_IN_SYSTEMS)
        for store in (self.model_info, info):
            if not isinstance(store, dict):
                continue
            for key in ("count_names", "inflate_names", "hurdle_names"):
                if isinstance(store.get(key), list):
                    store[key] = [mapping.get(str(n), n) for n in store[key]]
            omitted: List[Any] = store.get("omitted") or []
            store_omitted = [
                (
                    {**o, "variable": _new_label(str(o["variable"]), hurdle)}
                    if isinstance(o, dict) and "variable" in o
                    else o
                )
                for o in omitted
            ]
            if omitted:
                store["omitted"] = store_omitted

    def predict(  # type: ignore[override]
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        alpha: float = 0.05,
        *,
        newdata: Optional[pd.DataFrame] = None,
        of: str = "mean",
    ) -> Union[np.ndarray, pd.DataFrame]:
        """
        Predictions of the two-part count model.

        Parameters
        ----------
        data : pd.DataFrame, optional
            Rows to predict, holding the variables of both equations; the
            estimation sample when omitted. Factors are coded with the
            levels seen at fit time; an unseen level is refused.
        what : str, default "mean"
            For ``zip_model`` / ``zinb``: ``"mean"`` the expected count
            ``(1 - pi) mu`` (Stata ``predict, n``), ``"count"`` the mean of
            the count part ``mu = exp(x'b)`` (not Stata's ``predict, ir``,
            which includes ``1 - pi`` and equals ``n`` here), ``"link"``
            ``x'b`` (``predict, xb``), ``"inflate"`` the probability of a
            structural zero ``pi`` (``predict, pr``), ``"pr0"`` the
            probability of a zero ``pi + (1 - pi) f(0)`` (``predict,
            pr(0)``). For ``hurdle``: ``"mean"`` ``p mu / (1 - f(0))``,
            ``"count"`` and ``"link"`` as above for the untruncated count
            part, ``"positive"`` ``p = Pr(y > 0)``, ``"pr0"`` ``1 - p``.
            After all of them, ``"pr(k)"`` is ``Pr(y = k)`` and
            ``"pr(a,b)"`` ``Pr(a <= y <= b)`` (``"pr(4,.)"``: no upper
            limit). ``"se"`` is the delta-method standard error of the
            prediction ``of=`` in each row, and ``"confidence"`` that
            prediction with its standard error and confidence interval.
        alpha : float, default 0.05
            One minus the coverage of the ``"confidence"`` interval, which
            is ``yhat +/- z se`` as Stata's ``margins`` reports.
        newdata : pd.DataFrame, optional
            Alias of ``data``.
        of : str, default "mean"
            The prediction ``what="se"`` / ``"confidence"`` refer to: any of
            the other ``what=`` values.

        Returns
        -------
        np.ndarray or pd.DataFrame
            One prediction per row; with ``what="confidence"`` the columns
            ``yhat``, ``se``, ``lower``, ``upper``. For averages over rows
            use ``sp.margins`` / ``sp.margins_at`` / ``sp.avg_predictions``.

        Examples
        --------
        >>> import numpy as np, pandas as pd
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=400)
        >>> y = rng.poisson(np.exp(0.5 + 0.3 * x)) * (rng.random(400) > 0.3)
        >>> fit = sp.zip_model(data=pd.DataFrame({"y": y, "x": x}), y="y", x=["x"])
        >>> p0 = fit.predict(what="pr0")
        >>> bool(np.all((p0 > 0) & (p0 < 1)))
        True
        >>> list(fit.predict(what="confidence", of="pr(2)").columns)
        ['yhat', 'se', 'lower', 'upper']
        """
        info = self.data_info
        kind = str(info.get("zi_kind", ""))
        hurdle = kind.startswith("hurdle")
        valid = _WHAT_HURDLE if hurdle else _WHAT_ZI
        inference = what in _WHAT_INFERENCE
        target, label = (of, "of") if inference else (what, "what")
        if not inference and of != "mean":
            raise MethodIncompatibility(
                f"predict(): of={of!r} applies to what='se' and "
                f"what='confidence', not to what={what!r}.",
                recovery_hint=f"Write what={of!r} for the prediction itself.",
            )
        if target not in valid and not _PR_K.match(str(target)):
            raise MethodIncompatibility(
                f"predict(): {label}={target!r} is not one of {valid} or "
                "'pr(k)' / 'pr(a,b)' for this model.",
                recovery_hint=(
                    "what='se' and what='confidence' give the standard error "
                    "and interval of the prediction of=; sp.margins, "
                    "sp.margins_at and sp.avg_predictions average over rows."
                ),
                diagnostics={
                    label: repr(target),
                    "valid": list(valid) + list(_WHAT_INFERENCE),
                },
            )
        if newdata is not None:
            if data is not None:
                raise MethodIncompatibility(
                    "zero-inflated predict(): pass the new data once, as data= or "
                    "newdata=.",
                    recovery_hint="Drop one of data= / newdata=.",
                )
            data = newdata
        if data is None:
            Xc = np.asarray(info["X_count"], dtype=float)
            Xz = np.asarray(info["X_zero"], dtype=float)
        else:
            if not isinstance(data, pd.DataFrame):
                raise MethodIncompatibility(
                    "predict(): data must be a pandas DataFrame.",
                    diagnostics={"data_type": type(data).__name__},
                )
            from ._zi_design import design_matrix

            levels = info.get("zi_levels") or {}
            Xc = design_matrix(
                data, info["count_terms"], levels, info["count_columns"], "predict"
            )
            Xz = design_matrix(
                data, info["zero_terms"], levels, info["zero_columns"], "predict"
            )
        theta = np.asarray(self.params, dtype=float)
        kc, kz = Xc.shape[1], Xz.shape[1]
        if hurdle:
            gz, bc = theta[:kz], theta[kz : kz + kc]
        else:
            bc, gz = theta[:kc], theta[kc : kc + kz]
        if inference or target not in valid:
            return _with_adapter(self, what, target, Xc, Xz, alpha)
        eta = Xc @ bc
        if what == "link":
            return np.asarray(eta)
        mu = np.exp(eta)
        if what == "count":
            return np.asarray(mu)
        zidx = Xz @ gz
        negbin = kind in ("zinb", "hurdle_negbin", "hurdle_nb1")
        if kind == "hurdle_nb1":  # NB1: alpha_i = delta / mu_i
            delta = np.exp(theta[-1])
            log_f0 = -mu * (np.log1p(delta) / delta)
        elif negbin:
            a = np.exp(theta[-1])
            log_f0 = -np.log1p(a * mu) / a
        else:
            log_f0 = -mu
        f0 = np.exp(log_f0)
        if hurdle:
            p = special.expit(zidx)
            if what == "positive":
                return np.asarray(p)
            if what == "pr0":
                return np.asarray(1.0 - p)
            return np.asarray(p * truncated_mean(mu, log_f0))
        pi = special.expit(zidx)
        if what == "inflate":
            return np.asarray(pi)
        if what == "pr0":
            return np.asarray(pi + (1.0 - pi) * f0)
        return np.asarray((1.0 - pi) * mu)


def _with_adapter(
    result: TwoPartCountResults,
    what: str,
    target: str,
    Xc: np.ndarray,
    Xz: np.ndarray,
    alpha: float,
) -> Union[np.ndarray, pd.DataFrame]:
    """``pr(k)`` predictions and row-level delta-method standard errors, from
    the adapter ``sp.margins`` uses.

    A prediction depends on the parameters through the two indices and
    ``ln alpha``; it is differentiated in those three scalars (five-point
    stencil, step 5e-3) and the rest is the chain rule.
    """
    from .._deferred import stats
    from ..postestimation._ldv_twopart import twopart_model

    model: Any = twopart_model(result)
    opt = model.parse(target)
    theta = model.theta
    pc, pz = model.eq_pos
    idx = [Xc @ theta[pc], Xz @ theta[pz]]
    yhat = np.asarray(model.predict(theta, idx, opt))[:, 0]
    if what not in _WHAT_INFERENCE:
        return yhat
    h = 5e-3
    stencil = ((-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0))

    def slope(shift: Any) -> np.ndarray:
        total = np.zeros(len(yhat))
        for step, weight in stencil:
            th, moved = shift(step * h)
            total += weight * np.asarray(model.predict(th, moved, opt))[:, 0]
        return total / (12.0 * h)

    J = np.zeros((len(yhat), theta.size))
    J[:, pc] = slope(lambda t: (theta, [idx[0] + t, idx[1]]))[:, None] * Xc
    J[:, pz] = slope(lambda t: (theta, [idx[0], idx[1] + t]))[:, None] * Xz
    if model.lnalpha_pos is not None:
        unit = np.eye(theta.size)[model.lnalpha_pos]
        J[:, model.lnalpha_pos] = slope(lambda t: (theta + t * unit, idx))
    se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", J, model.V, J), 0.0, None))
    if what == "se":
        return np.asarray(se)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return pd.DataFrame(
        {"yhat": yhat, "se": se, "lower": yhat - z * se, "upper": yhat + z * se}
    )
