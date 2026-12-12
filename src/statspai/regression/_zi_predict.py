"""Result class of the two-part count models with their own ``predict``.

The generic ``EconometricResults.predict`` builds one design from the
parameter names, which for ``zip`` / ``zinb`` / ``hurdle`` mixes the two
equations (it asked for columns called ``inflate_const``). Here each
equation's design is rebuilt from the fit's terms and the predictions are
those of Stata's ``predict`` after ``zip`` / ``zinb`` and R ``pscl``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pandas import Series
from scipy import special

from ..core._term_names import INTERCEPT, RENAMED_IN_SYSTEMS, relabel_terms
from ..core.results import EconometricResults
from ..exceptions import MethodIncompatibility

_WHAT_ZI = ("mean", "count", "link", "inflate", "pr0")
_WHAT_HURDLE = ("mean", "count", "link", "positive", "pr0")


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
    if hurdle and name != "ln_alpha":  # hurdle's count equation (omitted terms)
        return f"count:{INTERCEPT if name == 'const' else name}"
    return INTERCEPT if name == "const" else name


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
    ) -> np.ndarray:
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
            the count part ``mu = exp(x'b)`` (``predict, ir``), ``"link"``
            ``x'b`` (``predict, xb``), ``"inflate"`` the probability of a
            structural zero ``pi`` (``predict, pr``), ``"pr0"`` the
            probability of a zero ``pi + (1 - pi) f(0)`` (``predict,
            pr(0)``). For ``hurdle``: ``"mean"`` ``p mu / (1 - f(0))``,
            ``"count"`` and ``"link"`` as above for the untruncated count
            part, ``"positive"`` ``p = Pr(y > 0)``, ``"pr0"`` ``1 - p``.
        alpha : float, default 0.05
            Unused; kept for the signature of ``EconometricResults.predict``.
        newdata : pd.DataFrame, optional
            Alias of ``data``.

        Returns
        -------
        np.ndarray
            One prediction per row.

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
        """
        info = self.data_info
        kind = str(info.get("zi_kind", ""))
        hurdle = kind.startswith("hurdle")
        valid = _WHAT_HURDLE if hurdle else _WHAT_ZI
        if what not in valid:
            raise MethodIncompatibility(
                f"predict(): what={what!r} is not one of {valid} for this model.",
                recovery_hint=(
                    "Interval predictions are not offered for the two-part "
                    "count models; use sp.margins for standard errors."
                ),
                diagnostics={"what": repr(what), "valid": list(valid)},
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
        eta = Xc @ bc
        if what == "link":
            return np.asarray(eta)
        mu = np.exp(eta)
        if what == "count":
            return np.asarray(mu)
        zidx = Xz @ gz
        negbin = kind in ("zinb", "hurdle_negbin")
        if negbin:
            a = float(np.exp(theta[-1]))
            f0 = np.exp(-np.log1p(a * mu) / a)
        else:
            f0 = np.exp(-mu)
        if hurdle:
            p = special.expit(zidx)
            if what == "positive":
                return np.asarray(p)
            if what == "pr0":
                return np.asarray(1.0 - p)
            return np.asarray(p * mu / -np.expm1(np.log(np.maximum(f0, 1e-300))))
        pi = special.expit(zidx)
        if what == "inflate":
            return np.asarray(pi)
        if what == "pr0":
            return np.asarray(pi + (1.0 - pi) * f0)
        return np.asarray((1.0 - pi) * mu)
