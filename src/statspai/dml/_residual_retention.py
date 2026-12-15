"""Retained cross-fitted residuals for the PLR, PLIV and IIVM DML models.

``sp.dml(model='plr' | 'pliv' | 'iivm', store_oof=True)`` keeps, for every
cross-fitting repetition, the out-of-fold nuisance predictions, the
residuals they leave and the per-row orthogonal score, so that
``result.get_residuals()`` returns the same table a user would build by
hand with ``cross_val_predict`` on the same folds. The IRM ATE path keeps
its richer, hashed :class:`~statspai.dml.oof.OOFBundle`; the partially
linear models have no propensity or arm-specific outcome model, so they
keep this plain table instead and ``get_oof()`` points to
``get_residuals()``. The interactive IV model keeps its five nuisances and
the two halves of its score in the same kind of table.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

RESULT_KEY = "_dml_residual_table"
_MODELS = frozenset({"PLR", "PLIV", "IIVM"})


def supports_residual_retention(model_tag: str) -> bool:
    """Whether ``store_oof=True`` keeps a residual table for this model."""
    return model_tag in _MODELS


class ResidualRetention:
    """Collect one residual block per cross-fitting repetition."""

    def __init__(
        self,
        *,
        model_tag: str,
        identity: Any,
        y: np.ndarray,
        d: np.ndarray,
        z: Optional[np.ndarray],
    ) -> None:
        self._model_tag = model_tag
        self._identity = identity
        self._y = np.asarray(y, dtype=float)
        self._d = np.asarray(d, dtype=float)
        self._z = None if z is None else np.asarray(z, dtype=float)
        self._blocks: List[pd.DataFrame] = []

    def record(
        self,
        rep: int,
        oof: Dict[str, np.ndarray],
        score: Dict[str, Any],
        theta: float,
    ) -> None:
        """Store repetition ``rep``: fold of each row, predictions, residuals.

        ``psi`` is the linear score ``psi_a * theta + psi_b`` at the
        repetition's estimate (after any cluster recomputation), so it sums
        to zero over the rows of an unweighted, unclustered fit.
        """
        n = len(self._y)
        fold_id = np.full(n, -1, dtype=int)
        for k, (_, test) in enumerate(score["splits"]):
            fold_id[np.asarray(test, dtype=int)] = k
        if (fold_id < 0).any():  # pragma: no cover - splits always partition
            raise RuntimeError("cross-fitting splits left rows without a test fold")
        cols: Dict[str, Any] = {
            "rep": np.full(n, rep, dtype=int),
            "row_id": pd.Series(self._identity.ids, dtype=object),
            "input_position": np.asarray(self._identity.input_positions, dtype=int),
            "fold_id": fold_id,
            "y": self._y,
            "d": self._d,
        }
        if self._model_tag == "IIVM":
            cols.update(self._interactive_columns(oof, score))
        else:
            cols.update(self._partialled_columns(oof))
        cols["psi"] = np.asarray(score["psi_a"], dtype=float) * float(
            theta
        ) + np.asarray(score["psi_b"], dtype=float)
        self._blocks.append(pd.DataFrame(cols))

    def _partialled_columns(self, oof: Dict[str, np.ndarray]) -> Dict[str, Any]:
        y_resid = np.asarray(oof["y_resid"], dtype=float)
        d_resid = np.asarray(oof["d_resid"], dtype=float)
        cols = {
            "l_hat": self._y - y_resid,
            "m_hat": self._d - d_resid,
            "y_resid": y_resid,
            "d_resid": d_resid,
        }
        if "g_hat" in oof:
            cols["g_hat"] = np.asarray(oof["g_hat"], dtype=float)
        if "z_resid" in oof and self._z is not None:
            z_resid = np.asarray(oof["z_resid"], dtype=float)
            cols["z"] = self._z
            cols["r_hat"] = self._z - z_resid
            cols["z_resid"] = z_resid
        return cols

    def _interactive_columns(
        self, oof: Dict[str, np.ndarray], score: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Nuisances of the interactive IV model, residuals at the observed
        instrument value, and the reduced-form and first-stage scores."""
        assert self._z is not None
        z = self._z
        own = {k: z * oof[f"{k}1_hat"] + (1 - z) * oof[f"{k}0_hat"] for k in ("g", "r")}
        return {
            "z": z,
            **{k: np.asarray(v, dtype=float) for k, v in oof.items()},
            "y_resid": self._y - own["g"],
            "d_resid": self._d - own["r"],
            "z_resid": z - oof["m_hat"],
            "psi_y": np.asarray(score["psi_b"], dtype=float),
            "psi_d": -np.asarray(score["psi_a"], dtype=float),
        }

    def attach(self, result: Any) -> None:
        """Put the stacked table on the result (outside ``model_info``)."""
        table = pd.concat(self._blocks, ignore_index=True)
        table.attrs["dml_model"] = self._model_tag
        result.__dict__[RESULT_KEY] = table


def residual_table(result: Any) -> Optional[pd.DataFrame]:
    """A fresh copy of the retained residual table, or ``None``."""
    table = result.__dict__.get(RESULT_KEY)
    return None if table is None else table.copy(deep=True)
