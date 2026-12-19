"""Estimation samples of LP-DiD for a treatment that switches on and off.

``sp.lp_did`` runs one regression per horizon on a sample of *treated*
observations (units entering treatment at ``t``) and *clean controls*. With an
absorbing treatment the controls are the not-yet-treated. When treatment can be
reversed that rule is not enough: a unit that left treatment two periods ago is
untreated today and still carries the effect of its earlier spell.

Dube, Girardi, Jorda and Taylor [@dube2025local] give two ways out, and the
authors' Stata command ``lpdid`` (Busch and Girardi) implements both through its
``nonabsorbing()`` option:

* **Effect stabilization.** Assume the effect of a treatment event stops
  changing ``L`` periods after it. Then an observation is clean when its unit's
  treatment status did not change in the ``L`` periods before ``t`` nor up to
  ``t+h``, whether the unit sits at 0 or at 1. Units whose treatment has been
  stable for ``L`` periods come back as controls.
* **First entry.** Estimate the effect of entering treatment for the first time
  and staying treated, against units that are not yet (or never) treated. No
  stabilization assumption is needed.

The rules below were recovered from the paper, the ``lpdid`` help file and the
*output* of ``lpdid`` 1.0.2 on panels with entries, exits and re-entries (the
command's source was not read). Every horizon reproduces ``lpdid``'s sample
size exactly and its estimate and standard error to solver tolerance
(``tests/reference_parity/test_lp_did_nonabsorbing_stata.py``).

With ``hh = max(h, 0)``, ``k = max(-h - 1, 0)`` and "no change in ``[a, b]``"
meaning ``D_s = D_{s-1}`` for every period ``s`` in ``[t+a, t+b]`` (a period
before the panel starts counts as no change; across a gap ``D_s`` is compared
with the last observed status):

==================  =========================================================
treated             ``D_t - D_{t-1} = 1`` and no change in ``[1, hh]``, and

                    * stabilization: no change in ``[-(L+k), -1]``;
                    * first entry: untreated in every earlier period.
``stabilized``      no change in ``[-(L+k), hh]``; with first entry also no
                    exit at or before ``t``.
``not_yet_treated`` untreated in every period up to ``t+hh``.
``never_treated``   every observation of a unit that is never treated.
==================  =========================================================

The lead window grows with the depth of the lead: at lead ``h = -k-1`` the
pre-period that enters the long difference is ``k`` periods further back, and
``lpdid`` pushes the lag window back by the same amount.

**Panels with gaps.** The observation at ``t`` must be a row of the data, and
at a lead so must every period between the lead and ``t`` (except in the pure
first-entry comparison, which has no stabilization window). One rule departs
from ``lpdid`` on purpose. ``lpdid`` counts a change of status only between
two consecutive observed periods, so a unit observed at 0, then missing, then
at 1 never "enters": its treated periods become not-yet-treated controls and
it is a stabilized control straight after the gap. Here a switch hidden in a
gap is a switch, dated at the first observed period after it. On a panel
where no switch falls in a gap the two agree to machine precision; where some
do, the tests rebuild ``lpdid``'s numbers from its rule
(``hidden_changes=False``).

**Shocks that last one period** (``one_off``, ``lpdid``'s ``oneoff``). The
indicator is 1 in the period of the shock and 0 otherwise, so the return to 0
is not an exit and every ``D_t = 1`` is an event. ``hit`` in place of "change"
gives the rules, again recovered from ``lpdid``'s output
(``tests/reference_parity/test_lp_did_one_off_stata.py``):

* stabilization: a treated row is hit at ``t``, a ``stabilized`` control is
  not, and for both no hit in ``[-(L+k), -1]`` nor in ``[1, hh]``. Every
  period of ``[-(L+k), hh]`` must be a row of the data, for every control
  group: a window that reaches before the first period is unknown, not clean.
* first shock: hit at ``t`` and never before, against units not hit up to
  ``t+hh`` (or never hit). Later shocks of the treated unit inside the
  horizon do not remove it.

**Pre-period mean as the baseline** (``pre_mean=k``, ``lpdid``'s ``pmd``).
Each of the ``k`` baseline periods has to be clean itself. With a
stabilization window that means no change in ``[-(L+k-1), -1]`` (one-period
shocks: no hit in ``[-(L+k), -1]``) and a row in every period of
``[-(L+k), 0]``. A pure first entry needs the ``k`` outcomes only, and
``'max'`` averages all earlier outcomes given that ``Y_{t-1}`` is observed
(``tests/reference_parity/test_lp_did_pre_mean_stata.py``).

A first shock against ``stabilized`` controls is refused in ``sp.lp_did``:
``lpdid``'s numbers for that combination follow no rule we could recover.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["NonabsorbingDesign", "has_reversal"]


def has_reversal(df: pd.DataFrame, unit: str, treatment: str) -> bool:
    """Whether any unit's treatment goes from 1 back to 0.

    ``df`` is sorted by unit and time. A row with a missing treatment is
    skipped, so ``1, NaN, 0`` is a reversal.
    """
    known = df[treatment].notna().to_numpy()
    d = df[treatment].to_numpy(dtype=float)[known]
    u = df[unit].to_numpy()[known]
    same_unit = u[1:] == u[:-1]
    return bool(np.any(same_unit & (d[1:] - d[:-1] == -1)))


def _shift(mat: np.ndarray, j: int, fill: float) -> np.ndarray:
    """``out[:, t] = mat[:, t + j]``, ``fill`` outside the panel."""
    out = np.full(mat.shape, fill, dtype=mat.dtype)
    n_t = mat.shape[1]
    if j == 0:
        out[:] = mat
    elif 0 < j < n_t:
        out[:, : n_t - j] = mat[:, j:]
    elif -n_t < j < 0:
        out[:, -j:] = mat[:, : n_t + j]
    return out


class NonabsorbingDesign:
    """Treated and clean-control masks on the balanced unit x period grid.

    Parameters
    ----------
    df : DataFrame
        Long panel with one row per unit and period at most.
    stabilization : int, optional
        ``L``, the number of periods after which effects are assumed stable.
        Required unless ``first_treatment`` is set with not-yet- or
        never-treated controls.
    first_treatment : bool
        Keep only first entries in the treated arm.
    clean_controls : {'stabilized', 'not_yet_treated', 'never_treated'}
    carry : list of str
        Columns to carry into each sample (covariates, the cluster variable).
    hidden_changes : bool, default True
        Count a change of status that happened inside a gap (the unit is at 0
        before the missing rows and at 1 after them, or the reverse). It is
        dated at the first observed period after the gap. ``False`` is
        ``lpdid``'s convention, kept so that the tests can rebuild its
        numbers: only a change between two consecutive observed periods
        counts, so a unit that entered during a gap is never seen to enter
        and its treated periods serve as not-yet-treated controls.
    one_off : bool, default False
        Treatment is a shock confined to one period: each ``D_t = 1`` is an
        event and the return to 0 is not an exit.
    pre_mean : int or 'max', optional
        Baseline: the mean outcome of the last ``pre_mean`` periods (or of all
        earlier ones) in place of ``Y_{t-1}``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        y: str,
        unit: str,
        time: str,
        treatment: str,
        stabilization: Optional[int],
        first_treatment: bool,
        clean_controls: str,
        carry: List[str],
        hidden_changes: bool = True,
        one_off: bool = False,
        pre_mean: Optional[Union[int, str]] = None,
    ) -> None:
        self.y, self.unit, self.time = y, unit, time
        # 0 when no stabilization window is in play; no rule reads it then.
        self.L = 0 if stabilization is None else int(stabilization)
        self.first = first_treatment
        self.clean_controls = clean_controls
        self.one_off = one_off
        self.carry = list(dict.fromkeys(carry))

        units = pd.Index(df[unit].unique())
        times = pd.Index(np.sort(df[time].unique()))
        grid = pd.MultiIndex.from_product([units, times], names=[unit, time])
        cols = [y, treatment] + [c for c in self.carry if c not in (unit, time)]
        bal = (
            df.set_index([unit, time])[list(dict.fromkeys(cols))]
            .reindex(grid)
            .reset_index()
        )
        self.frame = bal
        n_u, n_t = len(units), len(times)
        self.shape = (n_u, n_t)
        # A period the unit is not observed in has an unknown treatment.
        D = bal[treatment].to_numpy(dtype=float).reshape(n_u, n_t)
        self.Y = bal[y].to_numpy(dtype=float).reshape(n_u, n_t)
        dD = np.full((n_u, n_t), np.nan)
        dD[:, 1:] = D[:, 1:] - D[:, :-1]
        self.D, self.dD = D, dD
        self._observed = np.isfinite(D)
        # Change of status against the last *observed* period, so that a
        # switch hidden in a gap is still a switch. An entry is a treated
        # event only when it is seen between two consecutive periods (the
        # long difference needs Y_{t-1} anyway).
        last = pd.DataFrame(D).ffill(axis=1).to_numpy()
        seen = np.zeros((n_u, n_t))
        seen[:, 1:] = np.nan_to_num(D[:, 1:] - last[:, :-1], nan=0.0)
        observed_only = np.nan_to_num(dD, nan=0.0)
        change = seen if hidden_changes else observed_only
        # "No change": the first period of a unit never disqualifies.
        self._still = ~(np.abs(change) > 0)
        if hidden_changes:
            treated_so_far = np.cumsum(np.nan_to_num(D, nan=0.0) == 1, axis=1)
        else:
            treated_so_far = np.cumsum(np.abs(observed_only) > 0, axis=1)
        self._treated_so_far = treated_so_far
        self._exits_so_far = np.cumsum(change == -1, axis=1)
        ever = np.nan_to_num(D, nan=0.0).max(axis=1, keepdims=True) == 1
        self._never = np.broadcast_to(~ever, (n_u, n_t))
        self._hit = D == 1
        self._hits_so_far = np.cumsum(self._hit, axis=1)
        self._base, self._base_clean = self._baseline(pre_mean)

    # ------------------------------------------------------------------
    def _no_change(self, lo: int, hi: int) -> np.ndarray:
        """No change of treatment at any period in ``[t+lo, t+hi]``.

        Periods before the panel count as no change; periods after it cannot
        occur in a kept row, since the outcome at ``t+h`` must be observed.
        """
        out = np.ones(self.shape, dtype=bool)
        for j in range(lo, hi + 1):
            out &= _shift(self._still, j, True)
        return out

    def _baseline(
        self, pre_mean: Optional[Union[int, str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(baseline outcome, rows whose baseline periods are clean)``."""
        clean = np.ones(self.shape, dtype=bool)
        last = _shift(self.Y, -1, np.nan)
        if pre_mean is None:
            return last, clean
        if pre_mean == "max":
            seen = np.isfinite(last)
            total = np.cumsum(np.where(seen, last, 0.0), axis=1)
            count = np.maximum(np.cumsum(seen, axis=1), 1)
            return np.where(seen, total / count, np.nan), clean
        k = int(pre_mean)
        base = np.mean([_shift(self.Y, -j, np.nan) for j in range(1, k + 1)], axis=0)
        if not (self.first and self.clean_controls != "stabilized"):
            for j in range(1, self.L + k + 1):
                clean &= _shift(self._observed, -j, False)
                if self.one_off:
                    clean &= ~_shift(self._hit, -j, False)
                elif j < self.L + k:
                    clean &= _shift(self._still, -j, True)
        return base, clean

    def _one_off_masks(self, h: int) -> Tuple[np.ndarray, np.ndarray]:
        """:meth:`masks` when each ``D_t = 1`` is a one-period shock."""
        hh = max(h, 0)
        if self.first:
            treated = self._hit & (_shift(self._hits_so_far, -1, 0) == 0)
            window = np.ones(self.shape, dtype=bool)
        else:
            lags = range(-(self.L + max(-h - 1, 0)), 0)
            window = np.ones(self.shape, dtype=bool)
            for j in (*lags, *range(1, hh + 1)):
                window &= _shift(self._observed, j, False)
            quiet = window.copy()
            for j in (*lags, *range(1, hh + 1)):
                quiet &= ~_shift(self._hit, j, False)
            treated = self._hit & quiet
        if self.clean_controls == "never_treated":
            control = self._never & window
        elif self.clean_controls == "not_yet_treated":
            control = (_shift(self._hits_so_far, hh, -1) == 0) & window
        else:
            control = ~self._hit & quiet
        return treated, control & ~treated

    def masks(self, h: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(treated, control)`` boolean matrices at horizon ``h``."""
        if self.one_off:
            return self._one_off_masks(h)
        hh = max(h, 0)
        deepen = max(-h - 1, 0)
        entry = self.dD == 1
        stays = self._no_change(1, hh) if hh > 0 else np.ones(self.shape, bool)
        if self.first:
            before = _shift(self._treated_so_far, -1, 0)
            treated = entry & (before == 0) & stays
        else:
            treated = entry & self._no_change(-(self.L + deepen), -1) & stays

        if self.clean_controls == "never_treated":
            control = self._never.copy()
        elif self.clean_controls == "not_yet_treated":
            control = _shift(self._treated_so_far, hh, -1) == 0
        else:
            control = self._no_change(-(self.L + deepen), hh)
            if self.first:
                control &= self._exits_so_far == 0
        return treated, control & ~treated

    def sample(self, h: int) -> Optional[pd.DataFrame]:
        """Regression sample at horizon ``h``, in the layout ``lp_did`` uses.

        Columns: unit, time, ``_dy`` (``Y_{t+h} - Y_{t-1}``), ``_delta_d``
        (1 for a treated observation) and the carried columns.
        """
        treated, control = self.masks(h)
        dy = _shift(self.Y, h, np.nan) - self._base
        # The observation at t must be a row of the data. Wherever the
        # stabilization window is in play, so must every period between a
        # lead and t (lpdid's rule on a panel with gaps); the pure first-entry
        # comparison has no such window and keeps the row.
        present = self._observed & self._base_clean
        if not (self.first and self.clean_controls != "stabilized"):
            for j in range(1, -h):
                present &= _shift(self._observed, -j, False)
        keep = (treated | control) & np.isfinite(dy) & present
        flat = keep.ravel()
        if not flat.any():
            return None
        out = self.frame.loc[flat, [self.unit, self.time] + self.carry].copy()
        out = out.loc[:, ~out.columns.duplicated()]
        out["_dy"] = dy.ravel()[flat]
        out["_delta_d"] = treated.ravel()[flat].astype(float)
        for c in self.carry:
            out = out[out[c].notna()]
        return out if len(out) else None

    def pooled_outcome(self, hs: List[int]) -> pd.DataFrame:
        """``mean_h Y_{t+h}`` over ``hs`` minus the baseline, per grid cell."""
        avg = np.mean([_shift(self.Y, h, np.nan) for h in hs], axis=0)
        out = self.frame[[self.unit, self.time]].copy()
        out["_dy_pooled"] = (avg - self._base).ravel()
        return out
