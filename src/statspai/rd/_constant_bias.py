"""Extrapolation of RD effects between two cutoffs under a constant bias.

Section 3 of Cattaneo, Keele, Titiunik and Vazquez-Bare (2021). Units face
one of two cutoffs ``l < h``. For ``l < x <= h`` the units of cutoff ``l``
are treated and those of cutoff ``h`` are not, and if the two control
regression functions differ by a constant,

    tau_l(x) = mu_1l(x) - mu_0h(x) - [mu_0l(l) - mu_0h(l)].

Each term is a local polynomial fit on the units of one cutoff and one
treatment status, with its own MSE-optimal bandwidth and robust bias
correction. Only the two fits on the controls of ``h`` share observations.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

_PARALLEL_DEGREE = 2


def pick_cutoffs(
    group: np.ndarray, cutoffs: Optional[Any], cutoff_var: str
) -> Tuple[float, float]:
    """The low and the high cutoff, checked against the cutoff column."""
    present = np.unique(group)
    wanted = present if cutoffs is None else np.unique(np.asarray(cutoffs, float))
    missing = [float(c) for c in wanted if c not in present]
    if missing:
        raise MethodIncompatibility(
            f"rd_multi_extrapolate: no unit has cutoff {missing} in "
            f"{cutoff_var!r}, which holds {present[:10].tolist()}.",
            recovery_hint="Pass two values that occur in the cutoff column.",
        )
    if wanted.size != 2:
        raise MethodIncompatibility(
            "rd_multi_extrapolate(method='constant_bias') compares the units "
            f"of two cutoffs; got {wanted.size}.",
            recovery_hint="Pass cutoffs=[low, high], one pair at a time.",
        )
    return float(wanted[0]), float(wanted[1])


def _parallel_test(y: np.ndarray, x: np.ndarray, high: np.ndarray) -> Dict[str, Any]:
    """F test that the two control curves below ``l`` are parallel.

    Quadratic in the score, interacted with the cutoff group; classical
    least-squares variance.
    """
    n, k = len(y), 2 * (_PARALLEL_DEGREE + 1)
    out: Dict[str, Any] = {
        "degree": _PARALLEL_DEGREE,
        "n_obs": n,
        "f_stat": float("nan"),
        "df": (_PARALLEL_DEGREE, n - k),
        "p_value": float("nan"),
    }
    sizes = [np.unique(x[high == g]).size for g in (False, True)]
    if n <= k or min(sizes) <= _PARALLEL_DEGREE:
        return out
    z = (x - x.mean()) / x.std()
    powers = np.vander(z, _PARALLEL_DEGREE + 1, increasing=True)
    g = high.astype(float)[:, None]

    def ssr(design: np.ndarray) -> float:
        resid = y - design @ _lstsq(design, y, rcond=None)[0]
        return float(resid @ resid)

    restricted = ssr(np.hstack([powers, g]))
    full = ssr(np.hstack([powers, g * powers]))
    if full <= 1e-20 * float(y @ y):
        return out
    f = (restricted - full) / _PARALLEL_DEGREE / (full / (n - k))
    out["f_stat"] = f
    out["p_value"] = float(stats.f.sf(f, _PARALLEL_DEGREE, n - k))
    return out


def constant_bias_fit(
    y: np.ndarray,
    x: np.ndarray,
    group: np.ndarray,
    low: float,
    high: float,
    eval_points: np.ndarray,
    h: Optional[float],
    kernel: str,
    alpha: float,
) -> Dict[str, Any]:
    """Estimates, standard errors and covariances at every evaluation point."""
    from ..nonparametric.lprobust_grid import lprobust

    outside = eval_points[(eval_points < low) | (eval_points > high)]
    if outside.size:
        raise MethodIncompatibility(
            "rd_multi_extrapolate(method='constant_bias') identifies effects "
            f"for {low:g} <= x <= {high:g} only; got "
            f"{np.round(outside[:5], 6).tolist()}.",
            recovery_hint="Keep eval_points between the two cutoffs.",
        )
    in_low, in_high = group == low, group == high
    cells = {
        "treated units of the low cutoff": in_low & (x >= low),
        "control units of the low cutoff": in_low & (x < low),
        "control units of the high cutoff": in_high & (x < high),
    }

    def fit(cell: str, points: np.ndarray) -> Any:
        rows = cells[cell]
        frame = pd.DataFrame({"y": y[rows], "x": x[rows]})
        try:
            return lprobust(
                frame,
                "y",
                "x",
                eval_points=list(points),
                h=h,
                bwselect=None if h is not None else "mse-dpi",
                kernel=kernel,
                covgrid=True,
            )
        except DataInsufficient as exc:
            raise DataInsufficient(
                f"rd_multi_extrapolate: too few {cell} ({int(rows.sum())}): {exc}",
                recovery_hint="Widen h, or choose cutoffs with more units.",
            ) from exc

    treated = fit("treated units of the low cutoff", eval_points)
    low_control = fit("control units of the low cutoff", np.array([low]))
    # first point: the low cutoff, for the bias; then the evaluation points
    high_control = fit("control units of the high cutoff", np.r_[low, eval_points])

    # tau = A_t mu_1l(x) - mu_0l(l) + C mu_0h(l, x_1, ..., x_m)
    m = len(eval_points)
    contrast = np.hstack([np.ones((m, 1)), -np.eye(m)])
    out: Dict[str, Any] = {}
    for kind, value, cov in (
        ("us", "tau_us", "cov_us"),
        ("rb", "tau_bc", "cov_rb"),
    ):
        mu_t = treated.table[value].to_numpy()
        mu_l = float(low_control.table[value].iloc[0])
        mu_h = high_control.table[value].to_numpy()
        V_h = getattr(high_control, cov).to_numpy()
        V = (
            getattr(treated, cov).to_numpy()
            + float(getattr(low_control, cov).iloc[0, 0])
            + contrast @ V_h @ contrast.T
        )
        bias = mu_l - mu_h[0]
        var_bias = float(getattr(low_control, cov).iloc[0, 0]) + V_h[0, 0]
        out[kind] = {
            "tau": mu_t - mu_h[1:] - bias,
            "naive": mu_t - mu_h[1:],
            "cov": V,
            "bias": bias,
            "bias_se": float(np.sqrt(var_bias)),
        }
    z = float(stats.norm.ppf(1 - alpha / 2))
    tau, se = out["rb"]["tau"], np.sqrt(np.diag(out["rb"]["cov"]))
    out["detail"] = pd.DataFrame(
        {
            "x_value": eval_points,
            "cate_extrapolated": tau,
            "se": se,
            "ci_lower": tau - z * se,
            "ci_upper": tau + z * se,
            "cate_conventional": out["us"]["tau"],
            "se_conventional": np.sqrt(np.diag(out["us"]["cov"])),
            "naive_difference": out["us"]["naive"],
            "h_treated": treated.table["h"].to_numpy(),
            "h_control": high_control.table["h"].to_numpy()[1:],
            "n_treated": treated.table["N"].to_numpy(),
            "n_control": high_control.table["N"].to_numpy()[1:],
        }
    )
    rb = out["rb"]
    out["bias"] = {
        "estimate": out["us"]["bias"],
        "estimate_robust": rb["bias"],
        "se_robust": rb["bias_se"],
        "ci": (rb["bias"] - z * rb["bias_se"], rb["bias"] + z * rb["bias_se"]),
        "h_low": float(low_control.table["h"].iloc[0]),
        "h_high": float(high_control.table["h"].iloc[0]),
        "n_low": int(low_control.table["N"].iloc[0]),
        "n_high": int(high_control.table["N"].iloc[0]),
    }
    below = (in_low | in_high) & (x < low)
    out["parallel_test"] = _parallel_test(y[below], x[below], in_high[below])
    out["n_units"] = {"low": int(in_low.sum()), "high": int(in_high.sum())}
    return out
