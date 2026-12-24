"""Diegert-Masten-Poirier regression sensitivity (closed-form part).

The identified set for the long-regression coefficient on the treatment
when the omitted variable may be correlated with the controls, indexed by
``rxbar`` (selection on unobservables relative to selection on the
comparison controls) and ``[clow, cbar]`` (bounds on the correlation of the
omitted variable with those controls), with the outcome equation left
unrestricted (``rybar = +inf``; ``_dmp_rybar`` has the bounded case). Sources: Theorems 1 and 3 and Corollary 1
of Diegert, Masten and Poirier (arXiv:2206.02303v6), with the bound
``zbar_X`` of their appendix equation (S18). This is the default analysis
of Stata ``regsensitivity`` (Diegert, Masten and Poirier) and of R
``regsensitivity``.

Everything depends on the data only through the covariance of
``(Y, X, W1)`` after partialling out the non-calibration controls ``W0``
(the FWL step of their Section 3.4), so the computation is closed form:
no optimiser, no simulation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility


@dataclass(frozen=True)
class DMPMoments:
    """The second moments the DMP bounds use."""

    beta_short: float
    beta_medium: float
    r2_short: float
    r2_medium: float
    var_y: float
    var_x: float
    var_x_resid: float
    r2_x_w1: float  # R^2 of X on the calibration controls (after W0)
    k: float  # var(Y perp X, W) / var(X perp W)
    n: int
    # coefficients of the whitened W1 in the medium regression, along and
    # across cov(W1, X), and the rank of W1
    g_along: float = 0.0
    g_across: float = 0.0
    rank: int = 1

    @property
    def geometry(self) -> Tuple[float, float, float, float, float]:
        """Inputs of the search with a bounded outcome equation."""
        wx = float(np.sqrt(self.var_x * self.r2_x_w1))
        return wx, self.g_along, self.g_across, self.var_x_resid, self.k


def _residualise(a: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``a`` minus its least-squares projection on ``[1, basis]``."""
    design = np.column_stack([np.ones(a.shape[0]), basis])
    q, _ = np.linalg.qr(design)
    return np.asarray(a - q @ (q.T @ a), dtype=float)


def _design_block(
    df: pd.DataFrame, columns: Sequence[str], absorb: Sequence[str]
) -> np.ndarray:
    blocks = [df[list(columns)].to_numpy(dtype=float)] if columns else []
    for col in absorb:
        dummies = pd.get_dummies(df[col].astype("category"), drop_first=True)
        blocks.append(dummies.to_numpy(dtype=float))
    if not blocks:
        return np.empty((len(df), 0))
    return np.column_stack(blocks)


def dmp_moments(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    compare: Optional[Sequence[str]],
    absorb: Sequence[str],
) -> DMPMoments:
    """Moments of ``(Y, X, W1)`` after partialling out ``W0``."""
    covariates = list(covariates)
    absorb = list(absorb)
    compare = list(covariates) if compare is None else list(compare)
    unknown = [c for c in compare if c not in covariates]
    if unknown:
        raise MethodIncompatibility(
            f"compare= names columns that are not in covariates: {unknown}.",
            recovery_hint="compare is the subset of covariates used to "
            "calibrate rxbar; list them in covariates too.",
            diagnostics={"compare": compare, "covariates": covariates},
        )
    if not compare:
        raise MethodIncompatibility(
            "The DMP analysis needs at least one comparison control.",
            recovery_hint="Pass covariates= (and optionally compare=).",
            diagnostics={"covariates": covariates},
        )
    controls = [c for c in covariates if c not in compare]
    used = [y, treat] + covariates + absorb
    df = data[used].dropna()
    n = len(df)
    w1 = df[compare].to_numpy(dtype=float)
    w0 = _design_block(df, controls, absorb)
    if n <= w0.shape[1] + w1.shape[1] + 2:
        raise DataInsufficient(
            "Too few complete observations for the DMP regressions.",
            recovery_hint="Drop controls or use more data.",
            diagnostics={"n": n, "n_controls": int(w0.shape[1] + w1.shape[1])},
        )
    yt = _residualise(df[y].to_numpy(dtype=float), w0)
    xt = _residualise(df[treat].to_numpy(dtype=float), w0)
    w1t = _residualise(w1, w0)

    # every variance below uses the same divisor, which cancels in ratios
    var_x = float(xt @ xt) / (n - 1)
    var_y = float(yt @ yt) / (n - 1)
    beta_short = float(xt @ yt) / float(xt @ xt)
    r2_short = float(xt @ yt) ** 2 / (float(xt @ xt) * float(yt @ yt))

    xr = _residualise(xt, w1t)
    var_x_resid = float(xr @ xr) / (n - 1)
    if var_x_resid <= 1e-12 * var_x:
        raise MethodIncompatibility(
            "The treatment is collinear with the controls.",
            recovery_hint="Drop the controls that determine the treatment.",
            diagnostics={"var_x": var_x, "var_x_resid": var_x_resid},
        )
    beta_medium = float(xr @ yt) / float(xr @ xr)
    yr = _residualise(yt, np.column_stack([xt, w1t]))
    r2_medium = 1.0 - float(yr @ yr) / float(yt @ yt)
    r2_x_w1 = 1.0 - float(xr @ xr) / float(xt @ xt)
    if r2_x_w1 < 1e-13:
        r2_x_w1 = 0.0  # orthogonal up to rounding
    u, sv, _ = np.linalg.svd(w1t, full_matrices=False)
    u = u[:, sv > 1e-10 * sv[0]] * np.sqrt(n - 1)
    cx = u.T @ xt / (n - 1)
    g = u.T @ (yt - beta_medium * xt) / (n - 1)
    size = float(np.sqrt(cx @ cx))
    along = float(g @ cx) / size if size > 0 else 0.0
    return DMPMoments(
        beta_short=beta_short,
        beta_medium=beta_medium,
        r2_short=r2_short,
        r2_medium=r2_medium,
        var_y=var_y,
        var_x=var_x,
        var_x_resid=var_x_resid,
        r2_x_w1=r2_x_w1,
        k=float(yr @ yr) / float(xr @ xr),
        n=n,
        g_along=along,
        g_across=float(np.sqrt(max(float(g @ g) - along * along, 0.0))),
        rank=int(u.shape[1]),
    )


def _m_of(r: float, clow: float, cbar: float) -> float:
    return max(min(r, cbar), clow)


def zbar_x(r: float, r2: float, clow: float, cbar: float) -> float:
    """Equation (S18) with ``var(X) = 1``, ``var(W1) = I``.

    ``||cov(W1, X)||`` is then ``sqrt(R^2_{X ~ W1})``.
    """
    if r * cbar >= 1.0:
        return float("inf")
    m = _m_of(r, clow, cbar)
    return float(r * np.sqrt(r2) * np.sqrt(1.0 - m * m) / (1.0 - r * m))


def dmp_bounds(mom: DMPMoments, r: float, clow: float, cbar: float) -> tuple:
    """Theorem 3: ``beta_med -/+ dev``, or ``(-inf, +inf)``."""
    z = zbar_x(r, mom.r2_x_w1, clow, cbar)
    # var(X perp W1) is 1 - R^2 under the normalisation var(X) = 1
    room = (1.0 - mom.r2_x_w1) - z * z
    if not np.isfinite(z) or room <= 0:
        return float("-inf"), float("inf")
    dev = np.sqrt(mom.k) * np.sqrt(z * z / room)
    return mom.beta_medium - dev, mom.beta_medium + dev


def dmp_breakdown(
    mom: DMPMoments, b: float, sign: str, clow: float, cbar: float
) -> float:
    """Largest ``rxbar`` with the hypothesis true on the whole set.

    ``sign='>'``: beta > b; ``'<'``: beta < b. Zero when the hypothesis
    already fails at ``rxbar = 0``; ``+inf`` when it never fails
    (``zbar_X`` stays below the threshold for every ``rxbar``).
    """
    gap = mom.beta_medium - b if sign == ">" else b - mom.beta_medium
    if gap <= 0:
        return 0.0
    r2 = mom.r2_x_w1
    t = gap * gap / mom.k
    # dev(z) = gap  <=>  z^2 / (1 - R^2 - z^2) = t
    z_star = np.sqrt(t * (1.0 - r2) / (1.0 + t))
    if r2 <= 0:
        return float("inf")
    # zbar_X(r) is continuous and increasing in r; solve on each piece of
    # m(r) = max(min(r, cbar), clow) and keep the solution in its piece.
    a = np.sqrt(r2)
    # r < clow: m = clow
    if clow > 0:
        r_lo = z_star / (a * np.sqrt(1.0 - clow * clow) + z_star * clow)
        if r_lo <= clow:
            return float(r_lo)
    # clow <= r <= cbar: m = r, zbar = r a / sqrt(1 - r^2)
    r_mid = z_star / np.sqrt(a * a + z_star * z_star)
    if r_mid <= cbar:
        return float(r_mid)
    # r > cbar: m = cbar (finite only while r cbar < 1)
    return float(z_star / (a * np.sqrt(1.0 - cbar * cbar) + z_star * cbar))


def _grid(values: Any, name: str, default: Any) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(default if values is None else values, dtype=float))
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise MethodIncompatibility(
            f"{name} must hold finite non-negative values.",
            recovery_hint=f"e.g. {name}=[0, 0.5, 1].",
            diagnostics={name: np.asarray(arr).tolist()},
        )
    return arr


def _rybars(rybar: Any) -> List[Any]:
    """The values of ``rybar``; ``'rxbar'`` ties it to ``rxbar``."""
    if rybar is None:
        return [float("inf")]
    if isinstance(rybar, str):
        if rybar == "rxbar":
            return ["rxbar"]
        values = np.array([np.nan])
    else:
        values = np.atleast_1d(np.asarray(rybar, dtype=float))
    if values.size == 0 or np.isnan(values).any() or (values < 0).any():
        raise MethodIncompatibility(
            "rybar must hold non-negative values or be 'rxbar'.",
            recovery_hint="None leaves the outcome equation free; 'rxbar' "
            "moves both bounds together.",
            diagnostics={"rybar": str(rybar)},
        )
    return [float(v) for v in values]


def _at(rybar: Any, r: float) -> float:
    return float(r) if rybar == "rxbar" else float(rybar)


def _bounds(mom: DMPMoments, r: float, clow: float, cbar: float, rybar: Any) -> tuple:
    ry = _at(rybar, r)
    if np.isinf(ry):
        return dmp_bounds(mom, r, clow, cbar)
    from ._dmp_rybar import rybar_bounds

    return rybar_bounds(
        mom.geometry, mom.beta_medium, r, ry, clow, cbar, min(mom.rank, 2)
    )


def _breakdown(
    mom: DMPMoments, b: float, sign: str, clow: float, cbar: float, rybar: Any
) -> float:
    start = dmp_breakdown(mom, b, sign, clow, cbar)
    if rybar != "rxbar" and np.isinf(rybar) or not 0 < start < np.inf:
        return start
    from ._dmp_rybar import rybar_breakdown

    return rybar_breakdown(
        mom.geometry,
        mom.beta_medium,
        b,
        sign,
        None if rybar == "rxbar" else float(rybar),
        clow,
        cbar,
        min(mom.rank, 2),
        start,
    )


def run_dmp(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    compare: Optional[Sequence[str]],
    absorb: Sequence[str],
    rxbar: Any,
    cbar: Any,
    clow: float,
    beta: Any,
    hypothesis: str,
    n_grid: int,
    rybar: Any = None,
) -> dict:
    """Bounds over ``rxbar x cbar`` and breakdown points over the swept input."""
    mom = dmp_moments(data, y, treat, covariates, compare, absorb)
    cbars = _grid(cbar, "cbar", 1.0)
    betas = np.atleast_1d(np.asarray(beta, dtype=float))
    if np.any(cbars > 1):
        raise MethodIncompatibility(
            "cbar bounds a correlation: it must lie in [0, 1].",
            recovery_hint="cbar=1 leaves the controls' endogeneity unrestricted.",
            diagnostics={"cbar": cbars.tolist()},
        )
    clow = float(clow)
    if not (0.0 <= clow <= cbars.min()) or clow >= 1.0:
        raise MethodIncompatibility(
            "clow must satisfy 0 <= clow <= min(cbar) and clow < 1.",
            recovery_hint="clow=0 (the default) asserts nothing beyond cbar.",
            diagnostics={"clow": clow, "cbar": cbars.tolist()},
        )
    if betas.size == 0 or not np.all(np.isfinite(betas)):
        raise MethodIncompatibility(
            "beta must be a finite number or sequence of numbers.",
            recovery_hint="e.g. beta=0 with hypothesis='greater'.",
            diagnostics={"beta": np.asarray(beta).tolist()},
        )
    rybars = _rybars(rybar)
    if sum(v > 1 for v in (cbars.size, betas.size, len(rybars))) > 1:
        raise MethodIncompatibility(
            "Sweep either cbar, beta or rybar, not both (as regsensitivity).",
            recovery_hint="Pass a sequence for one of them and single "
            "values for the others.",
            diagnostics={
                "cbar": cbars.tolist(),
                "beta": betas.tolist(),
                "rybar": [str(v) for v in rybars],
            },
        )
    if hypothesis == "sign":
        if np.any(betas != 0):
            raise MethodIncompatibility(
                "hypothesis='sign' tests sign(beta_long) = sign(beta_medium); "
                "it takes no beta value.",
                recovery_hint="Use hypothesis='greater' (beta > b) or 'less' "
                "(beta < b) with beta=b.",
                diagnostics={"beta": betas.tolist()},
            )
        sign = ">" if mom.beta_medium >= 0 else "<"
    else:
        sign = ">" if hypothesis == "greater" else "<"

    if mom.r2_x_w1 <= 1e-12:
        warnings.warn(
            "The treatment is (numerically) unrelated to the comparison "
            "controls, so rxbar calibrates against nothing: the DMP set is "
            "{beta_medium} for every rxbar and no conclusion breaks down "
            "(their Assumption A4 fails).",
            UserWarning,
            stacklevel=3,
        )

    c_main, ry_main = float(cbars.max()), rybars[-1]
    b_main = float(betas[0])
    if len(rybars) > 1:
        frontier = pd.DataFrame(
            {
                "rybar": rybars,
                "breakdown": [
                    _breakdown(mom, b_main, sign, clow, c_main, v) for v in rybars
                ],
            }
        )
    elif cbars.size > 1:
        points = [_breakdown(mom, b_main, sign, clow, float(c), ry_main) for c in cbars]
        frontier = pd.DataFrame({"cbar": cbars, "breakdown": points})
    else:
        points = [_breakdown(mom, float(b), sign, clow, c_main, ry_main) for b in betas]
        frontier = pd.DataFrame({"beta": betas, "breakdown": points})
    bp_main = _breakdown(mom, b_main, sign, clow, c_main, ry_main)
    top = 2.0 * bp_main if np.isfinite(bp_main) else 1.0
    free = all(np.isinf(v) for v in rybars if v != "rxbar") and "rxbar" not in rybars
    # a bounded outcome equation takes a search at every point
    size = n_grid if free else min(n_grid, 21)
    rx = _grid(rxbar, "rxbar", np.linspace(0.0, max(1.0, top), size))
    idset = pd.DataFrame(
        [
            (float(r), _at(v, r), float(c)) + _bounds(mom, float(r), clow, float(c), v)
            for v in rybars
            for c in cbars
            for r in rx
        ],
        columns=["rxbar", "rybar", "cbar", "lower", "upper"],
    )
    main = idset[(idset["cbar"] == c_main)].iloc[-rx.size :]
    if free:
        idset = idset.drop(columns="rybar")
    return {
        "moments": mom,
        "sign": sign,
        "hypothesis_value": float(betas[0]),
        "breakdown_point": float(bp_main),
        "breakdown_frontier": frontier,
        "identified_set": idset,
        "rxbar": rx,
        "cbar_main": c_main,
        "rybar_main": ry_main,
        "main": main,
        "clow": clow,
    }
