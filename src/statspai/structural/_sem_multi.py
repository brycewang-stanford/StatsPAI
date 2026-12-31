"""Structural equation models with sampling weights and multiple groups.

Each group has its own parameter table, sample moments and implied moments
(:mod:`._sem_table`); the free parameters of all groups are numbered
together, and those that a label or ``group_equal=`` ties share a number. The
fit minimises ``sum_g W_g F_g / W`` over them, with ``W_g`` the group's sum of
weights (its size without weights).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize

from .._deferred import stats
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._sem_engine import _OP, _columns, _ncp
from ._sem_missing import _patterns, _saturated_moments
from ._sem_table import (
    Layout,
    Moments,
    Table,
    n_moments,
    parameter_table,
    parameter_unit,
    variable_units,
    variables,
)

EQUAL = (
    "loadings",
    "intercepts",
    "regressions",
    "residuals",
    "residual_covariances",
    "means",
    "lv_variances",
    "lv_covariances",
)


def split_spec(spec: Dict[str, Any], g: int, n_groups: int) -> Dict[str, Any]:
    """The model of group ``g``: element ``g`` of every ``c(...)``."""

    def pick(x: Any) -> Any:
        if not isinstance(x, tuple):
            return x
        if len(x) != n_groups:
            raise MethodIncompatibility(
                f"path_analysis: a c(...) modifier has {len(x)} elements for "
                f"{n_groups} group(s).",
                recovery_hint="Give one label, number or NA per group, in the "
                "order of the group levels; c() needs group=.",
            )
        return x[g]

    out = dict(spec)
    for key in ("loadings", "regressions", "covariances"):
        out[key] = [(a, b, pick(lab), pick(fx)) for a, b, lab, fx in spec[key]]
    out["intercepts"] = [(v, pick(lab), pick(fx)) for v, lab, fx in spec["intercepts"]]
    return out


class _Group(NamedTuple):
    level: Any
    rows: np.ndarray  # positions in the estimation frame
    Z: np.ndarray
    w: np.ndarray
    size: float
    patterns: List[Dict[str, Any]]
    zbar: np.ndarray
    S: np.ndarray
    floor: float
    table: Table
    moments: Moments
    where: np.ndarray  # local free parameter -> global
    mean_on: bool

    def implied(self, theta: np.ndarray) -> Dict[str, np.ndarray]:
        """Implied moments at the global parameters. Without a mean
        structure the means are the sample ones."""
        mom = self.moments.implied(theta[self.where])
        if not self.mean_on:
            mom["mu"] = self.zbar
        return mom

    def jacobian(self, mom: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        dS, dM = self.moments.jacobian(mom)
        return dS, dM if self.mean_on else np.zeros_like(dM)


def _casewise(
    Sigma: np.ndarray, mu: np.ndarray, patterns: List[Dict[str, Any]]
) -> Optional[float]:
    """-2 log likelihood of a group, less its constant."""
    total = 0.0
    for g in patterns:
        o = g["idx"]
        Sg = Sigma[np.ix_(o, o)]
        sgn, logdet = np.linalg.slogdet(Sg)
        if sgn <= 0 or not np.isfinite(logdet):
            return None
        inv = np.linalg.inv(Sg)
        d = g["mean"] - mu[o]
        total += g["n"] * (logdet + float(np.sum(g["S"] * inv)) + float(d @ inv @ d))
    return total


def _derivatives(
    Sigma: np.ndarray, mu: np.ndarray, patterns: List[Dict[str, Any]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Of :func:`_casewise` with respect to Sigma and mu, complex-safe."""
    p = len(mu)
    G = np.zeros((p, p), dtype=Sigma.dtype)
    v = np.zeros(p, dtype=Sigma.dtype)
    for g in patterns:
        o = g["idx"]
        Sg = Sigma[np.ix_(o, o)]
        inv = np.linalg.inv(Sg)
        w = inv @ (g["mean"] - mu[o])
        G[np.ix_(o, o)] += g["n"] * (inv @ (Sg - g["S"]) @ inv - np.outer(w, w))
        v[o] -= 2.0 * g["n"] * w
    return G, v


def _row_scores(
    grp: _Group, Sigma: np.ndarray, mu: np.ndarray, dS: np.ndarray, dM: np.ndarray
) -> np.ndarray:
    """Derivatives of each row's log likelihood in the local parameters."""
    out = np.zeros((len(grp.rows), dS.shape[0]))
    for g in grp.patterns:
        o = g["idx"]
        inv = np.linalg.inv(Sigma[np.ix_(o, o)])
        u = (grp.Z[np.ix_(g["rows"], o)] - mu[o]) @ inv
        dSo = dS[:, o][:, :, o]
        quad = np.einsum("ni,kij,nj->nk", u, dSo, u)
        out[g["rows"]] = (
            0.5 * (quad - np.einsum("ij,kji->k", inv, dSo)) + u @ dM[:, o].T
        )
    return out


def _kind_of(e: Dict[str, Any], p: int) -> str:
    if e["kind"] == "load":
        return "loadings"
    if e["kind"] == "reg":
        return "regressions"
    lat = e["i"] >= p
    if e["kind"] == "int":
        return "means" if lat else "intercepts"
    if e["i"] == e["j"]:
        return "lv_variances" if lat else "residuals"
    return "lv_covariances" if lat and e["j"] >= p else "residual_covariances"


def _group_levels(col: pd.Series) -> List[Any]:
    if isinstance(col.dtype, pd.CategoricalDtype):
        have = set(col.unique())
        return [v for v in col.cat.categories if v in have]
    return sorted(col.unique())


def _saturated_trace(grp: _Group, lay: Layout) -> float:
    """``tr(A^{-1} B)`` of the unrestricted model of a group: regressions of
    every endogenous variable on the exogenous ones with free intercepts and
    residual covariances (the latter alone without a mean structure)."""
    ov_y, ov_x = lay.ov_y, lay.ov_x
    q, _, _, p, _ = lay.sizes
    spec: Dict[str, Any] = {
        "loadings": [],
        "regressions": [(a, b, None, None) for a in ov_y for b in ov_x],
        "covariances": [
            (ov_y[i], ov_y[j], None, None) for i in range(q) for j in range(i)
        ],
        "intercepts": [(v, None, None) for v in ov_y] if grp.mean_on else [],
    }
    flat = Layout(ov_y, ov_x, [], ov_y + ov_x, set(), set(ov_y), set(ov_x))
    table = parameter_table(
        spec,
        flat,
        mean_on=grp.mean_on,
        std_lv=False,
        growth=False,
        auto_cov_y=False,
    )
    free = grp._replace(
        table=table,
        moments=Moments(flat, table, grp.S[q:, q:], grp.zbar[q:]),
        where=np.arange(table.n_free),
    )
    slope = np.linalg.solve(grp.S[q:, q:], grp.S[q:, :q]).T if ov_x else None
    Psi = grp.S[:q, :q] - (slope @ grp.S[q:, :q] if slope is not None else 0.0)
    theta = np.zeros(table.n_free)
    for e in table.entries:
        i, j = e["i"], e["j"]
        if e["kind"] == "reg":
            assert slope is not None
            theta[e["free"]] = slope[i, j - q]
        elif e["kind"] == "psi":
            theta[e["free"]] = Psi[i, j]
        else:
            theta[e["free"]] = grp.zbar[i] - (
                float(slope[i] @ grp.zbar[q:]) if slope is not None else 0.0
            )
    A, B = _sandwich_parts(theta, [free], None)
    return float(np.trace(np.linalg.solve(A, B)))


def _sandwich_parts(
    theta: np.ndarray,
    groups: Sequence[_Group],
    clusters: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Observed information, and the cross-product of the weighted scores."""
    P = theta.size
    A: np.ndarray = np.zeros((P, P))
    B: np.ndarray = np.zeros((P, P))
    stacked, codes = [], []
    for grp in groups:
        for j in range(P):
            if j not in grp.where:
                continue
            t = theta.astype(complex)
            t[j] += 1e-30j
            mom = grp.implied(t)
            dS, dM = grp.jacobian(mom)
            G, v = _derivatives(mom["Sigma"], mom["mu"], grp.patterns)
            grad = np.einsum("ij,kij->k", G, dS) + dM @ v
            np.add.at(A[:, j], grp.where, 0.5 * np.imag(grad) / 1e-30)
        mom = grp.implied(theta)
        dS, dM = grp.jacobian(mom)
        row = grp.w[:, None] * _row_scores(grp, mom["Sigma"], mom["mu"], dS, dM)
        full = np.zeros((len(row), P))
        np.add.at(full.T, grp.where, row.T)
        if clusters is None:
            B += full.T @ full
        else:
            stacked.append(full)
            codes.append(clusters[grp.rows])
    if clusters is not None:
        c = np.concatenate(codes)
        total = np.zeros((int(c.max()) + 1, P))
        np.add.at(total, c, np.vstack(stacked))
        n_c = len(np.unique(c))
        B = n_c / (n_c - 1.0) * total.T @ total
    return 0.5 * (A + A.T), B


def fit_sem_multi(
    spec: Dict[str, Any],
    data: pd.DataFrame,
    *,
    se: str,
    alpha: float,
    meanstructure: bool,
    std_lv: bool,
    growth: bool,
    auto_cov_y: bool,
    evaluate: Callable[[str, Dict[str, float]], float],
    missing: str,
    rmsea_divisor: str,
    group: Optional[str],
    group_equal: Sequence[str],
    weights: Optional[str],
    cluster: Optional[str],
) -> Dict[str, Any]:
    """Pieces of the result object. Groups, clusters and incomplete data
    imply a mean structure, as in lavaan."""
    lay = variables(spec, data)
    q, k, n_lat, p, _ = lay.sizes
    names = lay.names
    mean_on = bool(
        meanstructure
        or growth
        or spec["intercepts"]
        or missing == "fiml"
        or group is not None
        or cluster is not None
    )
    extra = [c for c in (group, weights, cluster) if c is not None]
    lost = [c for c in extra if c not in data.columns]
    if lost:
        raise ColumnNotFound.from_missing(
            lost,
            list(data.columns),
            message=f"path_analysis: column(s) {lost} not in data.",
        )
    frame = _columns(data, lay.ov_y + lay.ov_x)
    usable = data[extra].notna().all(axis=1) if extra else frame.index == frame.index
    usable = np.asarray(usable, dtype=bool)
    if missing == "fiml":
        usable = usable & frame[lay.ov_y].notna().any(axis=1).to_numpy()
        if k:
            usable = usable & frame[lay.ov_x].notna().all(axis=1).to_numpy()
    else:
        usable = usable & frame.notna().all(axis=1).to_numpy()
    w_all = np.ones(len(data))
    if weights is not None:
        w_all = pd.to_numeric(data[weights], errors="coerce").to_numpy(dtype=float)
        if np.any(w_all[usable] < 0):
            raise MethodIncompatibility(
                "path_analysis: weights must not be negative.",
                recovery_hint="Drop the rows with a negative weight.",
            )
        usable = usable & (w_all > 0)
    n_all = len(frame)
    frame = frame[usable]
    n = len(frame)
    Z = frame.to_numpy()
    w = w_all[usable]
    w = w * (n / w.sum()) if n else w  # they sum to the number of rows
    codes = None
    if cluster is not None:
        codes = pd.factorize(data.loc[usable, cluster])[0]
        if codes.max(initial=0) < 1:
            raise DataInsufficient(
                "path_analysis: clustered standard errors need two clusters.",
                recovery_hint="Choose another cluster variable.",
            )
    if group is None:
        levels: List[Any] = [None]
        member: List[np.ndarray] = [np.arange(n)]
    else:
        col = data.loc[usable, group]
        levels = _group_levels(col)
        member = [np.flatnonzero((col == v).to_numpy()) for v in levels]
        if len(levels) < 2:
            raise DataInsufficient(
                f"path_analysis: {group!r} has one level among the usable rows.",
                recovery_hint="Drop group=.",
            )

    # ---- one table per group, one numbering ------------------------------
    equal = set(group_equal)
    number: Dict[Any, int] = {}
    owner: List[Tuple[int, Dict[str, Any]]] = []
    groups: List[_Group] = []
    for g, (level, rows) in enumerate(zip(levels, member)):
        if len(rows) <= p + 1:
            raise DataInsufficient(
                f"path_analysis: {len(rows)} usable rows for {p} variables"
                + (f" in group {level!r}." if group is not None else "."),
                recovery_hint="Merge small groups.",
            )
        table = parameter_table(
            split_spec(spec, g, len(levels)),
            lay,
            mean_on=mean_on,
            std_lv=std_lv,
            growth=growth,
            auto_cov_y=auto_cov_y,
            free_latent_means=g > 0 and "intercepts" in equal and "means" not in equal,
            free_latent_variances=(
                g > 0 and "loadings" in equal and "lv_variances" not in equal
            ),
        )
        where = np.zeros(table.n_free, dtype=int)
        for e in table.entries:
            if e["free"] is None:
                continue
            kind = _kind_of(e, p)
            key: Any = (g, e["kind"], e["i"], e["j"])
            if e["label"]:
                key = e["label"]
            elif kind in equal:
                key = ("=", e["kind"], e["i"], e["j"])
            if key not in number:
                number[key] = len(number)
                owner.append((g, e))
            where[e["free"]] = number[key]
        Zg, wg = Z[rows], w[rows]
        size = float(wg.sum())
        pats = _patterns(Zg, wg)
        if len(pats) == 1:
            zbar, S = pats[0]["mean"], pats[0]["S"]
        else:
            zbar, S = _saturated_moments(Zg, pats, wg)
        sizes = np.sqrt(np.diag(S))
        if np.any(sizes <= 0) or _matrix_rank(S / np.outer(sizes, sizes)) < p:
            raise DataInsufficient(
                "path_analysis: the variables are linearly dependent"
                + (f" in group {level!r}" if group is not None else "")
                + "; the sample covariance matrix is singular.",
                recovery_hint="Drop a variable that is constant or a sum of others.",
            )
        floor = _casewise(S, zbar, pats)
        assert floor is not None
        groups.append(
            _Group(
                level=level,
                rows=rows,
                Z=Zg,
                w=wg,
                size=size,
                patterns=pats,
                zbar=zbar,
                S=S,
                floor=floor,
                table=table,
                moments=Moments(lay, table, S[q:, q:], zbar[q:]),
                where=where,
                mean_on=mean_on,
            )
        )
    n_free = len(number)
    total_moments = len(groups) * n_moments(lay, mean_on)
    df_model = total_moments - n_free
    if df_model < 0:
        raise MethodIncompatibility(
            f"path_analysis: the model has {n_free} free parameters and only "
            f"{total_moments} moments; it is not identified.",
            recovery_hint="Remove a path or a residual covariance, or add "
            "indicators or equality constraints.",
        )

    # ---- fit --------------------------------------------------------------
    def objective(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        F, grad = 0.0, np.zeros(n_free)
        for grp in groups:
            try:
                mom = grp.implied(theta)
                part = _casewise(mom["Sigma"], mom["mu"], grp.patterns)
            except np.linalg.LinAlgError:
                part = None
            if part is None:
                return 1e10, np.zeros(n_free)
            dS, dM = grp.jacobian(mom)
            G, v = _derivatives(mom["Sigma"], mom["mu"], grp.patterns)
            F += part - grp.floor
            np.add.at(grad, grp.where, np.einsum("ij,kij->k", G, dS) + dM @ v)
        return F / n, grad / n

    def information(theta: np.ndarray) -> np.ndarray:
        """Expected information per row."""
        out = np.zeros((n_free, n_free))
        for grp in groups:
            mom = grp.implied(theta)
            dS, dM = grp.jacobian(mom)
            part = np.zeros((len(grp.where),) * 2)
            for g in grp.patterns:
                o = g["idx"]
                inv = np.linalg.inv(mom["Sigma"][np.ix_(o, o)])
                half = np.einsum("aij,jk->aik", dS[:, o][:, :, o], inv)
                part += (g["n"] / n) * (
                    0.5 * np.einsum("aij,bji->ab", half, half)
                    + dM[:, o] @ inv @ dM[:, o].T
                )
            np.add.at(out, np.ix_(grp.where, grp.where), part)
        return out

    units = [variable_units(lay, grp.table, grp.S) for grp in groups]
    unit = np.array([parameter_unit(e, units[g]) for g, e in owner], dtype=float)
    start = np.zeros(n_free)
    for number_, (g, e) in enumerate(owner):
        i, j = e["i"], e["j"]
        if e["kind"] == "load":
            start[number_] = unit[number_]
        elif e["kind"] == "psi" and i == j:
            start[number_] = 0.05 * unit[number_] if i >= p else 0.5 * groups[g].S[i, i]
        elif e["kind"] == "int" and i < p:
            start[number_] = groups[g].zbar[i]
    theta = _minimise(objective, information, start, unit)
    F_min = max(objective(theta)[0], 0.0)

    # ---- covariance --------------------------------------------------------
    fit: Dict[str, Any] = {}
    A, B = _sandwich_parts(theta, groups, codes)
    info = n * information(theta) if se == "standard" and missing != "fiml" else A
    d = np.sqrt(np.abs(np.diag(info)))
    if n_free and (not np.all(d > 0) or np.linalg.cond(info / np.outer(d, d)) > 1e12):
        raise DataInsufficient(
            "path_analysis: the information matrix is singular; some parameters "
            "are not identified.",
            recovery_hint="A latent variable needs a scale (a fixed loading or "
            "variance) and enough indicators; with equal intercepts its mean is "
            "fixed in one group.",
        )
    inv = np.linalg.inv(info / np.outer(d, d)) / np.outer(d, d)
    vcov = inv @ B @ inv if se == "sandwich" else inv
    if se == "sandwich" and df_model > 0 and codes is None:
        gap = sum(_saturated_trace(grp, lay) for grp in groups)
        fit["scaling_factor"] = (gap - float(np.trace(inv @ B))) / df_model

    # ---- fit measures --------------------------------------------------------
    chisq = n * F_min
    logl, base_chisq, resid2 = 0.0, 0.0, 0.0
    moms = [grp.implied(theta) for grp in groups]
    rows_i, cols_i = np.tril_indices(p)
    for grp, mom in zip(groups, moms):
        xx = 0.0
        if k:
            xx = float(np.linalg.slogdet(grp.S[q:, q:])[1]) + k
        part = _casewise(mom["Sigma"], mom["mu"], grp.patterns)
        assert part is not None
        cells = sum(g["n"] * len(g["idx"]) for g in grp.patterns)
        logl -= 0.5 * (cells * math.log(2 * math.pi) + part)
        logl += 0.5 * grp.size * (k * math.log(2 * math.pi) + xx)
        base = grp.size * xx
        for j in range(q):
            on = ~np.isnan(grp.Z[:, j])
            v, z = grp.w[on], grp.Z[on, j]
            s2 = float(v @ (z - v @ z / v.sum()) ** 2 / v.sum())
            base += float(v.sum()) * (math.log(s2) + 1.0)
        base_chisq += base - grp.floor
        sd_ = np.sqrt(np.diag(grp.S))
        r = ((grp.S - mom["Sigma"]) / np.outer(sd_, sd_))[rows_i, cols_i]
        if mean_on:
            r = np.concatenate([r, (grp.zbar - mom["mu"]) / sd_])
        resid2 += grp.size / n * math.sqrt(float(np.mean(r**2)))
    base_df = len(groups) * (p * (p + 1) // 2 - k * (k + 1) // 2 - q)
    fit.update(
        _measures(chisq, df_model, base_chisq, base_df, n, len(groups), rmsea_divisor)
    )
    fit.update(
        srmr=resid2,
        logl=float(logl),
        aic=float(-2 * logl + 2 * n_free),
        bic=float(-2 * logl + math.log(n) * n_free),
        npar=n_free,
    )
    if "scaling_factor" in fit:
        c = fit["scaling_factor"]
        fit["chisq_scaled"] = float(chisq / c) if c > 0 else float("nan")
        fit["pvalue_scaled"] = (
            float(stats.chi2.sf(chisq / c, df_model)) if c > 0 else float("nan")
        )

    negative = [
        names[e["i"]] + (f" [{levels[g]}]" if group is not None else "")
        for number_, (g, e) in enumerate(owner)
        if e["kind"] == "psi" and e["i"] == e["j"] and theta[number_] < 0
    ]
    if negative:
        warnings.warn(
            "path_analysis: the estimated variance of "
            + ", ".join(negative)
            + " is negative (a Heywood case).",
            RuntimeWarning,
            stacklevel=3,
        )
    labels = {key: i for key, i in number.items() if isinstance(key, str)}
    params = _parameters(
        spec, lay, groups, moms, theta, vcov, unit, labels, group, alpha, evaluate
    )
    return {
        "params": params,
        "fit": fit,
        **_matrices(lay, groups, moms, frame, group),
        "vcov": _named_vcov(vcov, owner, levels, names, group, p),
        "n_obs": int(n),
        "n_dropped": int(n_all - n),
        "n_patterns": max(len(grp.patterns) for grp in groups),
        "group_sizes": (
            None
            if group is None
            else pd.Series({grp.level: len(grp.rows) for grp in groups}, name="n")
        ),
    }


def _minimise(
    objective: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    information: Callable[[np.ndarray], np.ndarray],
    start: np.ndarray,
    unit: np.ndarray,
) -> np.ndarray:
    """BFGS, then Fisher scoring to machine precision. Steps and stopping
    rules apply to ``theta / unit``, the parameters of variables of size
    one."""
    if not start.size:
        return start

    def scaled(t: np.ndarray) -> Tuple[float, np.ndarray]:
        value, slope = objective(t * unit)
        return value, slope * unit

    res = optimize.minimize(
        scaled,
        start / unit,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 5000},
    )
    theta = np.asarray(res.x) * unit
    for _ in range(200):
        F, grad = objective(theta)
        if F >= 1e10:
            break
        try:
            info = information(theta) * np.outer(unit, unit)
            step = np.linalg.solve(2.0 * info, grad * unit) * unit
        except np.linalg.LinAlgError:
            break
        t, moved = 1.0, False
        while t > 1e-6:
            if objective(theta - t * step)[0] <= F + 1e-13:
                theta, moved = theta - t * step, True
                break
            t *= 0.5
        if not moved or np.max(np.abs(t * step / unit)) < 1e-12:
            break
    F, grad = objective(theta)
    grad = grad * unit
    if F >= 1e10 or np.max(np.abs(grad)) > 1e-5:
        raise DataInsufficient(
            "path_analysis: the likelihood did not converge (largest gradient "
            f"{np.max(np.abs(grad)):.2e}). The model is probably not identified.",
            recovery_hint="Check the scale of each latent variable in every group, "
            "and try fewer group-specific parameters.",
        )
    return np.asarray(theta, dtype=float)


def _measures(
    chisq: float,
    df: int,
    base: float,
    base_df: int,
    n: int,
    n_groups: int,
    divisor: str,
) -> Dict[str, Any]:
    d_m, d_b = max(chisq - df, 0.0), max(base - base_df, 0.0)
    cfi = 1.0 - d_m / max(d_m, d_b) if max(d_m, d_b) > 0 else 1.0
    tli = 1.0
    if df > 0 and base_df > 0 and base / base_df != 1.0:
        tli = (base / base_df - chisq / df) / (base / base_df - 1.0)
    rmsea = lo = hi = 0.0
    if df:
        N = (n - 1 if divisor == "n-1" else n) / n_groups
        rmsea = math.sqrt(max((chisq - df) / (df * N), 0.0))
        lo = math.sqrt(_ncp(chisq, df, 0.05) / (df * N))
        hi = math.sqrt(_ncp(chisq, df, 0.95) / (df * N))
    return {
        "chisq": float(chisq),
        "df": int(df),
        "pvalue": float(stats.chi2.sf(chisq, df)) if df else float("nan"),
        "baseline_chisq": float(base),
        "baseline_df": int(base_df),
        "cfi": float(cfi),
        "tli": float(tli),
        "rmsea": float(rmsea),
        "rmsea_ci_lower": float(lo),
        "rmsea_ci_upper": float(hi),
    }


def _parameters(
    spec: Dict[str, Any],
    lay: Layout,
    groups: List[_Group],
    moms: List[Dict[str, np.ndarray]],
    theta: np.ndarray,
    vcov: np.ndarray,
    unit: np.ndarray,
    labels: Dict[str, int],
    group: Optional[str],
    alpha: float,
    evaluate: Callable[[str, Dict[str, float]], float],
) -> pd.DataFrame:
    crit = float(stats.norm.isf(alpha / 2.0))
    q, k, _, p, _ = lay.sizes
    names = lay.names
    records: List[Dict[str, Any]] = []
    fixed_labels: Dict[str, float] = {}
    std_by_label: Dict[str, float] = {}

    def record(
        level: Any,
        lhs: str,
        op: str,
        rhs: str,
        label: str,
        est: float,
        s: float,
        std: float,
    ) -> None:
        row: Dict[str, Any] = {} if group is None else {"group": level}
        ok = s > 0
        z = est / s if ok else float("nan")
        row.update(
            lhs=lhs,
            op=op,
            rhs=rhs,
            label=label,
            est=float(est),
            se=float(s),
            z=z,
            pvalue=float(2 * stats.norm.sf(abs(z))) if ok else float("nan"),
            ci_lower=est - crit * s,
            ci_upper=est + crit * s,
            std_all=float(std),
        )
        records.append(row)

    for grp, mom in zip(groups, moms):
        local = theta[grp.where]
        sd = np.sqrt(np.clip(np.diag(mom["full"]), 1e-300, None))
        Psi = mom["Psi"]

        def emit(e: Dict[str, Any]) -> None:
            i, j = e["i"], e["j"]
            free = e["free"]
            est = float(e["fixed"] if free is None else local[free])
            s = 0.0
            if free is not None:
                at = grp.where[free]
                s = math.sqrt(max(float(vcov[at, at]), 0.0))
            lhs, rhs, op = names[i], names[j], _OP[e["kind"]]
            if e["kind"] == "load":
                lhs, rhs, std = names[j], names[i], est * sd[j] / sd[i]
            elif e["kind"] == "reg":
                std = est * sd[j] / sd[i]
            elif e["kind"] == "psi":
                div = sd[i] ** 2 if i == j else math.sqrt(abs(Psi[i, i] * Psi[j, j]))
                std = est / div
            else:
                rhs, std = "", est / sd[i]
            record(grp.level, lhs, op, rhs, e["label"], est, s, std)
            if e["label"]:
                std_by_label.setdefault(e["label"], float(std))
                if free is None:
                    fixed_labels[e["label"]] = est

        for kind in ("load", "reg", "psi"):
            for e in grp.table.entries:
                if e["kind"] == kind:
                    emit(e)
        for a in range(q, p):
            for b in range(a, p):
                est = grp.S[a, b]
                std = est / math.sqrt(grp.S[a, a] * grp.S[b, b])
                record(grp.level, names[a], "~~", names[b], "", est, 0.0, std)
        for e in grp.table.entries:
            if e["kind"] == "int":
                emit(e)
        for a in range(q, p) if grp.mean_on else []:
            mean = grp.zbar[a]
            record(grp.level, names[a], "~1", "", "", mean, 0.0, mean / sd[a])

    def values(th: np.ndarray) -> Dict[str, float]:
        return {**fixed_labels, **{lab: float(th[i]) for lab, i in labels.items()}}

    for name, expr in spec["defined"]:
        grad = np.zeros(theta.size)
        for at in set(labels.values()):
            h = 1e-6 * max(unit[at], abs(theta[at]))
            up, dn = theta.copy(), theta.copy()
            up[at] += h
            dn[at] -= h
            grad[at] = (evaluate(expr, values(up)) - evaluate(expr, values(dn))) / (
                2 * h
            )
        s = math.sqrt(max(float(grad @ vcov @ grad), 0.0))
        est = evaluate(expr, values(theta))
        std = evaluate(expr, {**values(theta), **std_by_label})
        record("", name, ":=", expr.replace(" ", ""), name, est, s, std)
    return pd.DataFrame.from_records(records)


def _matrices(
    lay: Layout,
    groups: List[_Group],
    moms: List[Dict[str, np.ndarray]],
    frame: pd.DataFrame,
    group: Optional[str],
) -> Dict[str, Any]:
    """Implied and sample moments, R-squared and factor scores: one table
    without groups, otherwise a dict (or a table with a column) per group."""
    q, _, n_lat, p, _ = lay.sizes
    obs, lat = lay.names[:p], lay.latents

    def square(M: np.ndarray, at: List[str]) -> pd.DataFrame:
        return pd.DataFrame(M, index=at, columns=at)

    implied, sample, latent, mean, r2 = {}, {}, {}, {}, {}
    scores = np.empty((len(frame), n_lat))
    for grp, mom in zip(groups, moms):
        g, Sigma, full = grp.level, mom["Sigma"], mom["full"]
        implied[g] = square(Sigma, obs)
        sample[g] = square(grp.S, obs)
        latent[g] = square(full[p:, p:], lat)
        mean[g] = pd.Series(mom["mu"], index=obs)
        r2[g] = pd.Series(
            {
                lay.names[i]: 1.0 - mom["Psi"][i, i] / full[i, i]
                for i in sorted({i for i, _ in grp.table.paths})
            },
            name="r2",
        )
        for pat in grp.patterns if n_lat else []:
            o = pat["idx"]
            C = full[p:][:, o] @ np.linalg.inv(Sigma[np.ix_(o, o)])
            dev = grp.Z[np.ix_(pat["rows"], o)] - mom["mu"][o]
            scores[grp.rows[pat["rows"]]] = dev @ C.T + mom["eta"][p:]
    one = group is None
    return {
        "implied_cov": implied[None] if one else implied,
        "sample_cov": sample[None] if one else sample,
        "latent_cov": latent[None] if one else latent,
        "implied_mean": (
            None if not groups[0].mean_on else mean[None] if one else pd.DataFrame(mean)
        ),
        "r2": r2[None] if one else pd.DataFrame(r2),
        "factor_scores": (
            pd.DataFrame(scores, index=frame.index, columns=lat) if n_lat else None
        ),
    }


def _named_vcov(
    vcov: np.ndarray,
    owner: List[Tuple[int, Dict[str, Any]]],
    levels: List[Any],
    names: List[str],
    group: Optional[str],
    p: int,
) -> pd.DataFrame:
    out = []
    for g, e in owner:
        a, b = names[e["i"]], names[e["j"]]
        shown = {
            "load": f"{b}=~{a}",
            "reg": f"{a}~{b}",
            "psi": f"{a}~~{b}",
            "int": f"{a}~1",
        }[e["kind"]]
        if group is not None:
            shown += f" [{levels[g]}]"
        out.append(e["label"] or shown)
    return pd.DataFrame(vcov, index=out, columns=out)
