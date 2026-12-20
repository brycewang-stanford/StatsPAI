"""Variables, parameter table and implied moments of a structural equation
model, shared by the single-group engine (:mod:`._sem_engine`) and the
weighted / multiple-group one (:mod:`._sem_multi`)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ..core._units import unit_scale
from ..exceptions import MethodIncompatibility

__all__ = [
    "Layout",
    "Table",
    "Moments",
    "variables",
    "variable_units",
    "parameter_table",
    "parameter_unit",
]


class Layout(NamedTuple):
    """Variables in the order endogenous, exogenous, latent."""

    ov_y: List[str]
    ov_x: List[str]
    latents: List[str]
    names: List[str]
    indicators: Set[str]
    lhs_reg: Set[str]
    rhs_reg: Set[str]

    @property
    def sizes(self) -> Tuple[int, int, int, int, int]:
        """``(q, k, n_lat, p, m)``."""
        q, k, n_lat = len(self.ov_y), len(self.ov_x), len(self.latents)
        return q, k, n_lat, q + k, q + k + n_lat


class Table(NamedTuple):
    entries: List[Dict[str, Any]]
    label_to_free: Dict[str, int]
    n_free: int
    paths: Set[Tuple[int, int]]


def variables(spec: Dict[str, Any], data: pd.DataFrame) -> Layout:
    """Sort the variables of a parsed model."""
    loadings = spec["loadings"]
    regressions = spec["regressions"]
    latents: List[str] = []
    for lat, _, _, _ in loadings:
        if lat not in latents:
            latents.append(lat)
    for lat in latents:
        if lat in data.columns:
            raise MethodIncompatibility(
                f"path_analysis: the latent variable {lat!r} has the name of "
                "a column of data.",
                recovery_hint="Rename the latent variable.",
            )
    lat_set = set(latents)
    indicators = {ind for _, ind, _, _ in loadings}
    lhs_reg = {lhs for lhs, _, _, _ in regressions}
    rhs_reg = {var for _, var, _, _ in regressions}

    seen_order: List[str] = []
    for _, ind, _, _ in loadings:
        seen_order.append(ind)
    for lhs, _, _, _ in regressions:
        seen_order.append(lhs)
    for _, var, _, _ in regressions:
        seen_order.append(var)
    for a, b, _, _ in spec["covariances"]:
        seen_order.extend([a, b])
    for var, _, _ in spec["intercepts"]:
        seen_order.append(var)
    observed: List[str] = []
    for v in seen_order:
        if v not in lat_set and v not in observed:
            observed.append(v)
    ov_x = [
        v for v in observed
        if v in rhs_reg and v not in lhs_reg and v not in indicators
    ]  # fmt: skip
    ov_y = [v for v in observed if v not in ov_x]
    names = ov_y + ov_x + latents
    return Layout(ov_y, ov_x, latents, names, indicators, lhs_reg, rhs_reg)


def n_moments(lay: Layout, mean_on: bool) -> int:
    q, k, _, p, _ = lay.sizes
    return p * (p + 1) // 2 - k * (k + 1) // 2 + (q if mean_on else 0)


def parameter_table(
    spec: Dict[str, Any],
    lay: Layout,
    *,
    mean_on: bool,
    std_lv: bool,
    growth: bool,
    auto_cov_y: bool,
    free_latent_means: bool = False,
    free_latent_variances: bool = False,
) -> Table:
    """Free and fixed parameters of one group. ``free_latent_means`` and
    ``free_latent_variances`` lift the normalisation that the equality
    constraints of a multiple-group model make unnecessary."""
    loadings, regressions = spec["loadings"], spec["regressions"]
    ov_y, _, latents, names, indicators, lhs_reg, rhs_reg = lay
    q, _, _, p, m = lay.sizes
    idx = {v: i for i, v in enumerate(names)}
    is_x = np.zeros(m, dtype=bool)
    is_x[q:p] = True
    is_lat = np.zeros(m, dtype=bool)
    is_lat[p:] = True
    entries: List[Dict[str, Any]] = []
    label_to_free: Dict[str, int] = {}
    n_free = 0

    def add(
        kind: str, i: int, j: int, label: Optional[str], fixed: Optional[float]
    ) -> None:
        nonlocal n_free
        entry: Dict[str, Any] = {
            "kind": kind, "i": i, "j": j, "label": label or "", "fixed": fixed,
        }  # fmt: skip
        if fixed is not None:
            entry["free"] = None
        elif label and label in label_to_free:
            entry["free"] = label_to_free[label]
        else:
            entry["free"] = n_free
            if label:
                label_to_free[label] = n_free
            n_free += 1
        entries.append(entry)

    def free_or(fixed: Optional[float], default: Optional[float]) -> Optional[float]:
        """A modifier of NaN (lavaan's ``NA*``) frees the parameter."""
        if fixed is None:
            return default
        return None if math.isnan(fixed) else fixed

    paths: Set[Tuple[int, int]] = set()
    first_of: Set[str] = set()
    merged: Dict[Tuple[str, str], List[Any]] = {}
    for lat, ind, label, fixed in loadings:  # f =~ NA*a + l*a: one loading
        if (lat, ind) in merged:
            slot = merged[(lat, ind)]
            slot[0] = label or slot[0]
            slot[1] = fixed if fixed is not None else slot[1]
        else:
            merged[(lat, ind)] = [label, fixed]
    for (lat, ind), (label, fixed) in merged.items():
        if lat == ind:
            raise MethodIncompatibility(f"path_analysis: {lat!r} is its own indicator.")
        default = None
        if lat not in first_of:
            first_of.add(lat)
            if not std_lv:
                default = 1.0  # the marker indicator sets the scale
        paths.add((idx[ind], idx[lat]))
        add("load", idx[ind], idx[lat], label, free_or(fixed, default))
    for lhs, var, label, fixed in regressions:
        if lhs == var:
            raise MethodIncompatibility(
                f"path_analysis: {lhs!r} is regressed on itself."
            )
        if (idx[lhs], idx[var]) in paths:
            raise MethodIncompatibility(
                f"path_analysis: the path {lhs} ~ {var} appears twice."
            )
        paths.add((idx[lhs], idx[var]))
        add("reg", idx[lhs], idx[var], label, free_or(fixed, None))

    explicit_var: Dict[int, Tuple[Optional[str], Optional[float]]] = {}
    cov_pairs: Set[Tuple[int, int]] = set()
    for a, b, label, fixed in spec["covariances"]:
        for v in (a, b):
            if v not in idx:
                raise MethodIncompatibility(
                    f"path_analysis: {v!r} in '{a} ~~ {b}' is not a variable "
                    "of the model."
                )
        ia, ib = idx[a], idx[b]
        if is_x[ia] and is_x[ib]:
            continue  # exogenous (co)variances are held at the sample values
        if is_x[ia] or is_x[ib]:
            raise MethodIncompatibility(
                f"path_analysis: '{a} ~~ {b}' relates a disturbance to an "
                "exogenous variable, which would make that variable "
                "endogenous.",
                recovery_hint="Add an equation for it, or drop the covariance.",
            )
        if ia == ib:
            explicit_var[ia] = (label, fixed)
            continue
        pair = (max(ia, ib), min(ia, ib))
        if pair in cov_pairs:
            continue
        cov_pairs.add(pair)
        add("psi", ia, ib, label, free_or(fixed, None))

    # Covariances nobody wrote: exogenous latent variables covary; terminal
    # outcomes do only on request.
    dependent = {idx[v] for v in lhs_reg} | {idx[v] for v in indicators}
    lv_exo = [idx[v] for v in latents if idx[v] not in dependent]
    auto_groups = [lv_exo]
    if auto_cov_y:
        auto_groups.append(
            [
                idx[v] for v in ov_y + latents
                if v in lhs_reg and v not in rhs_reg and v not in indicators
            ]  # fmt: skip
        )
    for group in auto_groups:
        for a_, ia in enumerate(group):
            for ib in group[a_ + 1 :]:
                pair = (max(ia, ib), min(ia, ib))
                if pair not in cov_pairs:
                    cov_pairs.add(pair)
                    add("psi", ia, ib, None, None)
    for i in list(range(q)) + list(range(p, m)):
        label, fixed = explicit_var.get(i, (None, None))
        default = 1.0 if (std_lv and is_lat[i]) else None
        if free_latent_variances and is_lat[i]:
            default = None
        add("psi", i, i, label, free_or(fixed, default))

    if mean_on:
        explicit_int = {idx[v]: (lab, fx) for v, lab, fx in spec["intercepts"]
                        if v in idx}  # fmt: skip
        for v, _, _ in spec["intercepts"]:
            if v not in idx:
                raise MethodIncompatibility(
                    f"path_analysis: {v!r} in '{v} ~ 1' is not a variable of "
                    "the model."
                )
            if is_x[idx[v]]:
                raise MethodIncompatibility(
                    f"path_analysis: {v!r} is exogenous; its mean is held at "
                    "the sample value and cannot be modelled.",
                )
        for i in list(range(q)) + list(range(p, m)):
            label, fixed = explicit_int.get(i, (None, None))
            # growth curves put the means on the latent variables
            default = (
                (None if growth else 0.0) if is_lat[i] else (0.0 if growth else None)
            )
            if free_latent_means and is_lat[i]:
                default = None
            if i in explicit_int and fixed is None:
                default = None  # 'v ~ 1' frees it
            add("int", i, i, label, free_or(fixed, default))
    return Table(entries, label_to_free, n_free, paths)


def variable_units(lay: Layout, table: Table, S: np.ndarray) -> np.ndarray:
    """A size for every variable of the model: powers of two, 1 for an
    observed variable whose standard deviation is of order one. ``S`` is the
    covariance matrix of the observed variables; a latent variable takes the
    size of the indicator whose loading is fixed (its marker), or 1 when its
    scale comes from a fixed variance.
    """
    _, _, _, p, m = lay.sizes
    units = np.ones(m)
    units[:p] = [unit_scale(math.sqrt(v), 2.0**-4, 2.0**4) for v in np.diag(S)]
    markers: Dict[int, int] = {}
    for e in table.entries:
        if e["kind"] == "load" and e["free"] is None and e["fixed"] != 0:
            markers.setdefault(e["j"], e["i"])
    for _ in range(m - p):  # a marker can itself be latent
        for lat, ind in markers.items():
            units[lat] = units[ind]
    return units


def parameter_unit(entry: Dict[str, Any], units: np.ndarray) -> float:
    """What one unit of the parameter is worth when every variable is
    divided by its ``units``."""
    s_i, s_j = float(units[entry["i"]]), float(units[entry["j"]])
    if entry["kind"] in ("load", "reg"):
        return s_i / s_j
    return s_i * s_j if entry["kind"] == "psi" else s_i


class Moments:
    """Implied moments of a group and their derivatives. Complex-step safe."""

    def __init__(
        self, lay: Layout, table: Table, Sxx: np.ndarray, xbar: np.ndarray
    ) -> None:
        self.lay, self.table, self.Sxx, self.xbar = lay, table, Sxx, xbar

    def matrices(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        q, _, _, p, m = self.lay.sizes
        B = np.zeros((m, m), dtype=theta.dtype)
        Psi = np.zeros((m, m), dtype=theta.dtype)
        a0 = np.zeros(m, dtype=theta.dtype)
        Psi[q:p, q:p] = self.Sxx
        a0[q:p] = self.xbar
        for e in self.table.entries:
            val = e["fixed"] if e["free"] is None else theta[e["free"]]
            if e["kind"] in ("load", "reg"):
                B[e["i"], e["j"]] = val
            elif e["kind"] == "psi":
                Psi[e["i"], e["j"]] = val
                Psi[e["j"], e["i"]] = val
            else:
                a0[e["i"]] = val
        return B, Psi, a0

    def implied(self, theta: np.ndarray) -> Dict[str, np.ndarray]:
        B, Psi, a0 = self.matrices(theta)
        p, m = len(self.lay.ov_y) + len(self.lay.ov_x), len(a0)
        A = np.linalg.inv(np.eye(m) - B)
        full = A @ Psi @ A.T
        eta = A @ a0
        return {"A": A, "Psi": Psi, "full": full, "eta": eta,
                "Sigma": full[:p, :p], "mu": eta[:p]}  # fmt: skip

    def jacobian(self, mom: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """d Sigma / d theta and d mu / d theta, one slice per parameter."""
        A, full, eta = mom["A"], mom["full"], mom["eta"]
        p, n_free = len(mom["mu"]), self.table.n_free
        dS = np.zeros((n_free, p, p), dtype=A.dtype)
        dM = np.zeros((n_free, p), dtype=A.dtype)
        for e in self.table.entries:
            f = e["free"]
            if f is None:
                continue
            i, j = e["i"], e["j"]
            if e["kind"] in ("load", "reg"):
                half = np.outer(A[:p, i], full[j, :p])
                dS[f] += half + half.T
                dM[f] += A[:p, i] * eta[j]
            elif e["kind"] == "psi":
                d = np.outer(A[:p, i], A[:p, j])
                dS[f] += d if i == j else d + d.T
            else:
                dM[f] += A[:p, i]
        return dS, dM
