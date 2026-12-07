"""Per-block assignment rules for :func:`statspai.randomize`.

``randomizr::block_ra`` lets the treatment probability or the treated count
vary from block to block (``block_prob`` / ``block_prob_each``, ``block_m`` /
``block_m_each``) and takes a per-unit probability (``prob_unit``) that is
constant within blocks. This module turns those arguments into one rule per
block: either arm probabilities (complete random assignment with the
randomizr rounding) or fixed arm counts.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["block_rules", "constant_within", "fixed_count_ra", "unit_probabilities"]

#: A block rule: ("prob", arm probabilities) or ("count", arm counts).
Rule = Tuple[str, np.ndarray]


def _per_block(
    spec: Any, levels: Sequence[Any], name: str, function: str = "randomize"
) -> List[Any]:
    """Align a list / array / dict / Series / DataFrame with the blocks."""
    if isinstance(spec, pd.DataFrame):
        missing = [lv for lv in levels if lv not in spec.index]
        if missing:
            raise MethodIncompatibility(
                f"{function}: {name} has no row for block(s) {missing[:5]}.",
                recovery_hint=f"Index the {name} rows by the strata values.",
            )
        return [spec.loc[lv].to_numpy(dtype=float) for lv in levels]
    if isinstance(spec, (Mapping, pd.Series)):
        keys = list(spec.keys())
        missing = [lv for lv in levels if lv not in keys]
        extra = [k for k in keys if k not in list(levels)]
        if missing or extra:
            raise MethodIncompatibility(
                f"{function}: the keys of {name} must be the strata values "
                f"{list(levels)[:8]}; missing {missing[:5]}, unknown "
                f"{extra[:5]}.",
                recovery_hint=f"Give one {name} entry per stratum.",
            )
        return [spec[lv] for lv in levels]
    arr = list(spec)
    if len(arr) != len(levels):
        raise MethodIncompatibility(
            f"{function}: {name} has {len(arr)} entries for {len(levels)} "
            "strata. Entries follow the sorted strata values, as in "
            "randomizr.",
            recovery_hint=(
                f"Pass one entry per stratum in the order {list(levels)[:8]}, "
                "or a dict keyed by stratum."
            ),
        )
    return arr


def _as_arm_vector(
    value: Any, n_arms: int, name: str, kind: str, function: str = "randomize"
) -> np.ndarray:
    """A scalar is the treated arm of a two-arm design; else one per arm."""
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        if n_arms != 2:
            raise MethodIncompatibility(
                f"{function}: a scalar {name} entry is for two arms; with "
                f"n_arms={n_arms} give one value per arm.",
                recovery_hint=f"Pass rows of {n_arms} values.",
            )
        v = float(arr[0])
        return np.array([1.0 - v, v]) if kind == "prob" else np.array([np.nan, v])
    if arr.size != n_arms:
        raise MethodIncompatibility(
            f"{function}: a {name} row has {arr.size} values for {n_arms} arms.",
            recovery_hint=f"Pass {n_arms} values per stratum.",
        )
    return arr


def block_rules(
    levels: Sequence[Any],
    sizes: Sequence[int],
    n_arms: int,
    prob: np.ndarray,
    block_prob: Optional[Any] = None,
    block_m: Optional[Any] = None,
    prob_unit_by_block: Optional[Sequence[float]] = None,
    function: str = "randomize",
    names: Tuple[str, str] = ("block_prob", "block_m"),
) -> List[Rule]:
    """One assignment rule per block.

    ``sizes`` are the numbers of units (or of clusters, for
    block-and-cluster designs) in each block.
    """
    p_name, m_name = names
    given = [
        n
        for n, v in (
            (p_name, block_prob),
            (m_name, block_m),
            ("prob_unit", prob_unit_by_block),
        )
        if v is not None
    ]
    if len(given) > 1:
        raise MethodIncompatibility(
            f"{function}: pass only one of {given}.",
            recovery_hint="They are alternative ways to set the block design.",
        )
    if block_m is not None:
        rules: List[Rule] = []
        for lv, size, val in zip(
            levels, sizes, _per_block(block_m, levels, m_name, function)
        ):
            counts = _as_arm_vector(val, n_arms, m_name, "count", function)
            if np.isnan(counts[0]):
                counts[0] = size - counts[1]
            if np.any(counts < 0) or np.any(counts != np.round(counts)):
                raise MethodIncompatibility(
                    f"{function}: {m_name} for stratum {lv!r} gives {counts.tolist()} "
                    f"of {size}; counts must be whole numbers between 0 "
                    "and the stratum size.",
                    recovery_hint=f"Check {m_name} against the stratum sizes.",
                )
            if int(counts.sum()) != int(size):
                raise MethodIncompatibility(
                    f"{function}: {m_name} for stratum {lv!r} assigns "
                    f"{int(counts.sum())} units but the stratum has {size}.",
                    recovery_hint="Each row of counts must sum to the stratum size.",
                )
            rules.append(("count", counts.astype(int)))
        return rules
    if prob_unit_by_block is not None:
        block_prob = list(prob_unit_by_block)
    if block_prob is not None:
        rules = []
        for lv, val in zip(levels, _per_block(block_prob, levels, p_name, function)):
            p = _as_arm_vector(val, n_arms, p_name, "prob", function)
            if np.any(p < 0) or np.any(p > 1) or abs(p.sum() - 1) > 1e-9:
                raise MethodIncompatibility(
                    f"{function}: {p_name} for stratum {lv!r} is {p.tolist()}; "
                    "probabilities must lie in [0, 1] and sum to 1 over arms.",
                    recovery_hint="Pass the treatment probability of each stratum.",
                )
            rules.append(("prob", p))
        return rules
    return [("prob", prob) for _ in levels]


def unit_probabilities(
    prob_unit: Union[str, Sequence[float], np.ndarray],
    data: pd.DataFrame,
) -> np.ndarray:
    """Read ``prob_unit`` (a column name or a length-N vector)."""
    vals: np.ndarray
    if isinstance(prob_unit, str):
        if prob_unit not in data.columns:
            raise MethodIncompatibility(
                f"randomize: prob_unit column {prob_unit!r} is not in the data.",
                recovery_hint="Pass a column name or a vector of length N.",
            )
        vals = data[prob_unit].to_numpy(dtype=float)
    else:
        vals = np.asarray(prob_unit, dtype=float).reshape(-1)
    if vals.size != len(data):
        raise MethodIncompatibility(
            f"randomize: prob_unit has {vals.size} values for {len(data)} units.",
            recovery_hint="Pass one probability per unit.",
        )
    if not np.all(np.isfinite(vals)) or np.any(vals < 0) or np.any(vals > 1):
        raise MethodIncompatibility(
            "randomize: prob_unit must be probabilities in [0, 1] without "
            "missing values.",
            recovery_hint="Check the prob_unit values.",
        )
    return vals


def constant_within(
    vals: np.ndarray, codes: Optional[np.ndarray], what: str
) -> List[float]:
    """The one value of ``vals`` in each group, or raise."""
    if codes is None:
        codes = np.zeros(vals.size, dtype=int)
    out = []
    for g in range(int(codes.max()) + 1):
        u = np.unique(vals[codes == g])
        if u.size != 1:
            raise MethodIncompatibility(
                f"randomize: prob_unit takes {u.size} different values within "
                f"one {what}; with complete or blocked assignment it must be "
                f"constant within each {what} (randomizr passes "
                "tapply(prob_unit, blocks, unique) on as block_prob).",
                recovery_hint=(
                    "Stratify on the variable that sets the probability, or "
                    "use method='simple' for unit-specific probabilities."
                ),
            )
        out.append(float(u[0]))
    return out


def fixed_count_ra(counts: np.ndarray, rng: Any) -> np.ndarray:
    """Exactly ``counts[j]`` units in arm ``j``, in random order."""
    labels = np.repeat(np.arange(len(counts)), counts.astype(int))
    rng.shuffle(labels)
    return labels
