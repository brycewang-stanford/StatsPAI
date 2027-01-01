"""``stackedev`` -> the stacked rows and ``sp.hdfe_ols``.

``stackedev`` (version 1.0) builds one stack per value of ``cohort()``: the
rows of that cohort and the rows with ``never_treat() == 1``. It then runs
``reghdfe`` on the appended stacks with unit x stack and period x stack
effects. The translation does the same two steps, so the coefficients, the
standard errors and every command after it are those of a ``reghdfe`` fit.

What the command does without saying so, found by running it:

* ``if``, ``in``, the weight and ``interact_cov()`` are accepted and have no
  effect.
* The cluster identifier is the product ``clust_unit x cohort``. Clusters
  numbered 0 are therefore one cluster over all stacks, and two products can
  coincide. :func:`stacked_rows` warns when that merges clusters.
* The data in memory are replaced by the stacked rows.
  :func:`stack_after` does this in the session.

Registered through ``HANDLERS``. Evidence:
``tests/reference_parity/test_stackedev_translation_Stata_parity.py``.
"""

from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, List

import pandas as pd

from ...exceptions import MethodIncompatibility
from ._stata import _emit_error
from ._stata_lexer import StataCommand

if TYPE_CHECKING:  # pragma: no cover
    from ._stata_run import StataSession

__all__ = ["HANDLERS", "stacked_rows", "stack_after"]

_NAME = re.compile(r"^[^\W\d]\w*$")
_STACK, _CLUSTER = "_stack", "_stack_cluster"
_NEEDS = ("cohort", "time", "never_treat", "unit_fe", "clust_unit")


def _h_stackedev(cmd: StataCommand) -> Dict[str, Any]:
    """``stackedev y leads_lags, cohort() time() never_treat() unit_fe()
    clust_unit() [covariates() other_fe()]`` -> ``sp.hdfe_ols(y ~ ...)`` on
    the stacked rows.
    """
    from ._stata import from_stata

    def refuse(why: str) -> Dict[str, Any]:
        return _emit_error(f"stackedev: {why}", command="stackedev", suggestions=[])

    opts = cmd.options
    missing = [f"{name}()" for name in _NEEDS if not (opts.get(name) or "").strip()]
    if missing:
        return refuse(f"option(s) {', '.join(missing)} required.")
    named = {name: str(opts[name]).strip() for name in _NEEDS}
    if len(cmd.varlist) < 2:
        return refuse("needs the outcome and at least one lead or lag.")
    bad = [v for v in [*cmd.varlist, *named.values()] if not _NAME.match(v)]
    if bad:
        return refuse(
            f"{', '.join(bad)}: the variable list and the required options take "
            "plain variable names, no factor-variable or time-series operators. "
            "covariates() takes them."
        )
    if cmd.weight is not None and cmd.weight[0] == "iw":
        return refuse("iweights not allowed.")
    held = {_STACK, _CLUSTER, "stack"} & set(map(str, cmd.columns or []))
    if held:
        return refuse(
            f"the data already hold {', '.join(sorted(held))}, a name the stack uses."
        )

    unit, time = named["unit_fe"], named["time"]
    extra = (opts.get("other_fe") or "").strip()
    covariates = (opts.get("covariates") or "").strip()
    line = (
        f"reghdfe {' '.join(cmd.varlist)} {covariates}, "
        f"absorb({unit}#{_STACK} {time}#{_STACK} {extra}) cluster({_CLUSTER})"
    )
    columns = None if cmd.columns is None else [*cmd.columns, _STACK, _CLUSTER]
    out = from_stata(line, columns=columns)
    if not out.get("ok"):
        return refuse(str(out.get("error")))

    cohort, never = named["cohort"], named["never_treat"]
    clust = named["clust_unit"]
    stack = (
        f"pd.concat([df[(df[{cohort!r}] == g) | (df[{never!r}] == 1)]"
        f".assign({_STACK}=g, {_CLUSTER}=lambda s: s[{clust!r}] * s[{_STACK!r}]) "
        f"for g in sorted(df[{cohort!r}].dropna().unique())], ignore_index=True)"
    )
    out["python_code"] = str(out["python_code"]).replace("data=df", f"data={stack}", 1)
    out["stack"] = {"cohort": cohort, "never_treat": never, "cluster": clust}
    out["ignores_sample"] = True
    notes: List[str] = list(out.get("notes") or [])
    ignored = []
    if cmd.if_cond:
        ignored.append(f"if {cmd.if_cond}")
    if cmd.in_range:
        ignored.append(f"in {cmd.in_range}")
    if cmd.weight is not None:
        ignored.append(f"[{cmd.weight[0]}={cmd.weight[1]}]")
    if opts.get("interact_cov") is not None:
        ignored.append("interact_cov()")
    if ignored:
        notes.append(
            f"stackedev accepts {', '.join(ignored)} and ignores it, so this "
            "fit does too. To apply a sample restriction, drop the rows first; "
            "for weights call sp.stacked_did(weights=, cluster_stack=True)."
        )
    out["notes"] = notes
    out["semantics"] = [
        f"The regression runs on the stacked rows: for each value of {cohort}, "
        f"the rows of that cohort and the rows with {never} == 1. python_code "
        "builds the stack (pd is pandas); `arguments` alone describe a fit on "
        f"data that already hold {_STACK} and {_CLUSTER}.",
        "The data in memory become the stacked rows, as in Stata, so the "
        "commands after this line see them. Reload the data before another "
        "stackedev.",
        f"Standard errors are clustered on {clust} x stack, stackedev's "
        "choice. sp.stacked_did(...) clusters on the unit itself, which also "
        "allows for the same control unit in several stacks.",
        *list(out.get("semantics") or []),
    ]
    return out


def stacked_rows(data: pd.DataFrame, spec: Dict[str, str], line: str) -> pd.DataFrame:
    """The appended stacks, with the stack and cluster columns."""
    for column in spec.values():
        if column not in data.columns:
            raise KeyError(f"sp.stata: {line!r}: variable {column} not found.")
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise MethodIncompatibility(
                f"sp.stata: cannot run {line!r}: string variables not allowed; "
                f"{column} is a string variable.",
                recovery_hint="Number the groups first: `egen new = group(old)`.",
                diagnostics={"command": line},
            )
    cohort, never, cluster = spec["cohort"], spec["never_treat"], spec["cluster"]
    values = sorted(data[cohort].dropna().unique())
    if not values:
        raise MethodIncompatibility(
            f"sp.stata: cannot run {line!r}: {cohort} is missing on every row, so "
            "there is no cohort to stack.",
            recovery_hint="cohort() holds the first treatment period, missing "
            "for the never-treated units.",
            diagnostics={"command": line},
        )
    controls = data[never] == 1
    frames = []
    for g in values:
        rows = data[(data[cohort] == g) | controls]
        frames.append(
            rows.assign(**{_STACK: g, _CLUSTER: rows[cluster].astype(float) * g})
        )
    stacked = pd.concat(frames, ignore_index=True)
    pairs = len(stacked[[cluster, _STACK]].dropna().drop_duplicates())
    products = int(stacked[_CLUSTER].nunique())
    if products < pairs:
        warnings.warn(
            f"sp.stata: stackedev identifies a cluster by the product {cluster} x "
            f"cohort, and here {pairs} clusters have {products} different "
            "products. Clusters with the same product count as one, as in Stata. "
            f"Number {cluster} from 1 to avoid it.",
            UserWarning,
            stacklevel=4,
        )
    return stacked


def stack_after(session: "StataSession", stacked: pd.DataFrame) -> None:
    """Leave the stacked rows in memory, without the two helper columns."""
    if session._steps is not None:
        session._steps.replace_data(stacked.drop(columns=[_STACK, _CLUSTER]))


HANDLERS: Dict[str, Callable[[StataCommand], Dict[str, Any]]] = {
    "stackedev": _h_stackedev
}
