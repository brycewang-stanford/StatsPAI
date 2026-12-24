"""Shared checks for the ``test_intervals_<family>_parity.py`` modules.

A standard error that agrees with Stata or R says nothing about the
distribution it is referred to: normal, t(N - K) or t(G - 1). These modules
compare what a user reads next: the p-value and the 95% and 90% confidence
limits, as Stata's coefficient table or R's ``confint`` print them, with every
place our result object reports them (``pvalues`` / ``pvalue``, ``conf_int``,
``tidy``, ``ci``).

The references are CSV files written by ``_fixtures/_generate_intervals_*``,
one row per coefficient: ``spec,term,b,se,p,lo95,hi95,lo90,hi90,df``.
"""

from __future__ import annotations

import csv
import functools
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional, Union

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._reference_dist import critical_value, two_sided_p

FIXTURES = Path(__file__).resolve().parent / "_fixtures"
RTOL = 1e-6

Ref = Dict[str, Dict[str, Dict[str, float]]]


def load(name: str) -> Ref:
    """``{spec: {term: {b, se, p, lo95, hi95, lo90, hi90, df}}}``."""
    out: Ref = {}
    with (FIXTURES / name).open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cell = {
                k: (float(v) if v not in ("", "NA") else math.nan)
                for k, v in row.items()
                if k not in ("spec", "term")
            }
            out.setdefault(row["spec"], {})[row["term"]] = cell
    return out


def _bounds(table: pd.DataFrame, term: str) -> tuple:
    return float(table.loc[term].iloc[0]), float(table.loc[term].iloc[1])


def reported(fit: Any, term: str) -> Dict[str, Dict[str, float]]:
    """Every place a result with a coefficient vector reports inference."""
    out: Dict[str, Dict[str, float]] = {
        "attributes": {
            "b": float(fit.params[term]),
            "se": float(fit.std_errors[term]),
            "p": float(pd.Series(fit.pvalues, index=fit.params.index)[term]),
        }
    }
    if hasattr(fit, "conf_int") and callable(fit.conf_int):
        lo, hi = _bounds(fit.conf_int(alpha=0.05), term)
        lo90, hi90 = _bounds(fit.conf_int(alpha=0.10), term)
        out["conf_int"] = {"lo95": lo, "hi95": hi, "lo90": lo90, "hi90": hi90}
    table = fit.tidy()
    if not (len(table) == 1 and str(table["term"].iloc[0]) != str(term)):
        out["tidy"] = tidy_row(fit, term)
    elif abs(table["estimate"].iloc[0] - fit.params[term]) <= 1e-14:
        # limited-dependent results tidy their headline coefficient only
        out["tidy"] = tidy_row(fit, table["term"].iloc[0])
    return out


def tidy_row(fit: Any, term: str) -> Dict[str, float]:
    """One term of ``tidy()`` at the fit-time level and at 90%."""
    t95 = fit.tidy()
    t90 = fit.tidy(conf_level=0.90)
    a = t95[t95["term"].astype(str) == str(term)]
    b = t90[t90["term"].astype(str) == str(term)]
    assert len(a) >= 1 and len(b) >= 1, (term, list(t95["term"]))
    a, b = a.iloc[0], b.iloc[0]
    np.testing.assert_allclose(b["p_value"], a["p_value"], rtol=1e-12)
    return {
        "b": float(a["estimate"]),
        "se": float(a["std_error"]),
        "p": float(a["p_value"]),
        "lo95": float(a["conf_low"]),
        "hi95": float(a["conf_high"]),
        "lo90": float(b["conf_low"]),
        "hi90": float(b["conf_high"]),
    }


def compare(
    got: Mapping[str, float],
    ref: Mapping[str, float],
    label: str,
    *,
    rtol: float = RTOL,
    skip: Iterable[str] = (),
) -> int:
    """Compare one report with one reference row; returns the cells compared.

    Limits are compared relative to the reference's half width (a limit can
    be zero), p-values relatively, with an absolute floor of 1e-12 for the
    far tail, where Stata and R lose digits themselves. A p-value moves by
    about ``(1 + z^2)`` times the relative change of the statistic, so the
    gap in b / se that the two lines above accepted is carried through
    (``z = 20``: a standard error 1e-7 apart moves p by 4e-5); a wrong
    distribution moves it by far more than that and fails.
    """
    n = 0
    half = (ref["hi95"] - ref["lo95"]) / 2
    if not math.isfinite(half):
        half = ref["se"]
    for key in ("b", "se", "p", "lo95", "hi95", "lo90", "hi90"):
        if key in skip or key not in got or not math.isfinite(ref.get(key, math.nan)):
            continue
        want, have = ref[key], got[key]
        if key == "p":
            z = ref["b"] / ref["se"]
            known = bool(z) and "b" in got and "se" in got
            carried = abs((got["b"] / got["se"]) / z - 1) if known else 0.0
            tol = (rtol + 2 * (1 + z * z) * min(carried, 3 * rtol)) * want + 1e-12
        elif key == "se":
            tol = rtol * want
        elif key == "b":
            tol = rtol * max(abs(want), ref["se"])
        else:
            tol = rtol * max(half, abs(want))
        assert abs(have - want) <= tol, f"{label} {key}: ours {have!r}, ref {want!r}"
        n += 1
    return n


def check_fit(
    fit: Any,
    ref: Mapping[str, Mapping[str, float]],
    names: Optional[Mapping[str, str]] = None,
    *,
    terms: Optional[Iterable[str]] = None,
    absent: str = "",
    rtol: float = RTOL,
    skip: Iterable[str] = (),
) -> int:
    """Every reference term of ``ref`` against every report of ``fit``.

    ``names`` maps the reference's term names to ours. A reference term our
    fit does not have fails the check unless ``absent`` (a regular
    expression) matches it: the constant ``xtreg, fe`` adds back, or period
    dummies that we absorb. ``terms`` restricts the comparison.
    """
    names = dict(names or {})
    index = [str(i) for i in fit.params.index]
    compared = 0
    for ref_term, row in ref.items():
        if terms is not None and ref_term not in terms:
            continue
        term = names.get(ref_term, ref_term)
        if term not in index:
            assert absent and re.search(
                absent, ref_term
            ), f"{ref_term} -> {term} not in {index}"
            continue
        for where, got in reported(fit, fit.params.index[index.index(term)]).items():
            compared += compare(got, row, f"{where}[{ref_term}]", rtol=rtol, skip=skip)
    assert compared >= 7, f"only {compared} cells compared; {list(ref)} vs {index}"
    return compared


def check_headline(
    fit: Any,
    row: Mapping[str, float],
    *,
    rtol: float = RTOL,
    skip: Iterable[str] = (),
    label: str = "headline",
) -> int:
    """The scalar estimate of a ``CausalResult`` against one reference row."""
    ci95 = fit.conf_int(alpha=0.05).iloc[0]
    ci90 = fit.conf_int(alpha=0.10).iloc[0]
    reports = {
        "attributes": {
            "b": float(fit.estimate),
            "se": float(fit.se),
            "p": float(fit.pvalue),
            "lo95": float(fit.ci[0]),
            "hi95": float(fit.ci[1]),
        },
        "conf_int": {
            "lo95": float(ci95.iloc[0]),
            "hi95": float(ci95.iloc[1]),
            "lo90": float(ci90.iloc[0]),
            "hi90": float(ci90.iloc[1]),
        },
        "tidy": tidy_row(fit, fit.tidy()["term"].iloc[0]),
    }
    n = 0
    for where, got in reports.items():
        n += compare(got, row, f"{label} {where}", rtol=rtol, skip=skip)
    assert n >= 5
    return n


def check_rows(
    table: pd.DataFrame,
    key: str,
    ref: Mapping[Any, Mapping[str, float]],
    *,
    estimate: str = "att",
    rtol: float = RTOL,
    skip: Iterable[str] = (),
    label: str = "rows",
) -> int:
    """An event-study / cell table (``ci_lower`` ... ``pvalue``) by key."""
    n = 0
    for value, row in ref.items():
        hit = table[table[key] == value]
        assert len(hit) == 1, (label, value, list(table[key]))
        r = hit.iloc[0]
        got = {"b": float(r[estimate]), "se": float(r["se"]), "p": float(r["pvalue"])}
        if "ci_lower" in table.columns:
            got.update(lo95=float(r["ci_lower"]), hi95=float(r["ci_upper"]))
        n += compare(got, row, f"{label}[{value}]", rtol=rtol, skip=skip)
    assert n
    return n


def check_ratio(fit: Any, name: str) -> int:
    """A risk or odds ratio of ``sp.tmle``: R ``tmle`` tests its log and
    exponentiates the limits, so every report of the fit has to do the same,
    at 95% and at 90%."""
    row = fit.detail.set_index("parameter").loc[name]
    mid, se = math.log(row["estimate"]), float(row["se_log"])
    assert fit.pvalue == pytest.approx(two_sided_p(mid / se, math.inf), rel=1e-9)
    n = 1
    for alpha in (0.05, 0.10):
        half = critical_value(alpha, math.inf) * se
        want = [math.exp(mid - half), math.exp(mid + half)]
        tidy = fit.tidy(conf_level=1 - alpha).iloc[0]
        got = [tidy[["conf_low", "conf_high"]], fit.conf_int(alpha=alpha).iloc[0]]
        for limits in got:
            np.testing.assert_allclose(limits.to_numpy(dtype=float), want, rtol=1e-9)
        assert tidy["statistic"] == pytest.approx(mid / se, rel=1e-9)
        summary_prints(fit, want, alpha=alpha)
        n += 6
    assert float(fit.tvalues.iloc[0]) == pytest.approx(mid / se, rel=1e-9)
    return n


def summary_prints(fit: Any, values: Iterable[float], **kwargs: Any) -> None:
    """``summary()`` shows each value, rounded to the digits it uses."""
    text = str(fit.summary(**kwargs))
    numbers = [m.group(0) for m in re.finditer(r"-?\d+\.\d+(?:[eE][-+]?\d+)?", text)]
    for value in values:
        ok = False
        for num in numbers:
            digits = len(num.split(".")[1].split("e")[0].split("E")[0])
            if "e" in num.lower():
                ok = abs(float(num) - value) <= 0.6 * 10**-digits * abs(value) * 10
            else:
                ok = abs(float(num) - value) <= 0.501 * 10**-digits and digits >= 2
            if ok:
                break
        assert ok, f"summary() does not show {value!r}:\n{text}"


_EST = (
    *("att", "estimate", "coef", "coefficient", "effect"),
    *("dy/dx", "ey/dx", "margin", "contrast"),
)
_SE = ("se", "std_error", "std.error")
_P = ("pvalue", "p_value", "p")
_LO = ("ci_lower", "ci_low", "conf_low", "lower", "ci_lo")
_HI = ("ci_upper", "ci_high", "conf_high", "upper", "ci_hi")


def _pick(columns: Iterable[Any], names: Iterable[str]) -> Optional[str]:
    have = {str(c) for c in columns}
    return next((n for n in names if n in have), None)


def _table_follows(
    table: pd.DataFrame, dfs: Any, alpha: float, label: str, need_p: bool
) -> int:
    est, se = _pick(table.columns, _EST), _pick(table.columns, _SE)
    if est is None or se is None:
        return 0
    p, lo, hi = (_pick(table.columns, c) for c in (_P, _LO, _HI))
    n = 0
    for i in range(len(table)):
        row = table.iloc[i]
        b, s = float(row[est]), float(row[se])
        if not (math.isfinite(b) and math.isfinite(s) and s > 0):
            continue
        name = str(row.get("variable", row.get("parameter", row.get("term", ""))))
        where = f"{label}[{i}] {name}"
        if name == "sigma":  # tobit's scale: no test of zero, as in Stata
            continue
        if name in ("RR", "OR"):  # tested on the log scale; see check_ratio
            continue
        df = float(dfs[name] if isinstance(dfs, Mapping) else dfs)
        crit = critical_value(alpha, df)
        if p is not None:
            want = two_sided_p(b / s, df)
            assert abs(float(row[p]) - want) <= 1e-9 * want + 1e-14, (where, "p")
            n += 1
        elif need_p:
            raise AssertionError(f"{where}: no p-value")
        if lo is not None and hi is not None:
            for bound, want in ((lo, b - crit * s), (hi, b + crit * s)):
                tol = 1e-9 * max(crit * s, abs(want))
                assert abs(float(row[bound]) - want) <= tol, (where, bound)
                n += 1
    return n


def table_follows(
    table: pd.DataFrame,
    df: Union[None, float, Mapping[str, float]] = None,
    alpha: float = 0.05,
) -> int:
    """:func:`follows` for a function that returns a table (``sp.margins``)."""
    d: Any = math.inf if df is None else df
    n = _table_follows(table, d, alpha, "table", True)
    assert n, f"nothing to check in {list(table.columns)}"
    return n


def follows(
    fit: Any,
    df: Union[None, float, Mapping[str, float]] = None,
    *,
    alpha: float = 0.05,
    tables: Iterable[str] = (),
    skip_terms: Iterable[str] = (),
) -> int:
    """Every p-value and limit of ``fit`` is ``estimate`` and ``se`` referred
    to t(``df``), or to the normal when ``df`` is None; a mapping gives each
    term its own ``df`` (Kenward-Roger).

    For the option grids whose fixtures hold estimates and standard errors
    only. The command's distribution is read off its printed p-values and
    limits in ``intervals_*.csv``; a test that has just matched the estimate
    and the SE at 1e-6 then matches the p-value and the limits by this
    check. Looks at the attributes, ``conf_int`` and ``tidy`` at 95% and at
    90%, ``detail`` and the ``model_info`` tables named in ``tables``.
    """
    d: Any = math.inf if df is None else df
    skip = set(skip_terms)
    n = 0
    for level in (0.95, 0.90):
        tidy = fit.tidy() if level == 1 - alpha else fit.tidy(conf_level=level)
        tidy = tidy[~tidy["term"].astype(str).isin(skip)]
        n += _table_follows(tidy, d, 1 - level, f"tidy({level})", True)
    if isinstance(getattr(fit, "estimate", None), (int, float, np.floating)):
        b, s = float(fit.estimate), float(fit.se)
        if math.isfinite(b) and math.isfinite(s) and s > 0:
            head = pd.DataFrame(
                [[b, s, fit.pvalue, fit.ci[0], fit.ci[1]]],
                columns=["estimate", "se", "pvalue", "ci_lower", "ci_upper"],
            )
            n += _table_follows(head, d, alpha, "attributes", True)
            ci = fit.conf_int(alpha=0.10)
            if len(ci) == 1:
                head[["ci_lower", "ci_upper"]] = ci.iloc[0].to_numpy(dtype=float)
            else:  # the limited-dependent results: one row per coefficient
                head = fit.detail.copy()
                head["ci_lower"] = ci.iloc[:, 0].to_numpy(dtype=float)
                head["ci_upper"] = ci.iloc[:, 1].to_numpy(dtype=float)
            n += _table_follows(head, d, 0.10, "conf_int(0.10)", True)
    elif hasattr(fit, "irf") and hasattr(fit, "ci_lower"):  # local projections
        path = fit.to_frame()
        path["pvalue"] = fit.pvalues
        n += _table_follows(
            path.rename(columns={"irf": "estimate"}), d, alpha, "to_frame", True
        )
        path[["ci_lower", "ci_upper"]] = fit.conf_int(alpha=0.10).to_numpy()
        n += _table_follows(
            path.rename(columns={"irf": "estimate"}), d, 0.10, "conf_int(0.10)", True
        )
    elif hasattr(fit, "std_errors"):
        table = pd.DataFrame(
            {
                "term": [str(t) for t in fit.params.index],
                "estimate": np.asarray(fit.params, dtype=float),
                "se": np.asarray(fit.std_errors, dtype=float),
                "pvalue": np.asarray(fit.pvalues, dtype=float),
            }
        )
        for a in (0.05, 0.10):
            ci = fit.conf_int(alpha=a)
            table["ci_lower"] = np.asarray(ci.iloc[:, 0], dtype=float)
            table["ci_upper"] = np.asarray(ci.iloc[:, 1], dtype=float)
            kept = table[~table["term"].isin(skip)]
            n += _table_follows(kept, d, a, f"conf_int({a})", True)
    detail = getattr(fit, "detail", None)
    if isinstance(detail, pd.DataFrame):
        n += _table_follows(detail, d, alpha, "detail", False)
    info = getattr(fit, "model_info", None) or {}
    for name in tables:
        n += _table_follows(info[name], d, alpha, name, True)
    assert n >= 6, f"only {n} numbers checked"
    return n


#: Returned by a rule for a fit whose limits are not ``estimate +/- crit se``
#: (a bootstrap interval, a uniform band, no inference at all).
SKIP = object()

Rule = Union[None, float, Callable[..., Any]]


def clusters(*defaults: str) -> Callable[..., float]:
    """Rule for :func:`every_fit`: t(G - 1), ``G`` counted in the data.

    ``defaults`` name the arguments whose column the function clusters on
    when ``cluster=`` is not given (``"unit"`` for ``sp.event_study``).
    """

    def rule(fit: Any, data: pd.DataFrame, *args: Any, **kwargs: Any) -> float:
        column = next(
            kwargs[name] for name in ("cluster", *defaults) if kwargs.get(name)
        )
        return float(data[column].nunique() - 1)

    return rule


def residual(fit: Any, *args: Any, **kwargs: Any) -> float:
    """Rule for :func:`every_fit`, Stata's ``regress`` family: t(N - K), or
    t(G - 1) with clusters, ``G`` the smallest number of clusters for
    several cluster variables.

    ``N`` and ``K`` are the observations and the coefficients of the fit;
    the clusters are counted in the data the call passed. ``vce='conley'``
    is normal, as ``acreg`` prints it; the wild bootstrap has limits of its
    own.
    """
    if kwargs.get("vce") == "conley":
        return math.inf
    if str(kwargs.get("vce")).startswith("wild"):
        return SKIP  # type: ignore[return-value]
    cluster, vce = kwargs.get("cluster"), kwargs.get("vce")
    if not cluster and isinstance(vce, str):
        spelled = re.search(r"\bcl(?:uster)?\b\W+([\w ]+)", vce, flags=re.I)
        cluster = spelled.group(1).split() if spelled else None
    if not cluster:
        info = getattr(fit, "model_info", None) or {}
        absorbed = int(info.get("fe_dof_charged") or 0)
        detail = getattr(fit, "detail", None)  # the limited-dependent results
        se = fit.std_errors if detail is None else detail["se"]
        estimated = int((np.asarray(se, dtype=float) > 0).sum())
        return float(int(fit.data_info["nobs"]) - estimated - absorbed)
    frames = [a for a in (*args, *kwargs.values()) if isinstance(a, pd.DataFrame)]
    names = [cluster] if isinstance(cluster, str) else list(cluster)
    return float(min(frames[0][name].nunique() for name in names) - 1)


def residual_or_normal(fit: Any, *args: Any, **kwargs: Any) -> Optional[float]:
    """Rule for ``sp.iv`` / ``sp.ivreg``: ``ivregress`` prints z without
    ``small``, and :func:`residual` with it (our default)."""
    if kwargs.get("small") is False:
        return None
    return residual(fit, *args, **kwargs)


def coefficients(fit: Any, *args: Any, **kwargs: Any) -> float:
    """Rule for ``sp.qreg``: t(N - K) with every ``vce``, clusters included
    (``qreg``, ``qreg2`` and ``summary.rq``)."""
    kept = {k: v for k, v in kwargs.items() if k not in ("cluster", "vce")}
    return residual(fit, *args, **kept)


def fixest(fit: Any, *args: Any, **kwargs: Any) -> float:
    """Rule for ``sp.feols``: t(G - 1) with clusters, ``G`` the smallest
    count, counted in the data; else t with the residual degrees of freedom
    of the fit, which its classical standard error has already used."""
    frame = next(a for a in (*args, *kwargs.values()) if isinstance(a, pd.DataFrame))
    names = [str(c) for c in fit.model_info.get("clustervar") or []]
    if names:
        return float(min(frame[name].nunique() for name in names) - 1)
    return float(fit.data_info["df_resid"])


def every_fit(tables: Iterable[str] = (), **rules: Rule) -> Any:
    """An autouse fixture: every ``sp.<name>(...)`` call of the test module
    also goes through :func:`follows`.

    For modules that compare estimates and standard errors of many option
    combinations with a reference. ``rules`` maps the function to the
    distribution its reference command prints (``intervals_*.csv``): ``None``
    for the normal, or a function of the fit and the call's arguments that
    returns the degrees of freedom, computed from the data and not read from
    the fit, or :data:`SKIP`.
    """
    names = tuple(tables)

    def wrap(fn: Callable[..., Any], rule: Rule, seen: list) -> Callable[..., Any]:
        @functools.wraps(fn)
        def call(*args: Any, **kwargs: Any) -> Any:
            fit = fn(*args, **kwargs)
            df = rule(fit, *args, **kwargs) if callable(rule) else rule
            head_se = getattr(fit, "se", None)
            if df is not SKIP and isinstance(head_se, (int, float, np.floating)):
                # a fit without inference (method='noinference', vce='none')
                if not head_se > 0 and getattr(fit, "detail", None) is None:
                    df = SKIP
            if df is not SKIP:
                have = getattr(fit, "model_info", None) or {}
                seen.append(
                    follows(
                        fit,
                        df,
                        alpha=kwargs.get("alpha", 0.05),
                        tables=[
                            t for t in names if isinstance(have.get(t), pd.DataFrame)
                        ],
                    )
                )
            return fit

        return call

    @pytest.fixture(scope="module", autouse=True)
    def limits_follow_the_reference(request: Any) -> Iterator[None]:
        seen: list = []
        with pytest.MonkeyPatch.context() as patch:
            for name, rule in rules.items():
                patch.setattr(sp, name, wrap(getattr(sp, name), rule, seen))
            yield
        if os.environ.get("STATSPAI_INTERVALS_LOG"):
            with open(os.environ["STATSPAI_INTERVALS_LOG"], "a") as log:
                log.write(f"{request.module.__name__} {len(seen)} {sum(seen)}\n")

    return limits_follow_the_reference


def check_lpdid_limits(fit: Any, refs: Iterable[Mapping[str, Any]]) -> int:
    """``sp.lp_did`` against the p-values and 95% limits Stata ``lpdid`` keeps
    in ``e(results)`` / ``e(pooled_results)``.

    ``refs`` are the fixture's rows (``kind``, ``h``, ``p``, ``lo``, ``hi``).
    lpdid rounds the p-value to four decimals and stores the limits in single
    precision; both show the distribution, t(G - 1) with the clusters of that
    horizon's own sample.
    """
    table = fit.model_info["event_study"].set_index("relative_time")
    n = 0
    for r in refs:
        if r["p"] is None or not math.isfinite(r["p"]) or not r["se"] > 1e-10:
            continue
        kind = r["kind"]
        got = (
            table.loc[int(r["h"])]
            if kind == "event"
            else fit.model_info["pooled"][kind.split("_")[1]]
        )
        where = (kind, r["h"])
        half = (r["hi"] - r["lo"]) / 2
        assert abs(got["pvalue"] - r["p"]) <= 5.1e-5, where
        assert abs(got["ci_lower"] - r["lo"]) <= 1e-6 * max(half, abs(r["lo"])), where
        assert abs(got["ci_upper"] - r["hi"]) <= 1e-6 * max(half, abs(r["hi"])), where
        n += 3
    return n
