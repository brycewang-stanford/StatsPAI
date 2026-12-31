"""Lagrange multiplier tests of the error components: ``sp.panel_lm_test``.

All of them need only the pooled OLS residuals ``e`` (``baltagi_li`` the
random-effects ML fit). With ``n`` rows, ``S_u`` the sum over units of the
products ``e_is e_it`` of all pairs of periods and ``S_l`` the same over
the pairs of *adjacent* periods, both divided by ``e'e / n``:

* ``S_u`` has variance ``C_u = sum T_i (T_i - 1) / 2`` (the number of
  pairs) under the null, and ``S_u / sqrt(C_u)`` is Honda's (1985)
  one-sided statistic for a unit effect; its square is the Breusch-Pagan
  (1980) statistic. The time-effect statistic ``S_t / sqrt(C_t)`` is the
  same over the pairs of units of each period.
* Two-way: ``BP`` adds the squares; Honda's is ``(h_u + h_t) / sqrt(2)``;
  King and Wu's (1997) is ``(S_u + S_t) / sqrt(C_u + C_t)``; Gourieroux,
  Holly and Monfort's (1982) adds the squares of the *positive* ones and
  has the mixed ``1/4 chi2(0) + 1/2 chi2(1) + 1/4 chi2(2)`` distribution.
* ``SLM``: ``d = e'De / e'e`` standardised by its exact mean and variance
  under normal errors instead of by the asymptotic ones (Moulton and
  Randolph 1989); ``D`` is the matrix of the Honda or the King-Wu form.
* ``S_l`` has variance ``P`` (the number of adjacent pairs) and covariance
  ``P`` with ``S_u``, so the statistic for serial correlation that is
  robust to a (local) unit effect is
  ``(S_l - P/C_u S_u)^2 / (P (1 - P/C_u))``, the one for a unit effect
  robust to serial correlation ``(S_u - S_l)^2 / (C_u - P)``, and the joint
  one their sum with ``S_l^2 / P`` in place of the former (Bera,
  Sosa-Escudero and Yoon 2001; Sosa-Escudero and Bera 2008 for unbalanced
  panels). Counting the pairs rather than writing ``n - N`` makes the same
  formulas hold for a panel with gaps inside units.

The formulas were written from the articles; R ``plm`` and the Stata
command ``xttest1`` were run as black boxes to check them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..core._reframe import reframe
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._hetero_core import PanelDesign, independent_columns, panel_design

__all__ = ["panel_lm_test", "PanelLMTestResult"]

_TESTS = ("all", "bp", "honda", "kw", "slm", "ghm", "alm", "baltagi_li")
_EFFECTS = ("individual", "time", "twoways")


@dataclass
class PanelLMTestResult(ResultProtocolMixin):
    """Outcome of :func:`panel_lm_test`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per test: ``test``, ``effect`` (what is tested),
        ``alternative``, ``statistic``, ``distribution``, ``df``, ``pvalue``.
    statistic, pvalue : float
        Those of the first row.
    n_obs, n_units, n_periods : int
        Sample.
    n_adjacent_pairs : int
        Pairs of rows one period apart within a unit (the serial-correlation
        tests use them).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"id": np.repeat(range(30), 6),
    ...                   "t": np.tile(range(6), 30),
    ...                   "x": rng.normal(size=180)})
    >>> d["y"] = d["x"] + np.repeat(rng.normal(size=30), 6) + rng.normal(size=180)
    >>> res = sp.panel_lm_test(d, "y ~ x", id="id", time="t", test="bp")
    >>> list(res.table["effect"])
    ['individual', 'time', 'twoways']
    >>> bool(res.get("bp", "individual")["pvalue"] < 0.001)
    True
    """

    table: pd.DataFrame
    n_obs: int
    n_units: int
    n_periods: int
    n_adjacent_pairs: int
    residuals: pd.Series = field(repr=False, default_factory=pd.Series)

    @property
    def statistic(self) -> float:
        return float(self.table["statistic"].iloc[0])

    @property
    def pvalue(self) -> float:
        return float(self.table["pvalue"].iloc[0])

    def get(self, test: str, effect: Optional[str] = None) -> Dict[str, Any]:
        """One row of the table as a dictionary."""
        hit = self.table["test"] == test
        if effect is not None:
            hit &= self.table["effect"] == effect
        if not hit.any():
            raise KeyError(
                f"no test {test!r} with effect {effect!r}; the table has "
                f"{list(zip(self.table['test'], self.table['effect']))}"
            )
        row = self.table[hit].iloc[0].to_dict()
        return {str(k): v for k, v in row.items()}

    def summary(self) -> str:
        head = "Lagrange multiplier tests for panel error components"
        lines = [
            head,
            "=" * 78,
            f"Rows: {self.n_obs}   Units: {self.n_units}   "
            f"Periods: {self.n_periods}   Adjacent pairs: {self.n_adjacent_pairs}",
            "-" * 78,
            f"{'test':<12}{'H1':<32}{'statistic':>12}  {'distribution':<12}"
            f"{'p-value':>8}",
            "-" * 78,
        ]
        for row in self.table.itertuples(index=False):
            what = f"{row.effect} ({row.alternative})"
            lines.append(
                f"{row.test:<12}{what:<32}{row.statistic:>12.4f}  "
                f"{row.distribution:<12}{row.pvalue:>8.4f}"
            )
        lines.append("-" * 78)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _pair_sum(e: np.ndarray, codes: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Sum of ``e_a e_b`` over the pairs of rows of a group, the number of
    pairs, and the group sizes."""
    size = np.bincount(codes).astype(float)
    tot = np.bincount(codes, weights=e)
    return (
        0.5 * float(tot @ tot - e @ e),
        0.5 * float(size @ size - size.sum()),
        size,
    )


def _clock(design: PanelDesign, data: pd.DataFrame, time: str) -> np.ndarray:
    """Position of each row's period among all periods of ``data``."""
    levels = np.sort(data[time].dropna().unique())
    pos = np.searchsorted(levels, np.asarray(design.period_labels))
    return np.asarray(pos[design.period])


def _adjacent(design: PanelDesign, clock: np.ndarray) -> np.ndarray:
    """Positions of the rows whose predecessor is one period earlier."""
    same = np.r_[False, design.unit[1:] == design.unit[:-1]]
    step = np.r_[False, np.diff(clock) == 1]
    return np.flatnonzero(same & step)


def _slm(
    e: np.ndarray, X: np.ndarray, factors: List[Tuple[np.ndarray, float]]
) -> Tuple[float, float, float]:
    """``(statistic, E d, sd d)`` of ``d = e'De/e'e`` with
    ``D = sum w_j G_j G_j'`` and ``G_j`` the indicators of a grouping.

    ``E d = tr(DM)/p`` and ``Var d = 2 (p tr(DMDM) - tr(DM)^2) /
    (p^2 (p + 2))`` with ``M`` the OLS residual maker and ``p`` its rank
    (the ratio of quadratic forms in normal variables is independent of its
    denominator). ``tr`` is taken through the products ``G_i'M G_j``.
    """
    n, k = X.shape
    Q, _ = np.linalg.qr(X)
    p = n - k
    ee = float(e @ e)
    d = 0.0
    blocks: List[Tuple[np.ndarray, int, np.ndarray, float]] = []
    for codes, w in factors:
        m = int(codes.max()) + 1
        s = np.bincount(codes, weights=e, minlength=m)
        d += w * float(s @ s) / ee
        GQ = np.column_stack([np.bincount(codes, weights=q, minlength=m) for q in Q.T])
        blocks.append((codes, m, GQ, w))
    t1 = sum(w * (n - float(np.sum(GQ * GQ))) for _, _, GQ, w in blocks)
    t2 = 0.0
    for ci, mi, Gi, wi in blocks:
        for cj, mj, Gj, wj in blocks:
            cross = np.zeros((mi, mj))
            np.add.at(cross, (ci, cj), 1.0)
            cross -= Gi @ Gj.T
            t2 += wi * wj * float(np.sum(cross * cross))
    mean = t1 / p
    var = 2.0 * (p * t2 - t1**2) / (p**2 * (p + 2.0))
    sd = float(np.sqrt(max(var, 0.0)))
    return (d - mean) / sd if sd > 0 else float("nan"), mean, sd


def _baltagi_li(design: PanelDesign, clock: np.ndarray) -> Tuple[float, float]:
    """``(signed root, LM)`` of AR(1) errors in the random-effects model.

    Score of the Gaussian likelihood in the AR(1) parameter at the
    restricted ML estimates, divided by its standard deviation from the
    expected information of ``(lambda, s2_u, s2_e)``.
    """
    from ._re_iterated import ml_components

    unit, X, y = design.unit, design.X, design.y
    period = np.zeros(len(y), dtype=int)
    parts = {
        "y": y,
        "Xs": X[:, [j for j, n in enumerate(design.names) if n != "Intercept"]],
        "Xc": X,
        "unit": unit,
        "period": period,
        "N": len(design.groups),
        "T": 1,
    }
    start = (float(np.var(y)), float(np.var(y)))
    fit = ml_components(parts, False, start)
    s2e, s2u = fit["components"]
    from ._ec_operator import ErrorComponents

    ec = ErrorComponents(unit, period, s2u / s2e)
    ViX = ec.solve(X)
    b = np.linalg.solve(X.T @ ViX, ViX.T @ y)
    e = y - X @ b
    score = 0.0
    info = np.zeros((3, 3))
    cache: Dict[bytes, Any] = {}
    for g in design.groups:
        gap = clock[g] - clock[g][0]
        key = gap.tobytes()
        if key not in cache:
            T = len(g)
            V = s2u * np.ones((T, T)) + s2e * np.eye(T)
            Vi = np.linalg.inv(V)
            G = s2e * (np.abs(gap[:, None] - gap[None, :]) == 1)
            W = [Vi @ G, Vi @ np.ones((T, T)), Vi]
            block = np.array([[0.5 * np.sum(A * B.T) for B in W] for A in W])
            cache[key] = (Vi, G, 0.5 * float(np.trace(W[0])), block)
        Vi, G, half_trace, block = cache[key]
        ve = Vi @ e[g]
        score += 0.5 * float(ve @ G @ ve) - half_trace
        info += block
    keep = [0, 1, 2] if s2u > 0 else [0, 2]
    var = 1.0 / np.linalg.inv(info[np.ix_(keep, keep)])[0, 0]
    z = score / np.sqrt(var)
    return float(z), float(z * z)


def panel_lm_test(
    data: pd.DataFrame,
    formula: str,
    *,
    id: str,  # noqa: A002
    time: str,
    test: Literal[
        "all", "bp", "honda", "kw", "slm", "ghm", "alm", "baltagi_li"
    ] = "all",
    effect: Optional[Literal["individual", "time", "twoways"]] = None,
    convention: Literal["score", "xttest1"] = "score",
) -> PanelLMTestResult:
    """Lagrange multiplier tests for unit, time and AR(1) error components.

    The tests of Baltagi's chapters 4 and 5 on one table: is pooled OLS
    enough, or does the error contain a unit effect, a time effect, or
    serial correlation? Balanced and unbalanced panels.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel, one row per unit and period.
    formula : str
        ``"y ~ x1 + x2"``, the pooled regression whose errors are tested.
    id, time : str
        Unit and period columns. Two rows of a unit are adjacent when their
        periods are neighbours among the periods present in ``data``.
    test : str, default 'all'
        ``'bp'``
            Breusch-Pagan, two-sided (Stata ``xttest0`` for the unit effect;
            R ``plm::plmtest(type='bp')``).
        ``'honda'``, ``'kw'``
            One-sided Honda and King-Wu statistics, standard normal under
            the null and in the upper tail with an effect
            (``plmtest(type='honda' | 'kw')``); the two differ only for the
            two-way alternative.
        ``'slm'``
            The Honda and the King-Wu statistic standardised by the exact
            finite-sample mean and variance, whose normal approximation is
            better with many regressors or uneven groups.
        ``'ghm'``
            Gourieroux-Holly-Monfort test of both effects
            (``plmtest(type='ghm')``).
        ``'alm'``
            The tests of Bera, Sosa-Escudero and Yoon for a unit effect and
            AR(1) / MA(1) errors: the simple ones (``lm``), the ones robust
            to the other departure (``alm``) and the joint test: Stata
            ``xttest1, unadjusted``; ``plm::pbsytest``.
        ``'baltagi_li'``
            Baltagi and Li test of AR(1) / MA(1) errors with random unit
            effects of any size, from the random-effects ML fit
            (``plm::pbltest``).
        ``'all'``
            All of them.
    effect : {'individual', 'time', 'twoways'}, optional
        Keep only the tests of this alternative (``bp``, ``honda``, ``kw``,
        ``slm``, ``ghm``). Left out, all three.
    convention : {'score', 'xttest1'}, default 'score'
        Scale of the lag products in the ``alm`` rows. ``'score'`` is the
        score of the likelihood: they are divided by the sum of squares of
        all residuals. Stata's ``xttest1`` and ``plm::pbsytest`` divide by
        the sum over the rows that have a lag (``'xttest1'`` gives their
        numbers, and those of Baltagi's table 5.3). That makes the term
        ``T/(T-1)`` too large: in simulations with 5 periods their 5% tests
        of serial correlation reject a true null 12-13% of the time, and
        their robust test no longer stays near its level when there is a
        unit effect.

    Returns
    -------
    PanelLMTestResult
        ``.table`` with one row per test, ``.get(test, effect)``,
        ``.summary()``.

    Raises
    ------
    MethodIncompatibility
        Unknown ``test`` or ``effect``, ``'ghm'`` for a one-way effect,
        repeated (id, time) rows.
    DataInsufficient
        Fewer than two units, no unit with two periods, or no residual
        degrees of freedom.

    Notes
    -----
    The two-sided ``bp`` statistic ignores that a variance cannot be
    negative; ``honda`` (or the halved p-value of ``sp.xttest0``) does not.
    A test of one departure alone rejects when only the other is present:
    read the ``alm`` rows for that question. In a panel with gaps inside
    units only rows exactly one period apart count as a lag; Stata's
    ``xttest1`` refuses such a panel and ``plm::pbsytest`` treats it in
    another way, so the serial-correlation rows have no reference there.
    ``plm::pbltest`` agrees on balanced panels only.

    The unit statistic equals Stata 18 ``xttest0``, the ``alm`` rows with
    ``convention='xttest1'`` equal ``xttest1`` (st0143), and ``bp``,
    ``honda``, ``kw``, ``ghm`` and ``baltagi_li`` equal ``plm`` 2.6.7
    (``tests/reference_parity/test_panel_lm_parity.py``).

    References
    ----------
    Breusch-Pagan [@breusch1980lagrange]; Honda [@honda1985testing]; King
    and Wu [@king1997locally]; Gourieroux, Holly and Monfort
    [@gourieroux1982likelihood]; Moulton and Randolph
    [@moulton1989alternative]; Bera, Sosa-Escudero and Yoon
    [@bera2001tests]; Sosa-Escudero and Bera [@sosaescudero2008tests];
    Baltagi and Li [@baltagi1995testing].

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> d = pd.DataFrame({"id": np.repeat(range(40), 6),
    ...                   "t": np.tile(range(6), 40),
    ...                   "x": rng.normal(size=240)})
    >>> d["y"] = d["x"] + np.repeat(rng.normal(size=40), 6) + rng.normal(size=240)
    >>> res = sp.panel_lm_test(d, "y ~ x", id="id", time="t", test="alm")
    >>> list(res.table["effect"])
    ['individual', 'individual', 'individual', 'ar1', 'ar1', 'individual+ar1']
    >>> bool(res.get("alm", "individual")["pvalue"] < 0.01)
    True
    """
    if test not in _TESTS:
        raise MethodIncompatibility(
            f"sp.panel_lm_test: test={test!r} is not one of {list(_TESTS)}.",
            recovery_hint="Pass one of them, or test='all'.",
            diagnostics={"test": test},
        )
    if effect is not None and effect not in _EFFECTS:
        raise MethodIncompatibility(
            f"sp.panel_lm_test: effect={effect!r} is not one of {list(_EFFECTS)}.",
            recovery_hint="Pass 'individual', 'time' or 'twoways', or leave it out.",
            diagnostics={"effect": effect},
        )
    if test == "ghm" and effect in ("individual", "time"):
        raise MethodIncompatibility(
            "sp.panel_lm_test: the Gourieroux-Holly-Monfort test is for both "
            "effects together.",
            recovery_hint="Use effect='twoways', or test='honda' for one effect.",
            diagnostics={"test": test, "effect": effect},
        )
    if convention not in ("score", "xttest1"):
        raise MethodIncompatibility(
            f"sp.panel_lm_test: convention={convention!r} is not 'score' or "
            "'xttest1'.",
            recovery_hint="Use 'xttest1' to reproduce Stata's xttest1.",
            diagnostics={"convention": convention},
        )
    design = panel_design(formula, data, id, time, "sp.panel_lm_test")
    keep = independent_columns(design.X)
    # every statistic depends on the span of the regressors only
    X, y = reframe(design.X[:, keep], intercept="find").Z, design.y
    design.X = X
    design.names = [nm for nm, k in zip(design.names, keep) if k]
    n, k = X.shape
    N, T = len(design.unit_labels), len(design.period_labels)
    if N < 2 or n - k < 1 or max(len(g) for g in design.groups) < 2:
        raise DataInsufficient(
            f"sp.panel_lm_test: {n} rows in {N} unit(s) for {k} coefficients; "
            "the tests need two or more units, a unit with two or more "
            "periods, and residual degrees of freedom.",
            recovery_hint="Check the id and time columns.",
            diagnostics={"n": n, "N": N, "T": T, "k": k},
        )
    e = y - X @ _lstsq(X, y, rcond=None)[0]
    s2 = float(e @ e) / n
    raw_u, c_u, _ = _pair_sum(e, design.unit)
    raw_t, c_t, _ = _pair_sum(e, design.period)
    s_u, s_t = raw_u / s2, raw_t / s2
    if c_t == 0.0 and (effect in ("time", "twoways") or test == "ghm"):
        raise DataInsufficient(
            "sp.panel_lm_test: no period has two or more units, so a time "
            "effect cannot be tested.",
            recovery_hint="Use effect='individual'.",
            diagnostics={"T": T},
        )
    rows: List[Dict[str, Any]] = []

    def add(
        name: str, what: str, alternative: str, stat: float, dist: str, df: Any
    ) -> None:
        if dist == "normal":
            p = float(stats.norm.sf(stat))
        elif dist == "chi2":
            p = float(stats.chi2.sf(stat, df))
        else:  # 1/4 chi2(0) + 1/2 chi2(1) + 1/4 chi2(2)
            p = (
                0.5 * float(stats.chi2.sf(stat, 1))
                + 0.25 * float(stats.chi2.sf(stat, 2))
                if stat > 0
                else 1.0
            )
        rows.append(
            {
                "test": name,
                "effect": what,
                "alternative": alternative,
                "statistic": float(stat),
                "distribution": f"chi2({df})" if dist == "chi2" else dist,
                "df": df if dist == "chi2" else None,
                "pvalue": p,
            }
        )

    effects = [effect] if effect is not None else list(_EFFECTS)
    if c_t == 0.0:
        effects = [w for w in effects if w == "individual"]
    h_u = s_u / np.sqrt(c_u)
    h_t = s_t / np.sqrt(c_t) if c_t > 0 else float("nan")
    one = {"individual": h_u, "time": h_t}
    for what in effects:
        if test in ("all", "bp"):
            if what == "twoways":
                add("bp", what, "two-sided", h_u**2 + h_t**2, "chi2", 2)
            else:
                add("bp", what, "two-sided", one[what] ** 2, "chi2", 1)
    for what in effects:
        if test in ("all", "honda"):
            v = (h_u + h_t) / np.sqrt(2.0) if what == "twoways" else one[what]
            add("honda", what, "one-sided", v, "normal", None)
        if test in ("all", "kw"):
            v = (s_u + s_t) / np.sqrt(c_u + c_t) if what == "twoways" else one[what]
            add("kw", what, "one-sided", v, "normal", None)
    if test in ("all", "slm"):
        u, t = design.unit, design.period
        a_u = 1.0 / np.sqrt(c_u)
        a_t = 1.0 / np.sqrt(c_t) if c_t > 0 else 0.0
        for what in effects:
            if what == "twoways":
                add(
                    "slm_honda",
                    what,
                    "one-sided",
                    _slm(e, X, [(u, a_u), (t, a_t)])[0],
                    "normal",
                    None,
                )
                add(
                    "slm_kw",
                    what,
                    "one-sided",
                    _slm(e, X, [(u, 1.0), (t, 1.0)])[0],
                    "normal",
                    None,
                )
            else:
                codes = u if what == "individual" else t
                add(
                    "slm",
                    what,
                    "one-sided",
                    _slm(e, X, [(codes, 1.0)])[0],
                    "normal",
                    None,
                )
    if test in ("all", "ghm") and "twoways" in effects:
        v = max(h_u, 0.0) ** 2 + max(h_t, 0.0) ** 2
        add("ghm", "twoways", "one-sided", v, "chibar2", None)
    clock = _clock(design, data, time)
    second = _adjacent(design, clock)
    P = float(len(second))
    if test in ("alm", "baltagi_li") and P == 0:
        raise DataInsufficient(
            "sp.panel_lm_test: no unit is observed in two adjacent periods, so "
            "serial correlation cannot be tested.",
            recovery_hint="Use test='bp' or 'honda'.",
            diagnostics={"adjacent_pairs": 0},
        )
    if test in ("all", "alm") and P > 0 and effect is None:
        # xttest1 and plm divide the lag products by the sum of squares of
        # the rows that have a lag: T/(T-1) too large when T is small
        base = e if convention == "score" else e[second]
        s_l = n * float(e[second] @ e[second - 1]) / float(base @ base)
        add("lm", "individual", "two-sided", h_u**2, "chi2", 1)
        if c_u > P:
            root = (s_u - s_l) / np.sqrt(c_u - P)
            add("alm", "individual", "two-sided", root**2, "chi2", 1)
            add("alm_onesided", "individual", "one-sided", root, "normal", None)
        add("lm", "ar1", "two-sided", s_l**2 / P, "chi2", 1)
        if c_u > P:
            r = P / c_u
            alm = (s_l - r * s_u) ** 2 / (P * (1.0 - r))
            add("alm", "ar1", "two-sided", alm, "chi2", 1)
            joint = root**2 + s_l**2 / P
            add("joint", "individual+ar1", "two-sided", joint, "chi2", 2)
    if test in ("all", "baltagi_li") and P > 0 and c_u > P and effect is None:
        z, lm = _baltagi_li(design, clock)
        add("baltagi_li", "ar1", "two-sided", lm, "chi2", 1)
        add("baltagi_li", "ar1", "one-sided", z, "normal", None)
    return PanelLMTestResult(
        table=pd.DataFrame(rows),
        n_obs=n,
        n_units=N,
        n_periods=T,
        n_adjacent_pairs=int(P),
        residuals=pd.Series(e, index=design.index),
    )
