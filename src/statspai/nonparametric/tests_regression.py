"""Kernel tests on regressions: the functional form of a model, the
significance of regressors and homoskedasticity.

The null distribution of every statistic comes from a bootstrap that
imposes the null. The kernel moment statistics also have a normal limit,
which is reported; it is slow, and one-sided tests based on it reject too
rarely in small samples.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_semi_common import (
    KernelTestResult,
    RefitSpec,
    Regressors,
    Smoother,
    check_choice,
    check_count,
    cluster_codes,
    complete_rows,
    name_list,
    need_identified,
    numeric_columns,
    upper_pvalue,
    wild_weights,
)

__all__ = ["npspec_test", "npsig_test", "nphet_test"]

_BOOTS = ("mammen", "rademacher", "iid")
_SPEC = ("li-wang", "ullah", "horowitz-hardle", "hardle-mammen")


# -- pieces --------------------------------------------------------------
def moment_statistic(
    K: np.ndarray, u: np.ndarray, volume: float
) -> Tuple[np.ndarray, np.ndarray]:
    """``(T, I)`` per column of ``u`` for a kernel matrix with zero diagonal:
    ``I = sum_{i != j} u_i u_j K_ij / (n (n - 1) h)`` and
    ``T = n h^(1/2) I / s``, ``s^2 = 2 sum u_i^2 u_j^2 K_ij^2 / (n (n - 1) h)``.
    """
    n = K.shape[0]
    pairs = n * (n - 1.0) * volume
    raw = np.einsum("nb,nb->b", u, K @ u) / pairs
    v = u * u
    s2 = 2.0 * np.einsum("nb,nb->b", v, (K * K) @ v) / pairs
    with np.errstate(divide="ignore", invalid="ignore"):
        return n * np.sqrt(volume) * raw / np.sqrt(s2), raw


def _bootstrap_errors(
    u: np.ndarray,
    draws: int,
    kind: str,
    rng: np.random.Generator,
    code: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``(n, draws)`` bootstrap errors from the residuals ``u``."""
    n = u.size
    if kind == "iid":
        if code is not None:
            raise MethodIncompatibility(
                "boot='iid' ignores the clusters.",
                recovery_hint="Use boot='mammen' or 'rademacher' with cluster=.",
            )
        return np.asarray((u - u.mean())[rng.integers(0, n, size=(n, draws))])
    return np.asarray(u[:, None] * wild_weights(rng, n, draws, kind, code))


def _formula_variables(formula: str, columns: Sequence[str]) -> List[str]:
    """Columns of the data named on the right-hand side, in order."""
    rhs = formula.split("~", 1)[1]
    words = re.findall(r"`([^`]+)`|([^\W\d][\w.]*)", rhs)
    out: List[str] = []
    for quoted, bare in words:
        w = quoted or bare
        if w in columns and w not in out:
            out.append(w)
    return out


def _ols_spec(data: pd.DataFrame, formula: str, extra: List[str], fn: str) -> RefitSpec:
    from ..core.utils import create_design_matrices

    if "~" not in formula:
        raise MethodIncompatibility(
            f"{fn}: the null formula needs the outcome: 'y ~ x1 + x2'.",
            recovery_hint="Write the outcome on the left of '~'.",
        )
    used = _formula_variables(formula, [str(c) for c in data.columns])
    names = list(dict.fromkeys([*extra, *used])) if not extra else extra
    keep = list(dict.fromkeys([*names, *used]))
    ok = data[keep].notna().all(axis=1).to_numpy() if keep else np.ones(len(data), bool)
    rows = np.flatnonzero(ok)
    sub = data.iloc[rows].reset_index(drop=True)
    yd, Xd = create_design_matrices(formula, sub)
    inner = np.asarray(yd.index)
    sub, rows = sub.iloc[inner].reset_index(drop=True), rows[inner]
    y = np.asarray(yd, dtype=float).reshape(-1)
    X = np.asarray(Xd, dtype=float)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    Q = U[:, s > s[0] * 1e-10] if s.size else U
    return RefitSpec(
        y=y,
        fitted=Q @ (Q.T @ y),
        refit=lambda Y: Q @ (Q.T @ Y),
        frame=sub[names],
        names=names,
        rows=rows,
        label=f"OLS of {formula}",
    )


def _callable_spec(
    data: pd.DataFrame, fit: Callable[[np.ndarray], Any], y: str, x: List[str], fn: str
) -> RefitSpec:
    frame, rows = complete_rows(data, [y, *x], fn)
    yv = numeric_columns(frame, [y], fn)[:, 0]

    def one(v: np.ndarray) -> np.ndarray:
        out = np.asarray(fit(v), dtype=float).reshape(-1)
        if out.size != v.size:
            raise MethodIncompatibility(
                f"{fn}: the null function returned {out.size} fitted values for "
                f"{v.size} outcomes.",
                recovery_hint="It receives the outcomes of the complete rows and "
                "must return as many fitted values; drop missing rows first.",
            )
        return out

    return RefitSpec(
        y=yv,
        fitted=one(yv),
        refit=lambda Y: np.column_stack([one(Y[:, b]) for b in range(Y.shape[1])]),
        frame=frame[x],
        names=x,
        rows=rows,
        label="user-supplied model",
    )


def _spec_of(result: Any, what: str, fn: str) -> RefitSpec:
    spec = getattr(result, "_refit_spec", None)
    if not isinstance(spec, RefitSpec):
        raise MethodIncompatibility(
            f"{fn}: {what} must be a formula, a function of the outcome or the "
            "result of sp.semipar, sp.single_index, sp.npadditive or "
            f"sp.smooth_coef; got {type(result).__name__}.",
            recovery_hint="For another estimator pass a function y -> fitted values "
            "with y= and x=.",
        )
    return spec


# -- functional form -----------------------------------------------------
def npspec_test(
    data: Optional[pd.DataFrame] = None,
    null: Union[str, Callable[[np.ndarray], Any], Any] = None,
    x: Union[str, Sequence[str], None] = None,
    y: Optional[str] = None,
    method: str = "li-wang",
    alternative: Any = None,
    bandwidth: Any = "rot",
    degree: int = 0,
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    boot: str = "mammen",
    cluster: Optional[str] = None,
    n_boot: int = 399,
    seed: Optional[int] = 0,
) -> KernelTestResult:
    """Test a parametric or semiparametric regression against a
    nonparametric one.

    Parameters
    ----------
    data : DataFrame, optional
        Needed when ``null`` is a formula or a function.
    null : str, callable or result
        The model under the null: a formula estimated by OLS
        (``"y ~ x1 + I(x1**2)"``), a function that takes the outcomes and
        returns the fitted values (any other estimator; give ``y`` and
        ``x``), or the result of ``sp.semipar``, ``sp.single_index``,
        ``sp.npadditive`` or ``sp.smooth_coef``.
    x : str or sequence of str, optional
        Variables of the alternative. Default: those of the null model.
    y : str, optional
        Outcome, when ``null`` is a function.
    method : str, default "li-wang"
        ``"li-wang"``: the kernel moment statistic
        ``sum_{i != j} u_i u_j K_ij`` of Zheng (1996)
        [@zheng1996consistent] and Li and Wang (1998) [@li1998simple],
        R ``np::npcmstest``; no smoothing of the outcome is involved.
        ``"ullah"``: ``(SSR0 - SSR1) / SSR1`` with the sums of squared
        residuals of the two models (Ullah 1985).
        ``"horowitz-hardle"``: ``sum (y - m0)(m1 - m0)``, the moment of
        Horowitz and Hardle (1994) [@horowitz1994testing] between the
        residuals of the null and the gap between the two fits.
        ``"hardle-mammen"``: ``h^(q/2) sum (m1 - S m0)^2`` with the null
        fit smoothed like the alternative (Hardle and Mammen 1993
        [@hardle1993comparing]), Stata ``semipar, test()``.
    alternative : result, optional
        A semiparametric alternative (parametric against semiparametric),
        for ``"ullah"`` and ``"horowitz-hardle"``. Default: local
        polynomial regression on ``x``.
    bandwidth : "rot", "cv", "aicc", number, sequence or dict
        Bandwidths of the kernel or of the alternative. ``"rot"`` is
        ``1.06 sd n^(-1/(4 + q))``; ``"cv"`` and ``"aicc"`` minimise the
        criterion for the regression of ``y`` on ``x`` (the choice of
        ``npcmstest``).
    degree : {0, 1, 2}, default 0
        Local constant, linear or quadratic alternative.
    kernel : str, default "gaussian"
        Kernel of the continuous variables.
    unordered, ordered : sequence of str
        Categorical variables of ``x``.
    boot : {"mammen", "rademacher", "iid"}, default "mammen"
        Wild bootstrap (valid under heteroskedasticity) or resampling of
        the centred residuals.
    cluster : str, optional
        One wild weight per cluster. Rows without a cluster are left out.
    n_boot : int, default 399
        Bootstrap samples. 0 reports the normal p-value of ``"li-wang"``.
    seed : int, optional
        Seed of the bootstrap.

    Returns
    -------
    KernelTestResult

    Notes
    -----
    For ``"li-wang"`` the statistic is
    ``T = n h^(1/2) I / s`` with ``s^2 = 2 sum_{i != j} u_i^2 u_j^2 K_ij^2 /
    (n (n - 1) h)``, N(0, 1) under the null; ``raw`` is ``I``.
    ``npcmstest`` divides its sums by ``n^2``: its ``In`` is
    ``(n - 1) / n`` times ``raw`` and its ``Jn`` is ``sqrt((n - 1) / n)``
    times ``T`` at the same bandwidths. The null model is estimated again
    in every bootstrap sample, with its bandwidths held fixed when it is
    semiparametric.

    References
    ----------
    [@zheng1996consistent], [@li1998simple], [@horowitz1994testing],
    [@hardle1993comparing], [@henderson2015applied]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(6)
    >>> df = pd.DataFrame({"x": rng.uniform(-2, 2, 150)})
    >>> df["y"] = df.x + df.x**2 + rng.normal(size=150)
    >>> sp.npspec_test(df, "y ~ x", n_boot=99).reject()
    True
    >>> sp.npspec_test(df, "y ~ x + I(x**2)", n_boot=99).reject()
    False
    """
    fn = "npspec_test"
    check_choice(method, _SPEC, "method", fn)
    check_choice(boot, _BOOTS, "boot", fn)
    if degree not in (0, 1, 2):
        check_choice(str(degree), ("0", "1", "2"), "degree", fn)
    n_boot = check_count(n_boot, "n_boot", fn)
    if n_boot == 0 and method != "li-wang":
        raise MethodIncompatibility(
            f"{fn}: method={method!r} has bootstrap p-values only.",
            recovery_hint="Pass n_boot=399, or method='li-wang'.",
        )
    if null is None:
        raise MethodIncompatibility(
            f"{fn}: null= is missing.",
            recovery_hint="Pass a formula such as 'y ~ x1 + x2'.",
        )
    xs = name_list(x, "x", fn, required=False)
    if isinstance(null, str) or callable(null):
        if not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                f"{fn}: data must be a pandas DataFrame.",
                recovery_hint="Pass the data frame first.",
            )
        if cluster is not None:  # a missing label is not a cluster of its own
            check_columns(data, {"cluster": cluster}, function=fn)
            data = data[data[cluster].notna()]
    if isinstance(null, str):
        spec = _ols_spec(data, null, xs, fn)
    elif callable(null):
        if y is None or not xs:
            raise MethodIncompatibility(
                f"{fn}: a function as null needs y= and x=.",
                recovery_hint="Name the outcome and the regressors.",
            )
        spec = _callable_spec(data, null, y, xs, fn)
    else:
        spec = _spec_of(null, "null", fn)
        if xs and set(xs) != set(spec.names):
            if data is None:
                raise MethodIncompatibility(
                    f"{fn}: x= names other variables than the null model.",
                    recovery_hint="Pass data= as well.",
                )
            extra = data.iloc[spec.rows][xs].reset_index(drop=True)
            if extra.isna().any().any():
                raise DataInsufficient(
                    f"{fn}: x has missing values in the rows of the null model.",
                    recovery_hint="Estimate the null model on complete rows.",
                )
            spec = RefitSpec(**{**spec.__dict__, "frame": extra, "names": xs})
    if not spec.names:
        raise MethodIncompatibility(
            f"{fn}: the null model has no regressors.",
            recovery_hint="Name the variables of the alternative in x=.",
        )
    n = spec.y.size
    u = spec.y - spec.fitted
    if float(u @ u) <= 1e-20 * float(spec.y @ spec.y):
        raise MethodIncompatibility(
            f"{fn}: the null model fits the outcome exactly.",
            recovery_hint="There are no residuals to test.",
        )
    code = None
    if cluster is not None:
        if data is None:
            raise MethodIncompatibility(
                f"{fn}: cluster= needs data=.", recovery_hint="Pass the data frame."
            )
        label = data[cluster].iloc[spec.rows]
        if label.isna().any():
            raise DataInsufficient(
                f"{fn}: {cluster!r} is missing in {int(label.isna().sum())} rows of "
                "the null model.",
                recovery_hint="Drop those rows before estimating the null model.",
            )
        code = cluster_codes(label.to_numpy())[0]
    regs = Regressors(spec.frame, spec.names, fn, unordered, ordered, kernel=kernel)
    rng = np.random.default_rng(seed)
    E = _bootstrap_errors(u, n_boot, boot, rng, code)
    info: Dict[str, Any] = {"null_model": spec.label, "boot": boot}
    asy = float("nan")
    bw_names: Dict[str, float] = {}
    if method == "li-wang":
        if alternative is not None:
            raise MethodIncompatibility(
                f"{fn}: method='li-wang' estimates no alternative.",
                recovery_hint="Use method='ullah' or 'horowitz-hardle' with "
                "alternative=.",
            )
        bw, _ = Smoother(regs, spec.y, degree).bandwidth(bandwidth, "outcome")
        K = regs.weights(bw)
        np.fill_diagonal(K, 0.0)
        U = np.column_stack([u, _null_residuals(spec, E)])
        t, raw_all = moment_statistic(K, U, regs.volume(bw))
        raw = float(raw_all[0])
        asy = float(stats.norm.sf(t[0]))
        bw_names = regs.named(bw)
    else:
        Ystar = np.column_stack([spec.y, spec.fitted[:, None] + E])
        M0 = np.column_stack([spec.fitted, spec.refit(Ystar[:, 1:])])
        S: Optional[np.ndarray] = None
        if alternative is None:
            sm = Smoother(regs, spec.y, degree)
            bw, _ = sm.bandwidth(bandwidth, "outcome")
            S = need_identified(sm.matrix(bw)[0], fn, "alternative")
            M1 = S @ Ystar
            vol, bw_names = regs.volume(bw), regs.named(bw)
            info["alternative_model"] = f"local polynomial, degree {degree}"
        else:
            alt = _spec_of(alternative, "alternative", fn)
            if alt.y.size != n or not np.allclose(alt.y, spec.y, rtol=1e-12):
                raise MethodIncompatibility(
                    f"{fn}: the two models were not estimated on the same rows.",
                    recovery_hint="Drop the missing values of all variables first.",
                )
            M1 = np.column_stack([alt.fitted, alt.refit(Ystar[:, 1:])])
            vol = 1.0
            info["alternative_model"] = alt.label
        if method == "ullah":
            s0 = np.sum((Ystar - M0) ** 2, axis=0)
            s1 = np.sum((Ystar - M1) ** 2, axis=0)
            t = (s0 - s1) / s1
        elif method == "horowitz-hardle":
            t = np.sum((Ystar - M0) * (M1 - M0), axis=0)
        else:
            if S is None:
                raise MethodIncompatibility(
                    f"{fn}: method='hardle-mammen' needs the nonparametric "
                    "alternative.",
                    recovery_hint="Drop alternative=, or use method='ullah'.",
                )
            t = np.sqrt(vol) * np.sum((M1 - S @ M0) ** 2, axis=0)
        raw = float(t[0])
    keys = {
        "li-wang": ("zheng1996consistent", "li1998simple"),
        "ullah": ("henderson2015applied",),
        "horowitz-hardle": ("horowitz1994testing",),
        "hardle-mammen": ("hardle1993comparing",),
    }
    labels = {
        "li-wang": "Kernel moment test (Zheng; Li-Wang)",
        "ullah": "Comparison of fits (Ullah)",
        "horowitz-hardle": "Residual moment (Horowitz-Hardle)",
        "hardle-mammen": "Squared distance of fits (Hardle-Mammen)",
    }
    return KernelTestResult(
        test="Test of the functional form of a regression",
        method=labels[method],
        null_hypothesis=f"the {spec.label} is correctly specified",
        alternative=str(info.get("alternative_model", "any other regression")),
        statistic=float(t[0]),
        pvalue=upper_pvalue(float(t[0]), t[1:]) if n_boot else asy,
        pvalue_asymptotic=asy,
        raw=raw,
        bandwidth=bw_names,
        n_obs=n,
        n_boot=n_boot,
        boot_statistics=np.asarray(t[1:]),
        details=info,
        _keys=keys[method],
    )


def _null_residuals(spec: RefitSpec, E: np.ndarray) -> np.ndarray:
    if E.shape[1] == 0:
        return E
    Y = spec.fitted[:, None] + E
    return np.asarray(Y - spec.refit(Y))


# -- significance --------------------------------------------------------
def npsig_test(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    variables: Union[str, Sequence[str]],
    method: str = "racine",
    degree: int = 1,
    bandwidth: Any = "cv",
    bandwidth_null: Any = "cv",
    pivot: bool = True,
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    boot: Optional[str] = None,
    n_boot: int = 399,
    seed: Optional[int] = 0,
) -> KernelTestResult:
    """Test that some regressors do not enter a nonparametric regression.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome.
    x : str or sequence of str
        All regressors.
    variables : str or sequence of str
        The regressors whose joint significance is tested; the others are
        kept.
    method : {"racine", "lavergne-vuong"}, default "racine"
        ``"racine"``: the mean squared partial effect (Racine 1997
        [@racine1997consistent]; Racine, Hart and Li 2006
        [@racine2006testing] for categorical variables), R
        ``np::npsigtest``. ``"lavergne-vuong"``: the kernel moment of
        Lavergne and Vuong (2000) [@lavergne2000nonparametric], which
        estimates the restricted regression only and has a normal limit.
    degree : {0, 1}, default 1
        Local constant or local linear regression (``"racine"``).
        ``"lavergne-vuong"`` uses density-weighted local constant fits.
    bandwidth : "cv", "aicc", "rot", number, sequence or dict
        Bandwidths of the regression on ``x``.
    bandwidth_null : same, default "cv"
        Bandwidths of the regression on the kept variables
        (``"lavergne-vuong"`` only; refused otherwise).
    pivot : bool, default True
        Divide each partial effect by its standard error (``"racine"``).
        With ``False`` the test rejects too often: a true null 22% of the
        time at a nominal 5% (``n = 80``), against 5% with the default.
    kernel : str, default "gaussian"
        Kernel of the continuous variables.
    unordered, ordered : sequence of str
        Categorical regressors.
    boot : {"mammen", "rademacher", "iid"}, optional
        Default ``"iid"`` for ``"racine"`` (as ``npsigtest``) and
        ``"mammen"`` for ``"lavergne-vuong"``.
    n_boot : int, default 399
        Bootstrap samples. 0 reports the normal p-value of
        ``"lavergne-vuong"``.
    seed : int, optional
        Seed of the bootstrap.

    Returns
    -------
    KernelTestResult

    Notes
    -----
    ``"racine"``: continuous variable ``mean_i g_j(x_i)^2`` (gradients
    ``g_j``; divided by their variance with ``pivot``), categorical
    variable the sum over categories of the mean squared difference from
    the first category, added over ``variables``. The bootstrap imposes the
    null by holding the tested variables at their median (most frequent
    category) and adds resampled residuals; bandwidths are held fixed
    (``npsigtest(boot.type = "I")``). Without ``pivot`` the statistic of a
    continuous variable equals ``In`` of ``npsigtest`` at the same
    bandwidths; with it the standard errors differ (a sandwich of the
    smoother here, an asymptotic formula in np). For a categorical variable
    np averages over the category each observation has, not over all of them.

    ``"lavergne-vuong"``: the statistic sums
    ``(y_i - y_k) L_ik (y_j - y_l) L_jl K_ij`` over distinct ``i, j, k, l``,
    with ``L`` the kernel of the kept variables and ``K`` that of all.

    .. versionchanged:: 1.62.0
        The bandwidth search runs in rescaled units. It stopped on absolute
        tolerances, so that with an outcome or a regressor in very large or
        very small units it could end away from the minimum.

    References
    ----------
    [@racine1997consistent], [@racine2006testing], [@lavergne2000nonparametric]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(7)
    >>> df = pd.DataFrame(rng.normal(size=(100, 2)), columns=["x1", "x2"])
    >>> df["y"] = np.sin(2 * df.x1) + 0.5 * rng.normal(size=100)
    >>> a = sp.npsig_test(df, "y", ["x1", "x2"], "x1", n_boot=99)
    >>> a.reject()
    True
    """
    fn = "npsig_test"
    check_choice(method, ("racine", "lavergne-vuong"), "method", fn)
    n_boot = check_count(n_boot, "n_boot", fn)
    boot = boot or ("iid" if method == "racine" else "mammen")
    check_choice(boot, _BOOTS, "boot", fn)
    xs = name_list(x, "x", fn)
    tested = name_list(variables, "variables", fn)
    stray = [v for v in tested if v not in xs]
    if stray:
        raise MethodIncompatibility(
            f"{fn}: {stray} is not among the regressors x.",
            recovery_hint="variables= must name members of x=.",
        )
    frame, _ = complete_rows(data, [y, *xs], fn)
    yv = numeric_columns(frame, [y], fn)[:, 0]
    regs = Regressors(frame, xs, fn, unordered, ordered, kernel=kernel)
    rng = np.random.default_rng(seed)
    asy = float("nan")
    if method == "racine":
        if not (isinstance(bandwidth_null, str) and bandwidth_null == "cv"):
            raise MethodIncompatibility(
                f"{fn}: method='racine' estimates no regression on the kept "
                "variables alone, so bandwidth_null= has no use.",
                recovery_hint="Drop it, or use method='lavergne-vuong'.",
            )
        if n_boot == 0:
            raise MethodIncompatibility(
                f"{fn}: method='racine' has bootstrap p-values only.",
                recovery_hint="Pass n_boot=399.",
            )
        if degree not in (0, 1):
            check_choice(str(degree), ("0", "1"), "degree", fn)
        sm = Smoother(regs, yv, degree)
        bw, _ = sm.bandwidth(bandwidth, "regression")
        t, raw = _racine(sm, yv, bw, tested, pivot, boot, n_boot, rng)
        named = regs.named(bw)
    else:
        kept = [v for v in xs if v not in tested]
        if not kept:
            raise MethodIncompatibility(
                f"{fn}: method='lavergne-vuong' needs a regressor that is kept.",
                recovery_hint="Use npspec_test(null='y ~ 1', x=...) to test all.",
            )
        rw = Regressors(frame, kept, fn, unordered, ordered, kernel=kernel)
        bx, _ = Smoother(regs, yv, 0).bandwidth(bandwidth, "regression")
        sw = Smoother(rw, yv, 0)
        bw_w, _ = sw.bandwidth(bandwidth_null, "restricted regression")
        K, L = regs.weights(bx), rw.weights(bw_w)
        np.fill_diagonal(K, 0.0)
        np.fill_diagonal(L, 0.0)
        g = need_identified(L / L.sum(axis=1, keepdims=True), fn, "regression") @ yv
        E = _bootstrap_errors(yv - g, n_boot, boot, rng)
        Y = np.column_stack([yv, g[:, None] + E])
        t, raw_all = _lavergne_vuong(Y, K, L, regs.volume(bx), rw.volume(bw_w))
        raw, asy = float(raw_all[0]), float(stats.norm.sf(t[0]))
        named = {
            **regs.named(bx),
            **{f"{k} (null)": v for k, v in rw.named(bw_w).items()},
        }
    return KernelTestResult(
        test="Significance in a nonparametric regression",
        method=(
            "Mean squared partial effect (Racine)"
            if method == "racine"
            else "Kernel moment (Lavergne-Vuong)"
        ),
        null_hypothesis=f"E[{y} | x] does not depend on {', '.join(tested)}",
        alternative="it does",
        statistic=float(t[0]),
        pvalue=upper_pvalue(float(t[0]), t[1:]) if n_boot else asy,
        pvalue_asymptotic=asy,
        raw=raw,
        bandwidth=named,
        n_obs=yv.size,
        n_boot=n_boot,
        boot_statistics=np.asarray(t[1:]),
        details={"variables": tested, "boot": boot, "pivot": bool(pivot)},
        _keys=(
            ("racine1997consistent", "racine2006testing")
            if method == "racine"
            else ("lavergne2000nonparametric",)
        ),
    )


def _racine(
    sm: Smoother,
    y: np.ndarray,
    bw: np.ndarray,
    tested: List[str],
    pivot: bool,
    boot: str,
    n_boot: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    regs = sm.regs
    fn = regs.fn
    x, c = regs.x, regs.c
    rows = sm.matrix(bw, deriv=regs.q > 0)
    S = need_identified(rows[0], fn, "regression")
    effects: List[np.ndarray] = []
    x0, c0 = x.copy(), c.copy()
    for v in tested:
        if v in regs.data.c_names:
            j = regs.data.c_names.index(v)
            effects.append(need_identified(rows[1 + j], fn, "gradient"))
            x0[:, j] = np.median(x[:, j])
        else:
            j = regs.data.d_names.index(v)
            base = c.copy()
            base[:, j] = 0
            first = sm.at(x, base, bw)[0]
            for k in range(1, regs.data.n_cat[j]):
                cell = c.copy()
                cell[:, j] = k
                effects.append(
                    need_identified(sm.at(x, cell, bw)[0] - first, fn, "partial effect")
                )
            c0[:, j] = int(np.bincount(c[:, j]).argmax())
    fit = S @ y
    under_null = need_identified(sm.at(x0, c0, bw)[0], fn, "restricted fit") @ y
    Y = np.column_stack(
        [y, under_null[:, None] + _bootstrap_errors(y - fit, n_boot, boot, rng)]
    )
    R2 = (Y - S @ Y) ** 2 if pivot else None
    t = np.zeros(Y.shape[1])
    raw = 0.0
    for G in effects:
        d = (G @ Y) ** 2
        raw += float(d[:, 0].mean())
        t += (d / ((G * G) @ R2) if R2 is not None else d).mean(axis=0)
    return t, raw


def _lavergne_vuong(
    Y: np.ndarray, K: np.ndarray, L: np.ndarray, vol_x: float, vol_w: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact four-index U-statistic per column of ``Y``. With
    ``a_ik = (y_i - y_k) L_ik`` and ``A_i = sum_k a_ik`` the sum over
    ``k != l`` outside ``{i, j}`` is
    ``(A_i - a_ij)(A_j - a_ji) - sum_k a_ik a_jk``."""
    n, B = Y.shape
    if n < 5:
        raise DataInsufficient("npsig_test: at least 5 observations are needed.")
    falling = n * (n - 1.0) * (n - 2.0) * (n - 3.0)
    scale = 1.0 / (falling * vol_x * vol_w**2)
    deg = L.sum(axis=1)
    raw, t = np.zeros(B), np.zeros(B)
    K2 = K * K
    for b in range(B):
        y = Y[:, b]
        a = (y[:, None] - y[None, :]) * L
        A = y * deg - L @ y
        P = (A[:, None] - a) * (A[None, :] - a.T) - a @ a.T
        raw[b] = scale * float(np.sum(K * P))
        e2 = (A / ((n - 1.0) * vol_w)) ** 2
        s2 = 2.0 * float(e2 @ K2 @ e2) / (n * (n - 1.0) * vol_x)
        t[b] = n * np.sqrt(vol_x) * raw[b] / np.sqrt(s2) if s2 > 0 else np.nan
    return t, raw


# -- heteroskedasticity --------------------------------------------------
def nphet_test(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    mean: str = "nonparametric",
    degree: int = 1,
    bandwidth: Any = "rot",
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    n_boot: int = 399,
    seed: Optional[int] = 0,
) -> KernelTestResult:
    """Kernel test of homoskedasticity against any dependence of the error
    variance on the regressors.

    The kernel moment statistic of Zheng (1996) [@zheng1996consistent]
    applied to ``u_i^2 - s^2``, where the mean is a nonparametric
    regression or a linear one. Unlike the Breusch-Pagan and White tests
    it has power against variance functions that are uncorrelated with
    ``x`` and its squares.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome.
    x : str or sequence of str
        Variables the variance may depend on (and the regressors of the
        nonparametric mean).
    mean : str, default "nonparametric"
        ``"nonparametric"``, or a formula estimated by OLS.
    degree : {0, 1, 2}, default 1
        Degree of the nonparametric mean.
    bandwidth : "rot", "cv", "aicc", number, sequence or dict
        Bandwidths of the mean and of the test statistic.
    kernel : str, default "gaussian"
        Kernel of the continuous variables.
    unordered, ordered : sequence of str
        Categorical variables of ``x``.
    n_boot : int, default 399
        Samples with errors drawn from the centred residuals, which imposes
        homoskedasticity. 0 reports the normal p-value.
    seed : int, optional
        Seed of the bootstrap.

    Returns
    -------
    KernelTestResult
        ``details["sigma2"]`` is the error variance under the null.

    References
    ----------
    [@zheng1996consistent], [@henderson2015applied]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(8)
    >>> df = pd.DataFrame({"x": rng.uniform(-2, 2, 200)})
    >>> df["y"] = df.x + np.abs(df.x) * rng.normal(size=200)
    >>> sp.nphet_test(df, "y", "x", n_boot=99).reject()
    True
    """
    fn = "nphet_test"
    n_boot = check_count(n_boot, "n_boot", fn)
    xs = name_list(x, "x", fn)
    if mean == "nonparametric":
        if degree not in (0, 1, 2):
            check_choice(str(degree), ("0", "1", "2"), "degree", fn)
        frame, _ = complete_rows(data, [y, *xs], fn)
        yv = numeric_columns(frame, [y], fn)[:, 0]
    else:
        formula = mean if "~" in mean else f"{y} ~ {mean}"
        spec = _ols_spec(data, formula, xs, fn)
        frame, yv = spec.frame, spec.y
    regs = Regressors(frame, xs, fn, unordered, ordered, kernel=kernel)
    sm = Smoother(regs, yv, degree)
    bw, _ = sm.bandwidth(bandwidth, "mean")
    refit: Callable[[np.ndarray], np.ndarray]
    if mean == "nonparametric":
        S = need_identified(sm.matrix(bw)[0], fn, "mean")

        def refit(Y: np.ndarray) -> np.ndarray:
            return np.asarray(S @ Y)

    else:
        refit = spec.refit
    fit = refit(yv[:, None])[:, 0]
    u = yv - fit
    rng = np.random.default_rng(seed)
    Y = fit[:, None] + _bootstrap_errors(u, n_boot, "iid", rng)
    U = np.column_stack([u, Y - refit(Y)]) if n_boot else u[:, None]
    R = U * U
    R = R - R.mean(axis=0)
    K = regs.weights(bw)
    np.fill_diagonal(K, 0.0)
    t, raw = moment_statistic(K, R, regs.volume(bw))
    asy = float(stats.norm.sf(t[0]))
    return KernelTestResult(
        test="Kernel test of homoskedasticity",
        method="Kernel moment of the squared residuals (Zheng)",
        null_hypothesis="the error variance does not depend on " + ", ".join(xs),
        alternative="the error variance is a function of " + ", ".join(xs),
        statistic=float(t[0]),
        pvalue=upper_pvalue(float(t[0]), t[1:]) if n_boot else asy,
        pvalue_asymptotic=asy,
        raw=float(raw[0]),
        bandwidth=regs.named(bw),
        n_obs=yv.size,
        n_boot=n_boot,
        boot_statistics=np.asarray(t[1:]),
        details={"mean": mean, "sigma2": float(np.mean(u * u))},
        _keys=("zheng1996consistent", "henderson2015applied"),
    )
