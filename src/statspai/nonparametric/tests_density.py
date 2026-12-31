"""Kernel tests on densities: equality of two distributions, a parametric
family, independence and symmetry.

All four statistics are leave-one-out estimates of an integrated squared
difference of densities, standardised so that they are N(0, 1) under the
null (Li 1996, Fan 1994, Ahmad and Li 1997). The normal limit is slow, so
the p-values come from resampling under the null; the normal one is
reported next to it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import require_finite
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_semi_common import (
    KernelTestResult,
    Regressors,
    check_choice,
    check_count,
    name_list,
    upper_pvalue,
)

__all__ = ["npdeneq_test", "npdens_test", "npindep_test", "npsym_test"]

_Values = Union[str, Sequence[str], pd.DataFrame, pd.Series, np.ndarray]
_ENTROPY_NODES = 400
#: most kinks of a density integrated piece by piece
_ENTROPY_PIECES = 4_000


# -- input ---------------------------------------------------------------
def _frame_of(v: Any, data: Optional[pd.DataFrame], what: str, fn: str) -> pd.DataFrame:
    """Columns of ``data``, or an array / Series / DataFrame, as a frame."""
    if isinstance(v, str) or (
        isinstance(v, (list, tuple)) and v and all(isinstance(s, str) for s in v)
    ):
        if data is None:
            raise MethodIncompatibility(
                f"{fn}: {what}={v!r} names columns, but data was not given.",
                recovery_hint="Pass data=, or the values themselves.",
            )
        names = name_list(v, what, fn)
        from .._input_validation import check_columns

        check_columns(data, {s: s for s in names}, function=fn)
        return data[names]
    if isinstance(v, pd.DataFrame):
        return v.rename(columns=str)
    if isinstance(v, pd.Series):
        return v.to_frame(str(v.name) if v.name is not None else what)
    a = np.asarray(v)
    if a.ndim == 1:
        return pd.DataFrame({what: a})
    if a.ndim == 2:
        return pd.DataFrame(a, columns=[f"{what}{j + 1}" for j in range(a.shape[1])])
    raise MethodIncompatibility(
        f"{fn}: {what} must be one- or two-dimensional.",
        recovery_hint="Pass a vector, a DataFrame or column names.",
    )


def _vector(v: Any, data: Optional[pd.DataFrame], fn: str) -> Tuple[np.ndarray, str]:
    f = _frame_of(v, data, "x", fn)
    if f.shape[1] != 1:
        raise MethodIncompatibility(
            f"{fn}: x must be one variable, got {f.shape[1]}.",
            recovery_hint="Test the variables one at a time.",
        )
    name = str(f.columns[0])
    f = f.dropna()
    _rows(len(f), fn)
    require_finite(f, [name], function=fn)
    try:
        return f.iloc[:, 0].to_numpy(dtype=float), name
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{fn}: {name!r} is not numeric.",
            recovery_hint="The test needs a continuous variable.",
        ) from exc


def _rows(n: int, fn: str) -> None:
    if n < 10:
        raise DataInsufficient(
            f"{fn}: {n} complete observations; at least 10 are needed.",
            recovery_hint="Check the missing values of the variables used.",
            diagnostics={"n": int(n), "needed": 10},
        )


def _asymptotic(t: float) -> float:
    return float(stats.norm.sf(t)) if np.isfinite(t) else float("nan")


def _scalar_bandwidth(value: Any, x: np.ndarray, fn: str) -> float:
    if value is None or value == "rot":
        h = 1.06 * float(np.std(x, ddof=1)) * x.size ** (-0.2)
    elif value == "sj":
        from .kdensity import kdensity

        frame = pd.DataFrame({"x": x})
        h = float(kdensity(frame, "x", bw_method="sheather-jones").bandwidth)
    elif isinstance(value, str):
        raise MethodIncompatibility(
            f"{fn}: bandwidth must be 'rot', 'sj' or a number, got {value!r}.",
            recovery_hint="Pass bandwidth='rot'.",
        )
    else:
        h = float(value)
    if not (np.isfinite(h) and h > 0):
        raise DataInsufficient(
            f"{fn}: the bandwidth is {h}; the variable must vary.",
            recovery_hint="Pass a positive bandwidth= or check the variable.",
        )
    return float(h)


def _phi(u: np.ndarray) -> np.ndarray:
    return np.asarray(np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi))


# -- equality ------------------------------------------------------------
def npdeneq_test(
    x: _Values,
    y: _Values,
    data: Optional[pd.DataFrame] = None,
    statistic: str = "isd",
    bandwidth: Any = "rot",
    kernel: str = "gaussian",
    unordered: Sequence[str] = (),
    ordered: Sequence[str] = (),
    n_boot: int = 399,
    seed: Optional[int] = 0,
) -> KernelTestResult:
    """Test that two samples come from the same distribution.

    The default statistic is the integrated squared difference of the two
    kernel densities without its diagonal terms (Li 1996
    [@li1996nonparametric]; Li, Maasoumi and Racine 2009
    [@li2009nonparametric] for mixed continuous and categorical
    variables), R ``np::npdeneqtest``. ``statistic="entropy"`` is the
    normalised Hellinger distance of Granger, Maasoumi and Racine (2004)
    [@granger2004dependence], R ``np::npunitest``.

    Parameters
    ----------
    x, y : array, Series, DataFrame or column name(s)
        The two samples, with the same variables. Their sizes may differ.
        With column names, ``data`` holds both (``x`` and ``y`` then are
        two numeric columns, such as two years side by side).
    data : DataFrame, optional
        Frame the names refer to.
    statistic : {"isd", "entropy"}, default "isd"
        Integrated squared difference, or metric entropy ``S_rho`` (one
        continuous variable).
    bandwidth : "rot", "sj", number, sequence or dict, default "rot"
        One bandwidth per variable, the same in both samples. ``"rot"`` is
        ``1.06 sd n^(-1/(4 + q))`` on the pooled sample with categorical
        cells kept apart, ``"sj"`` the Sheather-Jones plug-in (one
        variable).
    kernel : str, default "gaussian"
        Kernel of the continuous variables, as in ``sp.npregress``.
    unordered, ordered : sequence of str
        Categorical variables. Text, boolean and categorical columns are
        recognised without it.
    n_boot : int, default 399
        Resamples of the pooled sample. 0 reports the normal p-value.
    seed : int, optional
        Seed of the resampling.

    Returns
    -------
    KernelTestResult
        ``statistic`` is ``T = I / se(I)`` (or ``S_rho``), ``raw`` the
        distance ``I``.

    Notes
    -----
    ``I = sum_{i != j} K_ij / (n1 (n1 - 1)) + sum_{i != j} K_ij / (n2 (n2 - 1))
    - 2 sum_{i, j} K(x_i, y_j) / (n1 n2)``. ``I`` and ``T`` equal those of
    ``npdeneqtest`` when both its bandwidth objects hold the same numbers.
    The null allows one bandwidth only: with two different ones the
    smoothing biases do not cancel and the test rejects equal
    distributions.

    References
    ----------
    [@li1996nonparametric], [@li2009nonparametric], [@granger2004dependence]

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> a, b = rng.normal(size=80), rng.normal(1.0, 1.0, size=60)
    >>> r = sp.npdeneq_test(a, b, n_boot=99)
    >>> bool(r.pvalue < 0.05)
    True
    """
    fn = "npdeneq_test"
    check_choice(statistic, ("isd", "entropy"), "statistic", fn)
    n_boot = check_count(n_boot, "n_boot", fn)
    fx = _frame_of(x, data, "x", fn).dropna()
    fy = _frame_of(y, data, "x", fn).dropna()
    if fx.shape[1] != fy.shape[1]:
        raise MethodIncompatibility(
            f"{fn}: x has {fx.shape[1]} variables and y has {fy.shape[1]}.",
            recovery_hint="Both samples need the same variables.",
        )
    if fx.shape[1] > 1 and set(fx.columns) != set(fy.columns):
        raise MethodIncompatibility(
            f"{fn}: the variables differ: {list(fx.columns)} and {list(fy.columns)}.",
            recovery_hint="Give both samples the same column names.",
        )
    if fx.shape[1] == 1:
        fy = fy.set_axis(fx.columns, axis=1)
    n1, n2 = len(fx), len(fy)
    _rows(n1, fn)
    _rows(n2, fn)
    pooled = pd.concat([fx, fy[fx.columns]], ignore_index=True)
    names = [str(c) for c in pooled.columns]
    regs = Regressors(pooled, names, fn, unordered, ordered, kernel=kernel)
    if isinstance(bandwidth, str):
        check_choice(bandwidth, ("rot", "sj"), "bandwidth", fn)
        if bandwidth == "sj" and (regs.q != 1 or regs.c.shape[1]):
            raise MethodIncompatibility(
                f"{fn}: bandwidth='sj' needs one continuous variable.",
                recovery_hint="Use 'rot' or pass numbers.",
            )
        bw = (
            np.array([_scalar_bandwidth("sj", regs.x[:, 0], fn)])
            if bandwidth == "sj"
            else regs.rule()
        )
    else:
        bw = regs.given(bandwidth)
    N = n1 + n2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(N, n_boot)) if n_boot else np.zeros((N, 0), int)
    counts = np.zeros((2, N, n_boot + 1))
    counts[0, :n1, 0] = counts[1, n1:, 0] = 1.0
    for s, part in ((0, idx[:n1]), (1, idx[n1:])):
        for b in range(n_boot):
            counts[s, :, b + 1] = np.bincount(part[:, b], minlength=N)
    info: Dict[str, Any] = {"n_x": n1, "n_y": n2}
    if statistic == "entropy":
        if regs.q != 1 or regs.c.shape[1]:
            raise MethodIncompatibility(
                f"{fn}: statistic='entropy' needs one continuous variable.",
                recovery_hint="Use statistic='isd' for several or categorical ones.",
            )
        t = _entropy_two(regs, bw, counts[0] / n1, counts[1] / n2)
        raw, asy = float(t[0]), float("nan")
    else:
        t, i = _closeness(regs, bw, counts[0], counts[1], n1, n2)
        raw, asy = float(i[0]), _asymptotic(float(t[0]))
    return KernelTestResult(
        test="Test of equality of two distributions",
        method=(
            "Integrated squared difference (Li-Maasoumi-Racine)"
            if statistic == "isd"
            else "Metric entropy (Granger-Maasoumi-Racine)"
        ),
        null_hypothesis="both samples have the same density",
        alternative="the densities differ somewhere",
        statistic=float(t[0]),
        pvalue=upper_pvalue(float(t[0]), t[1:]) if n_boot else asy,
        pvalue_asymptotic=asy,
        raw=raw,
        bandwidth=regs.named(bw),
        n_obs=N,
        n_boot=n_boot,
        boot_statistics=t[1:],
        details=info,
        _keys=(
            ("li1996nonparametric", "li2009nonparametric")
            if statistic == "isd"
            else ("granger2004dependence",)
        ),
    )


def _closeness(
    regs: Regressors,
    bw: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    n1: int,
    n2: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(T, I)`` for each column of multiplicities of the pooled rows."""
    vol = regs.volume(bw)
    K = regs.weights(bw) / vol
    out = []
    for M in (K, K * K):
        d = np.diag(M)
        a = M @ m1
        s11 = np.einsum("nb,nb->b", m1, a) - d @ m1
        s22 = np.einsum("nb,nb->b", m2, M @ m2) - d @ m2
        s12 = np.einsum("nb,nb->b", m2, a)
        out.append((s11, s22, s12))
    p1, p2 = n1 * (n1 - 1.0), n2 * (n2 - 1.0)
    (a11, a22, a12), (v11, v22, v12) = out
    stat = a11 / p1 + a22 / p2 - 2.0 * a12 / (n1 * n2)
    var = 2.0 * (v11 / p1**2 + v22 / p2**2 + 2.0 * v12 / (n1 * n2) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return stat / np.sqrt(var), stat


def _entropy_rule(
    x: np.ndarray, h: float, breaks: Tuple[float, ...]
) -> Tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for ``int (sqrt f - sqrt g)^2`` of two kernel
    densities. A smooth kernel: the trapezoid rule, with a step of at most a
    quarter of the bandwidth. A kernel with bounded support (``breaks``, the
    points where its pieces meet): 12 Gauss-Legendre nodes between the kinks
    of the density, in a variable that removes the square root at the ends of
    the support."""
    lo, hi = float(x.min()) - 8.0 * h, float(x.max()) + 8.0 * h
    if breaks and x.size * len(breaks) <= _ENTROPY_PIECES:
        cuts = np.unique((x[:, None] + h * np.asarray(breaks)).ravel())
        s, w = np.polynomial.legendre.leggauss(12)
        mid, half = 0.5 * (cuts[1:] + cuts[:-1]), 0.5 * (cuts[1:] - cuts[:-1])
        nodes = mid[:, None] + half[:, None] * (1.5 * s - 0.5 * s**3)
        return nodes.ravel(), (half[:, None] * (w * 1.5 * (1.0 - s * s))).ravel()
    m = int(np.clip(np.ceil(4.0 * (hi - lo) / h), _ENTROPY_NODES, 20_000))
    g = np.linspace(lo, hi, 20_000 if breaks else m)
    return g, np.full(g.size, g[1] - g[0])


def _hellinger(f: np.ndarray, g: np.ndarray, step: Any) -> np.ndarray:
    """``0.5 int (sqrt f - sqrt g)^2`` per column, ``step`` the weights of
    the rows."""
    d = np.sqrt(np.maximum(f, 0.0)) - np.sqrt(np.maximum(g, 0.0))
    return np.asarray(0.5 * (np.broadcast_to(step, len(d)) @ (d * d)))


def _entropy_two(
    regs: Regressors, bw: np.ndarray, w1: np.ndarray, w2: np.ndarray
) -> np.ndarray:
    x, ck = regs.x[:, 0], regs.kernel.ck
    g, step = _entropy_rule(x, float(bw[0]), ck.breaks)
    out = np.zeros(w1.shape[1])
    block = max(1, 4_000_000 // x.size)
    for a in range(0, g.size, block):
        at = g[a : a + block, None]
        K = regs.weights(bw, at, np.zeros((len(at), 0), int)) / bw[0]
        out += _hellinger(K @ w1, K @ w2, step[a : a + block])
    return out


# -- parametric density --------------------------------------------------
_FAMILIES = {
    "normal": (stats.norm, None),
    "logistic": (stats.logistic, None),
    "laplace": (stats.laplace, None),
    "lognormal": (stats.lognorm, 0.0),
    "exponential": (stats.expon, 0.0),
    "gamma": (stats.gamma, 0.0),
    "weibull": (stats.weibull_min, 0.0),
}


def npdens_test(
    x: _Values,
    data: Optional[pd.DataFrame] = None,
    dist: str = "normal",
    bandwidth: Any = "rot",
    n_boot: int = 399,
    seed: Optional[int] = 0,
) -> KernelTestResult:
    """Test a parametric family of densities against a kernel density.

    Fan's (1994) [@fan1994testing] test: the integrated squared difference
    between the Gaussian kernel density and the fitted parametric density
    smoothed with the same kernel, without the diagonal terms. Smoothing
    the parametric density removes the kernel bias from the comparison, so
    the statistic is centred at zero under the null.

    Parameters
    ----------
    x : array, Series or column name
        One continuous variable.
    data : DataFrame, optional
        Frame ``x`` refers to.
    dist : str, default "normal"
        Family under the null, with parameters estimated: "normal",
        "logistic", "laplace", "lognormal", "exponential", "gamma" or
        "weibull".
    bandwidth : "rot", "sj" or number, default "rot"
        ``1.06 sd n^(-1/5)``, the Sheather-Jones plug-in or a number.
    n_boot : int, default 399
        Samples from the fitted family; the parameters are estimated again
        in each. 0 reports the normal p-value.
    seed : int, optional
        Seed of the resampling.

    Returns
    -------
    KernelTestResult
        ``statistic`` is ``n h^(1/2) I / s`` with ``s^2 = 2 int Kc^2 int f^2``
        estimated (``Kc`` the kernel convolved with itself);
        ``details["params"]`` holds the estimated parameters.

    Notes
    -----
    With ``fhat`` the kernel density and ``g = K_h * f`` the smoothed
    parametric density, ``I`` is ``int (fhat - g)^2`` without the terms
    ``i = j``: ``sum_{i != j} Kc((x_i - x_j) / h) / (n (n - 1) h)
    + int g^2 - (2 / n) sum_i (K_h * g)(x_i)``, where ``Kc`` is the N(0, 2)
    density and ``K_h * g`` is ``f`` smoothed twice.

    Normal family: mean and standard deviation (divisor ``n - 1``), closed
    form. Others: maximum likelihood with the location fixed at 0 for the
    positive families, and the smoothed density by quadrature.

    R ``GoFKernel::fan.test`` (2.1.3) is not centred under the null: on
    N(0, 1) samples tested against N(0, 1) its statistic averages -2.1 at
    ``n = 100`` and -3.9 at ``n = 400``, so it is not a reference for this
    function.

    References
    ----------
    [@fan1994testing]

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> r = sp.npdens_test(rng.lognormal(size=120), n_boot=99)
    >>> r.reject()
    True
    """
    fn = "npdens_test"
    check_choice(dist, tuple(_FAMILIES), "dist", fn)
    n_boot = check_count(n_boot, "n_boot", fn)
    v, name = _vector(x, data, fn)
    if _FAMILIES[dist][1] is not None and np.any(v <= 0):
        raise MethodIncompatibility(
            f"{fn}: dist={dist!r} needs positive values.",
            recovery_hint="Use dist='normal', 'logistic' or 'laplace'.",
        )
    n, h = v.size, _scalar_bandwidth(bandwidth, v, fn)
    params = _fit_family(v, dist)
    t, raw = _fan_statistic(v, dist, params, h)
    rng = np.random.default_rng(seed)
    boot = np.full(n_boot, np.nan)
    family = _FAMILIES[dist][0]
    for b in range(n_boot):
        vb = np.asarray(family.rvs(*params, size=n, random_state=rng))
        boot[b] = _fan_statistic(vb, dist, _fit_family(vb, dist), h)[0]
    asy = _asymptotic(t)
    return KernelTestResult(
        test=f"Test of a {dist} density",
        method="Integrated squared difference (Fan)",
        null_hypothesis=f"{name} follows the {dist} family",
        alternative="any other density",
        statistic=t,
        pvalue=upper_pvalue(t, boot) if n_boot else asy,
        pvalue_asymptotic=asy,
        raw=raw,
        bandwidth={name: h},
        n_obs=n,
        n_boot=n_boot,
        boot_statistics=boot,
        details={"dist": dist, "params": [float(p) for p in params]},
        _keys=("fan1994testing",),
    )


def _fit_family(v: np.ndarray, dist: str) -> Tuple[float, ...]:
    """Parameters in the order of the ``scipy.stats`` distribution."""
    if dist == "normal":
        return float(v.mean()), float(v.std(ddof=1))
    if dist == "exponential":
        return 0.0, float(v.mean())
    if dist == "lognormal":
        u = np.log(v)
        return float(u.std()), 0.0, float(np.exp(u.mean()))
    if dist == "laplace":
        m = float(np.median(v))
        return m, float(np.abs(v - m).mean())
    family, loc = _FAMILIES[dist]
    out = family.fit(v) if loc is None else family.fit(v, floc=loc)
    return tuple(float(p) for p in out)


def _fan_statistic(
    v: np.ndarray, dist: str, params: Tuple[float, ...], h: float
) -> Tuple[float, float]:
    n = v.size
    # int fhat^2 is a double sum of the kernel convolved with itself, the
    # N(0, 2) density, and int fhat (K_h * f) the mean of f smoothed twice
    d = (v[:, None] - v[None, :]) / h
    K = np.exp(-0.25 * d * d) / np.sqrt(4.0 * np.pi)
    np.fill_diagonal(K, 0.0)
    pairs = n * (n - 1.0) * h
    if dist == "normal":
        s2 = params[1] ** 2 + h * h
        square = 1.0 / (2.0 * np.sqrt(np.pi * s2))
        cross = float(np.mean(stats.norm.pdf(v, params[0], np.sqrt(s2 + h * h))))
    else:
        square = _smoothed_family(v, dist, params, h, "square")
        cross = _smoothed_family(v, dist, params, np.sqrt(2.0) * h, "mean")
    raw = float(K.sum() / pairs + square - 2.0 * cross)
    s = np.sqrt(2.0 * float(np.sum(K * K)) / pairs)
    return float(n * np.sqrt(h) * raw / s), raw


def _smoothed_family(
    v: np.ndarray, dist: str, params: Tuple[float, ...], h: float, what: str
) -> float:
    """``int (K_h * f)^2`` (``what="square"``) or the mean of ``K_h * f`` over
    the sample (``"mean"``), from the distribution function:
    ``(K_h * f)(x) = int F(x + h u) u phi(u) du`` (integration by parts),
    smooth also where the density jumps."""
    cdf = _FAMILIES[dist][0].cdf
    u = np.linspace(-8.0, 8.0, 241)
    w = u * _phi(u) * (u[1] - u[0]) / h

    def f(at: np.ndarray) -> np.ndarray:
        return np.asarray(cdf(at[:, None] + h * u[None, :], *params) @ w)

    if what == "mean":
        return float(f(v).mean())
    lo, hi = _FAMILIES[dist][0].ppf([1e-7, 1.0 - 1e-7], *params)
    lo, hi = float(lo) - 7.0 * h, float(hi) + 7.0 * h
    # a spacing of h / 3 integrates the square of a density smoothed with
    # bandwidth h to rounding
    m = int(np.clip((hi - lo) / h * 3.0, 101, 1201))
    g = np.linspace(lo, hi, m)
    fg = f(g)
    return float(np.sum(fg * fg) * (g[1] - g[0]))


# -- independence --------------------------------------------------------
def npindep_test(
    x: _Values,
    y: _Values,
    data: Optional[pd.DataFrame] = None,
    statistic: str = "isd",
    bandwidth: Any = "rot",
    kernel: str = "gaussian",
    n_boot: int = 399,
    seed: Optional[int] = 0,
    joint_bandwidth: Any = None,
) -> KernelTestResult:
    """Test that two continuous variables (or vectors) are independent.

    Ahmad and Li (1997) [@ahmad1997testing]: the integrated squared
    difference between the joint kernel density and the product of the
    marginal ones. ``statistic="entropy"`` is the metric entropy of the
    same two densities (Granger, Maasoumi and Racine 2004
    [@granger2004dependence]), R ``np::npdeptest``.

    Parameters
    ----------
    x, y : array, Series, DataFrame or column name(s)
        The two variables, paired by row. Each may be a vector.
    data : DataFrame, optional
        Frame the names refer to.
    statistic : {"isd", "entropy"}, default "isd"
        Integrated squared difference, or ``S_rho`` (one variable each).
    bandwidth : "rot", number, sequence or dict, default "rot"
        One bandwidth per variable, ``x`` first. ``"rot"`` is
        ``1.06 sd n^(-1/5)`` (``n^(-1/(4 + q))`` for a vector).
    kernel : str, default "gaussian"
        Kernel of all the variables.
    n_boot : int, default 399
        Random permutations of ``y``. The permutation test has the exact
        level for independent rows. 0 reports the normal p-value.
    seed : int, optional
        Seed of the permutations.
    joint_bandwidth : sequence of two numbers, optional
        Only for ``statistic="entropy"``: bandwidths of ``x`` and ``y`` in
        the joint density, when they differ from those of the marginal
        densities (``bandwidth``). ``np::npdeptest`` chooses the two sets
        separately by likelihood cross-validation.

    Returns
    -------
    KernelTestResult

    Notes
    -----
    ``S_rho`` equals that of ``np::npdeptest`` when ``bandwidth`` holds its
    ``bw.data.x`` and ``bw.data.y`` and ``joint_bandwidth`` its ``bw.joint``.
    By default the joint density uses the marginal bandwidths.

    ``I = mean_{i != j} Kx Ky + mean_{i != j} Kx mean_{i != j} Ky
    - (2 / n) sum_i fx_{-i}(x_i) fy_{-i}(y_i)`` with
    ``T = n (hx hy)^(1/2) I / s``, ``s^2 = 2 mean_{i != j} Kx^2 Ky^2 / (hx hy)``.

    References
    ----------
    [@ahmad1997testing], [@granger2004dependence]

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> a = rng.normal(size=100)
    >>> r = sp.npindep_test(a, a**2 + 0.3 * rng.normal(size=100), n_boot=99)
    >>> r.reject()
    True
    """
    fn = "npindep_test"
    check_choice(statistic, ("isd", "entropy"), "statistic", fn)
    n_boot = check_count(n_boot, "n_boot", fn)
    fx = _frame_of(x, data, "x", fn).reset_index(drop=True)
    fy = _frame_of(y, data, "y", fn).reset_index(drop=True)
    if len(fx) != len(fy):
        raise MethodIncompatibility(
            f"{fn}: x has {len(fx)} rows and y has {len(fy)}.",
            recovery_hint="The two variables must be paired by row.",
        )
    kx, ky = fx.shape[1], fy.shape[1]
    given = [str(c) for c in [*fx.columns, *fy.columns]]
    names = given if len(set(given)) == kx + ky else _distinct(given)
    both = pd.concat([fx, fy], axis=1).set_axis(names, axis=1).dropna()
    n = len(both)
    _rows(n, fn)
    require_finite(both, names, function=fn)
    ra = Regressors(both, names[:kx], fn, kernel=kernel, kinds=["c"] * kx)
    rb = Regressors(both, names[kx:], fn, kernel=kernel, kinds=["c"] * ky)
    if bandwidth is None or isinstance(bandwidth, str):
        check_choice(bandwidth or "rot", ("rot",), "bandwidth", fn)
        ba, bb = ra.rule(), rb.rule()
    elif isinstance(bandwidth, dict):
        ba = ra.given({k: v for k, v in bandwidth.items() if k in names[:kx]})
        bb = rb.given({k: v for k, v in bandwidth.items() if k in names[kx:]})
    else:
        h = np.broadcast_to(np.asarray(bandwidth, dtype=float).reshape(-1), (kx + ky,))
        ba, bb = ra.given(h[:kx]), rb.given(h[kx:])
    rng = np.random.default_rng(seed)
    perms = [np.arange(n)] + [rng.permutation(n) for _ in range(n_boot)]
    if joint_bandwidth is not None and statistic != "entropy":
        raise MethodIncompatibility(
            f"{fn}: joint_bandwidth= applies to statistic='entropy' only.",
            recovery_hint="Drop joint_bandwidth= or use statistic='entropy'.",
        )
    if statistic == "entropy":
        if kx != 1 or ky != 1:
            raise MethodIncompatibility(
                f"{fn}: statistic='entropy' needs one variable on each side.",
                recovery_hint="Use statistic='isd' for vectors.",
            )
        joint = np.array([float(ba[0]), float(bb[0])])
        if joint_bandwidth is not None:
            joint = np.asarray(joint_bandwidth, dtype=float).reshape(-1)
            if joint.size != 2 or not (np.isfinite(joint).all() and np.all(joint > 0)):
                raise MethodIncompatibility(
                    f"{fn}: joint_bandwidth must hold two positive numbers "
                    "(x, then y).",
                    recovery_hint="E.g. joint_bandwidth=[0.3, 0.5].",
                )
        t = _entropy_joint(ra, rb, float(ba[0]), float(bb[0]), perms, joint)
        raw, asy = float(t[0]), float("nan")
    else:
        t, i = _dependence(ra, rb, ba, bb, perms)
        raw, asy = float(i[0]), _asymptotic(float(t[0]))
    return KernelTestResult(
        test="Test of independence",
        method=(
            "Integrated squared difference (Ahmad-Li)"
            if statistic == "isd"
            else "Metric entropy (Granger-Maasoumi-Racine)"
        ),
        null_hypothesis="the joint density is the product of the marginal ones",
        alternative="the variables are dependent",
        statistic=float(t[0]),
        pvalue=upper_pvalue(float(t[0]), t[1:]) if n_boot else asy,
        pvalue_asymptotic=asy,
        raw=raw,
        bandwidth={**ra.named(ba), **rb.named(bb)},
        n_obs=n,
        n_boot=n_boot,
        boot_statistics=t[1:],
        details={
            "resampling": "permutation",
            **(
                {"joint_bandwidth": [float(v) for v in joint]}
                if joint_bandwidth is not None
                else {}
            ),
        },
        _keys=(
            ("ahmad1997testing",) if statistic == "isd" else ("granger2004dependence",)
        ),
    )


def _distinct(names: List[str]) -> List[str]:
    return [f"{v}_{k + 1}" for k, v in enumerate(names)]


def _dependence(
    ra: Regressors,
    rb: Regressors,
    ba: np.ndarray,
    bb: np.ndarray,
    perms: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    n = ra.n
    va, vb = ra.volume(ba), rb.volume(bb)
    A, B = ra.weights(ba) / va, rb.weights(bb) / vb
    np.fill_diagonal(A, 0.0)
    np.fill_diagonal(B, 0.0)
    pairs = n * (n - 1.0)
    fa, fb = A.sum(axis=1) / (n - 1.0), B.sum(axis=1) / (n - 1.0)
    const = (A.sum() / pairs) * (B.sum() / pairs)
    t, raw = np.zeros(len(perms)), np.zeros(len(perms))
    for b, p in enumerate(perms):
        P = A * (B if b == 0 else B[p][:, p])
        i = P.sum() / pairs + const - 2.0 * float(fa @ fb[p]) / n
        s = np.sqrt(2.0 * float(np.sum(P * P)) * va * vb / pairs)
        raw[b] = i
        t[b] = n * np.sqrt(va * vb) * i / s if s > 0 else np.nan
    return t, raw


def _entropy_joint(
    ra: Regressors,
    rb: Regressors,
    ha: float,
    hb: float,
    perms: List[np.ndarray],
    joint_bw: np.ndarray,
) -> np.ndarray:
    """``S_rho`` on a grid for each permutation of ``y``; the joint density
    uses the bandwidths ``joint_bw``, the marginal ones ``ha, hb``. The grid
    has 100 points a side, more when that would leave it coarser than half
    the smallest bandwidth."""
    xa, xb = ra.x[:, 0], rb.x[:, 0]
    ja, jb = float(joint_bw[0]), float(joint_bw[1])
    wa, wb = max(ha, ja), max(hb, jb)

    def grid(x: np.ndarray, wide: float, narrow: float) -> np.ndarray:
        lo, hi = x.min() - 5.0 * wide, x.max() + 5.0 * wide
        nodes = int(np.clip(np.ceil(2.0 * (hi - lo) / narrow) + 1, 100, 400))
        return np.linspace(lo, hi, nodes)

    ga, gb = grid(xa, wa, min(ha, ja)), grid(xb, wb, min(hb, jb))
    ea, eb = np.zeros((len(ga), 0), int), np.zeros((len(gb), 0), int)
    Ka = ra.weights(np.array([ha]), ga[:, None], ea) / ha
    Kb = rb.weights(np.array([hb]), gb[:, None], eb) / hb
    same = ja == ha and jb == hb
    Ja = Ka if same else ra.weights(np.array([ja]), ga[:, None], ea) / ja
    Jb = Kb if same else rb.weights(np.array([jb]), gb[:, None], eb) / jb
    cell = (ga[1] - ga[0]) * (gb[1] - gb[0])
    product = np.sqrt(np.outer(Ka.mean(axis=1), Kb.mean(axis=1)))
    out = np.zeros(len(perms))
    for b, p in enumerate(perms):
        joint = Ja @ Jb[:, p].T / ra.n
        out[b] = 0.5 * cell * float(np.sum((np.sqrt(joint) - product) ** 2))
    return out


# -- symmetry ------------------------------------------------------------
def npsym_test(
    x: _Values,
    data: Optional[pd.DataFrame] = None,
    center: Union[str, float] = "median",
    statistic: str = "isd",
    bandwidth: Any = "rot",
    n_boot: int = 399,
    seed: Optional[int] = 0,
) -> KernelTestResult:
    """Test that a density is symmetric about its centre.

    Ahmad and Li (1997) [@ahmad1997symmetry]: the integrated squared
    difference between the Gaussian kernel density of the data and that of
    the data reflected about the centre. ``statistic="entropy"`` is the
    metric entropy of the same two densities (Maasoumi and Racine 2008
    [@maasoumi2008robust]), R ``np::npsymtest``. That function standardises
    the data and reflects them about their mean: its ``Srho`` is
    ``center="mean"`` here with ``bandwidth`` equal to its ``bw`` times the
    standard deviation (divisor ``n - 1``).

    Parameters
    ----------
    x : array, Series or column name
        One continuous variable.
    data : DataFrame, optional
        Frame ``x`` refers to.
    center : "median", "mean" or number, default "median"
        Centre of symmetry: estimated, or known (0 for a differenced
        series).
    statistic : {"isd", "entropy"}, default "isd"
        Integrated squared difference, or ``S_rho``.
    bandwidth : "rot", "sj" or number, default "rot"
        ``1.06 sd n^(-1/5)``, the Sheather-Jones plug-in (the default of
        ``npsymtest``) or a number.
    n_boot : int, default 399
        Resamples. With a known centre and the default statistic, random
        signs of the deviations (an exact test); otherwise samples from the
        data joined with their reflection, centred again. 0 reports the
        normal p-value.
    seed : int, optional
        Seed of the resampling.

    Returns
    -------
    KernelTestResult
        ``details["center"]`` holds the centre used.

    References
    ----------
    [@ahmad1997symmetry], [@maasoumi2008robust]

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(4)
    >>> sp.npsym_test(rng.exponential(size=100), n_boot=99).reject()
    True
    """
    fn = "npsym_test"
    check_choice(statistic, ("isd", "entropy"), "statistic", fn)
    n_boot = check_count(n_boot, "n_boot", fn)
    v, name = _vector(x, data, fn)
    if isinstance(center, str):
        check_choice(center, ("median", "mean"), "center", fn)
    n, h = v.size, _scalar_bandwidth(bandwidth, v, fn)

    def centred(u: np.ndarray) -> Tuple[np.ndarray, float]:
        if center == "median":
            c = float(np.median(u))
        elif center == "mean":
            c = float(np.mean(u))
        else:
            c = float(center)
        return u - c, c

    e, c0 = centred(v)
    rng = np.random.default_rng(seed)
    known = not isinstance(center, str)
    boot = np.full(n_boot, np.nan)
    if statistic == "isd" and known:
        D = _phi((e[:, None] - e[None, :]) / h) - _phi((e[:, None] + e[None, :]) / h)
        np.fill_diagonal(D, 0.0)
        scale = np.sqrt(h) / ((n - 1.0) * h)
        s = np.sqrt(2.0 * float(np.sum(D * D)) / (n * (n - 1.0) * h))
        raw = float(D.sum() / (n * (n - 1.0) * h))
        t = float(scale * D.sum() / s)
        signs = np.where(rng.random((n, n_boot)) < 0.5, -1.0, 1.0)
        if n_boot:
            boot = scale * np.einsum("nb,nb->b", signs, D @ signs) / s
    else:
        f = _symmetry_isd if statistic == "isd" else _symmetry_entropy
        t, raw = f(e, h)
        both = np.concatenate([e, -e])
        for b in range(n_boot):
            vb = rng.choice(both, size=n, replace=True)
            boot[b] = f(centred(vb)[0] if not known else vb, h)[0]
    asy = _asymptotic(t) if statistic == "isd" else float("nan")
    return KernelTestResult(
        test="Test of symmetry",
        method=(
            "Integrated squared difference (Ahmad-Li)"
            if statistic == "isd"
            else "Metric entropy (Maasoumi-Racine)"
        ),
        null_hypothesis=f"the density of {name} is symmetric about {c0:.5g}",
        alternative="the density is asymmetric",
        statistic=t,
        pvalue=upper_pvalue(t, boot) if n_boot else asy,
        pvalue_asymptotic=asy,
        raw=raw,
        bandwidth={name: h},
        n_obs=n,
        n_boot=n_boot,
        boot_statistics=boot,
        details={
            "center": c0,
            "resampling": "signs" if statistic == "isd" and known else "bootstrap",
        },
        _keys=(
            ("ahmad1997symmetry",) if statistic == "isd" else ("maasoumi2008robust",)
        ),
    )


def _symmetry_isd(e: np.ndarray, h: float) -> Tuple[float, float]:
    n = e.size
    D = _phi((e[:, None] - e[None, :]) / h) - _phi((e[:, None] + e[None, :]) / h)
    np.fill_diagonal(D, 0.0)
    pairs = n * (n - 1.0) * h
    raw = float(D.sum() / pairs)
    s = np.sqrt(2.0 * float(np.sum(D * D)) / pairs)
    return (float(n * np.sqrt(h) * raw / s) if s > 0 else float("nan")), raw


def _symmetry_entropy(e: np.ndarray, h: float) -> Tuple[float, float]:
    top = float(np.abs(e).max()) + 8.0 * h
    m = int(np.clip(np.ceil(8.0 * top / h), _ENTROPY_NODES, 20_000))
    g = np.linspace(-top, top, 2 * (m // 2) + 1)
    f = _phi((g[:, None] - e[None, :]) / h).mean(axis=1) / h
    s = float(_hellinger(f, f[::-1], g[1] - g[0]))
    return s, s
