"""A copula with given parameters: density, distribution, draws, dependence."""

from __future__ import annotations

from typing import Any, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from . import _archimedean as arch
from . import _elliptical as ell

Family = Literal["gaussian", "t", "clayton", "gumbel", "frank", "joe"]
FAMILIES = ("gaussian", "t", "clayton", "gumbel", "frank", "joe")


def check_family(family: Any, fn: str) -> str:
    if not isinstance(family, str) or family not in FAMILIES:
        raise MethodIncompatibility(
            f"{fn}: family={family!r} is not supported.",
            recovery_hint="Use one of " + ", ".join(map(repr, FAMILIES)) + ".",
            diagnostics={"family": repr(family)},
        )
    return family


def check_theta(family: str, theta: Any, dim: int, fn: str) -> float:
    """``theta`` inside the parameter space of an Archimedean family."""
    t = float(theta)
    ok = {
        "clayton": t > 0.0,
        "gumbel": t >= 1.0,
        "joe": t >= 1.0,
        "frank": t >= 0.0 or dim == 2,
    }[family]
    if not (ok and np.isfinite(t)):
        raise MethodIncompatibility(
            f"{fn}: theta={t:g} is outside the parameter space of the "
            f"{family} copula in {dim} dimensions.",
            recovery_hint="clayton: theta > 0; gumbel and joe: theta >= 1; "
            "frank: any value in two dimensions, theta >= 0 in more.",
        )
    return t


def as_uniforms(u: Any, dim: int, fn: str, closed: bool = False) -> np.ndarray:
    U = np.asarray(u, dtype=float)
    if U.ndim == 1:
        U = U[None, :]
    if U.ndim != 2 or U.shape[1] != dim:
        raise MethodIncompatibility(
            f"{fn}: expected points with {dim} coordinates, got shape {U.shape}.",
            recovery_hint="One row per point, one column per variable.",
        )
    inside = (U >= 0) & (U <= 1) if closed else (U > 0) & (U < 1)
    if not inside.all():
        raise MethodIncompatibility(
            f"{fn}: coordinates must lie "
            + ("in [0, 1]." if closed else "strictly between 0 and 1."),
            recovery_hint="Transform the data first, e.g. "
            "sp.pseudo_observations(data).",
        )
    return U


class CopulaModel:
    """A copula with fixed parameters, as built by :func:`copula`.

    Attributes
    ----------
    family : str
        Name of the family; ``"mixture"`` for a mixture.
    dim : int
        Number of variables.
    theta, corr, dof
        The parameters that apply to the family.
    survival : bool
        Whether this is the survival (180 degrees rotated) version.

    Examples
    --------
    >>> import statspai as sp
    >>> c = sp.copula("gumbel", theta=2.0)
    >>> c.tau()
    0.5
    >>> round(float(c.tail_dependence()["upper"]), 6)
    0.585786
    """

    def __init__(
        self,
        family: str,
        dim: int,
        theta: Optional[float] = None,
        corr: Optional[np.ndarray] = None,
        dof: Optional[float] = None,
        survival: bool = False,
        components: Optional[List["CopulaModel"]] = None,
        weights: Optional[np.ndarray] = None,
    ) -> None:
        self.family = family
        self.dim = int(dim)
        self.theta = theta
        self.corr = corr
        self.dof = dof
        self.survival = bool(survival)
        self.components = components
        self.weights = weights

    def __repr__(self) -> str:
        bits = [f"dim={self.dim}"]
        if self.theta is not None:
            bits.append(f"theta={self.theta:.6g}")
        if self.corr is not None:
            if self.dim == 2:
                bits.append(f"rho={self.corr[0, 1]:.6g}")
            if self.dof is not None:
                bits.append(f"dof={self.dof:.6g}")
        if self.components is not None and self.weights is not None:
            bits += [f"{w:.4g} * {c!r}" for w, c in zip(self.weights, self.components)]
        if self.survival:
            bits.append("survival=True")
        return f"CopulaModel({self.family}, {', '.join(bits)})"

    # -- density and distribution ------------------------------------------

    def logpdf(self, u: Any) -> np.ndarray:
        """Log density at points strictly inside the unit cube."""
        U = as_uniforms(u, self.dim, "CopulaModel.logpdf")
        if self.components is not None and self.weights is not None:
            from scipy.special import logsumexp

            parts = np.column_stack([c.logpdf(U) for c in self.components])
            return np.asarray(logsumexp(parts, axis=1, b=self.weights))
        if self.survival:
            U = 1.0 - U
        if self.corr is not None:
            return ell.logpdf(U, self.corr, np.inf if self.dof is None else self.dof)
        assert self.theta is not None
        return arch.logpdf(self.family, U, self.theta)

    def pdf(self, u: Any) -> np.ndarray:
        """Density at points strictly inside the unit cube."""
        return np.asarray(np.exp(self.logpdf(u)))

    def cdf(self, u: Any, seed: int = 0) -> np.ndarray:
        """Distribution function ``P(U1 <= u1, ..., Ud <= ud)``.

        Closed form for the Archimedean families, numerical integration for
        the Gaussian and t copulas (with random points, ``seed``, for t
        copulas of more than two variables).
        """
        U = as_uniforms(u, self.dim, "CopulaModel.cdf", closed=True)
        if self.components is not None and self.weights is not None:
            return np.asarray(
                sum(w * c.cdf(U, seed) for w, c in zip(self.weights, self.components))
            )
        if not self.survival:
            return self._cdf(U, seed)
        from itertools import product

        total = np.zeros(U.shape[0])
        for mask in product([False, True], repeat=self.dim):
            m = np.array(mask)
            total += (-1.0) ** m.sum() * self._cdf(np.where(m, 1.0 - U, 1.0), seed)
        return total

    def _cdf(self, U: np.ndarray, seed: int) -> np.ndarray:
        if self.corr is not None:
            return ell.cdf(U, self.corr, np.inf if self.dof is None else self.dof, seed)
        assert self.theta is not None
        return arch.cdf(self.family, U, self.theta)

    def rvs(self, n: int, seed: Optional[int] = None) -> np.ndarray:
        """``n`` draws, an ``n x dim`` array of uniforms.

        Parameters
        ----------
        n : int
            Number of draws.
        seed : int, optional
            Seed, or a ``numpy`` Generator.

        Returns
        -------
        numpy.ndarray
        """
        rng = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )
        if self.components is not None and self.weights is not None:
            pick = rng.choice(len(self.components), size=n, p=self.weights)
            out = np.empty((n, self.dim))
            for j, c in enumerate(self.components):
                rows = pick == j
                if rows.any():
                    out[rows] = c.rvs(int(rows.sum()), rng)  # type: ignore[arg-type]
            return out
        if self.corr is not None:
            U = ell.sample(self.corr, np.inf if self.dof is None else self.dof, n, rng)
        else:
            assert self.theta is not None
            U = arch.sample(self.family, self.theta, n, self.dim, rng)
        return 1.0 - U if self.survival else U

    # -- dependence ---------------------------------------------------------

    def tau(self) -> Union[float, np.ndarray]:
        """Kendall's tau: a number, or a matrix when the pairs differ."""
        if self.components is not None:
            raise MethodIncompatibility(
                "CopulaModel.tau: no closed form for a mixture.",
                recovery_hint="Use sp.ktau on simulated draws.",
            )
        if self.corr is not None:
            T = 2.0 / np.pi * np.arcsin(self.corr)
            return float(T[0, 1]) if self.dim == 2 else np.asarray(T)
        assert self.theta is not None
        return float(arch.tau(self.family, self.theta))

    def tail_dependence(self) -> Any:
        """Lower and upper tail-dependence coefficients of a pair (a Series,
        or a dict of matrices when the pairs differ)."""
        if self.components is not None and self.weights is not None:
            parts = [c.tail_dependence() for c in self.components]
            if any(isinstance(p, dict) for p in parts):
                raise MethodIncompatibility(
                    "CopulaModel.tail_dependence: the pairs of this mixture differ.",
                    recovery_hint="Ask each of .components.",
                )
            return sum(w * p for w, p in zip(self.weights, parts))
        if self.corr is not None:
            lam = ell.t_tail(self.corr, np.inf if self.dof is None else self.dof)
            if self.dim > 2:
                np.fill_diagonal(lam, 1.0)
                return {"lower": lam, "upper": lam.copy()}
            lo = up = float(lam[0, 1])
        else:
            assert self.theta is not None
            lo, up = arch.tails(self.family, self.theta)
        if self.survival:
            lo, up = up, lo
        return pd.Series({"lower": lo, "upper": up})


def copula(
    family: Union[Family, Sequence[Family]],
    theta: Any = None,
    *,
    corr: Any = None,
    dof: Optional[float] = None,
    tau: Optional[float] = None,
    dim: int = 2,
    survival: bool = False,
    weights: Any = None,
) -> CopulaModel:
    """A copula with given parameters.

    Parameters
    ----------
    family : str or list of str
        ``"gaussian"``, ``"t"``, ``"clayton"``, ``"gumbel"``, ``"frank"`` or
        ``"joe"``. A list builds a mixture, with one ``theta`` (or ``corr``)
        per component and ``weights``.
    theta : float, optional
        Parameter of an Archimedean copula: Clayton ``theta > 0``, Gumbel
        and Joe ``theta >= 1``, Frank any value (``>= 0`` beyond two
        dimensions). One value for every pair.
    corr : float or array-like, optional
        Correlation (one number for all pairs) or correlation matrix of a
        Gaussian or t copula.
    dof : float, optional
        Degrees of freedom of the t copula.
    tau : float, optional
        Kendall's tau in place of ``theta`` or ``corr``: ``theta = 2 tau / (1
        - tau)`` for Clayton, ``1 / (1 - tau)`` for Gumbel, ``corr = sin(pi
        tau / 2)`` for the elliptical copulas.
    dim : int, default 2
        Number of variables (taken from ``corr`` when that is a matrix).
    survival : bool, default False
        The survival copula, the distribution of ``1 - U``. It swaps the
        tails: a survival Clayton has upper tail dependence.
    weights : array-like, optional
        Mixture weights; rescaled to sum to one.

    Returns
    -------
    CopulaModel
        With ``pdf``, ``logpdf``, ``cdf``, ``rvs``, ``tau`` and
        ``tail_dependence``.

    Notes
    -----
    Parametrisations are those of R ``copula``. Archimedean copulas are
    sampled through their frailty (Marshall and Olkin).

    Examples
    --------
    >>> import statspai as sp
    >>> c = sp.copula("clayton", tau=0.5)
    >>> c.theta
    2.0
    >>> c.cdf([0.2, 0.3]).round(6)
    array([0.168763])
    >>> sp.copula("t", corr=0.5, dof=4).rvs(3, seed=1).shape
    (3, 2)

    References
    ----------
    [@nelsen2006introduction], [@demarta2005copula]
    """
    fn = "copula"
    if not isinstance(family, str):
        return _mixture(family, theta, corr, dof, dim, survival, weights)
    check_family(family, fn)
    if weights is not None:
        raise MethodIncompatibility(
            f"{fn}: weights= applies to a mixture.",
            recovery_hint="Pass a list of families.",
        )
    elliptical = family in ("gaussian", "t")
    if tau is not None:
        if theta is not None or corr is not None:
            raise MethodIncompatibility(
                f"{fn}: tau= replaces theta= and corr=.",
                recovery_hint="Give one of them.",
            )
        t = float(tau)
        if (
            not -1.0 < t < 1.0
            or (t <= 0.0 and family in ("clayton",))
            or (t < 0.0 and family in ("gumbel", "joe"))
        ):
            raise MethodIncompatibility(
                f"{fn}: the {family} copula cannot have Kendall's tau {t:g}.",
                recovery_hint="Use 'frank' or 'gaussian' for negative dependence, "
                "or reverse one variable.",
            )
        if elliptical:
            corr = float(np.sin(np.pi * t / 2.0))
        else:
            theta = arch.theta_from_tau(family, t)
    if elliptical:
        if theta is not None:
            raise MethodIncompatibility(
                f"{fn}: the {family} copula takes corr=, not theta=.",
                recovery_hint="E.g. corr=0.5 or a correlation matrix.",
            )
        if corr is None:
            raise MethodIncompatibility(
                f"{fn}: the {family} copula needs corr= (or tau=).",
                recovery_hint="E.g. corr=0.5 or a correlation matrix.",
            )
        if (family == "t") != (dof is not None) or (dof is not None and not dof > 0):
            raise MethodIncompatibility(
                f"{fn}: dof= (positive) belongs to the t copula and to it alone.",
                recovery_hint="E.g. sp.copula('t', corr=0.5, dof=4).",
            )
        R = (
            ell.exchangeable(float(corr), int(dim))
            if np.ndim(corr) == 0
            else np.array(corr, dtype=float)
        )
        good = (
            R.ndim == 2
            and R.shape[0] == R.shape[1]
            and R.shape[0] >= 2
            and np.allclose(R, R.T, atol=1e-10)
            and np.allclose(np.diag(R), 1.0, atol=1e-8)
        )
        if not good or np.linalg.eigvalsh(R)[0] <= 0:
            raise MethodIncompatibility(
                f"{fn}: corr is not a positive definite correlation matrix.",
                recovery_hint="Unit diagonal, symmetric, positive eigenvalues; a "
                "single number must exceed -1 / (dim - 1).",
            )
        return CopulaModel(
            family,
            R.shape[0],
            corr=R,
            dof=None if dof is None else float(dof),
            survival=survival,
        )
    if theta is None or corr is not None or dof is not None:
        raise MethodIncompatibility(
            f"{fn}: the {family} copula takes theta= (or tau=) only.",
            recovery_hint="E.g. sp.copula('clayton', theta=2).",
        )
    if int(dim) != dim or dim < 2:
        raise MethodIncompatibility(
            f"{fn}: dim={dim} must be an integer of at least 2.",
            recovery_hint="A copula joins two or more variables.",
        )
    return CopulaModel(
        family,
        int(dim),
        theta=check_theta(family, theta, int(dim), fn),
        survival=survival,
    )


def _mixture(
    families: Sequence[Any],
    theta: Any,
    corr: Any,
    dof: Any,
    dim: int,
    survival: bool,
    weights: Any,
) -> CopulaModel:
    fn = "copula"
    m = len(families)
    if m < 2 or weights is None or len(weights) != m:
        raise MethodIncompatibility(
            f"{fn}: a mixture needs at least two families and one weight each.",
            recovery_hint="E.g. copula(['clayton', 'gumbel'], [2, 3], "
            "weights=[0.4, 0.6]).",
        )
    w = np.asarray(weights, dtype=float)
    if not np.all(w >= 0) or not w.sum() > 0:
        raise MethodIncompatibility(
            f"{fn}: mixture weights must be non-negative.",
            recovery_hint="They are rescaled to sum to one.",
        )

    def one(v: Any, j: int) -> Any:
        return None if v is None else v if np.ndim(v) == 0 else v[j]

    parts = []
    for j, fam in enumerate(families):
        elliptical = fam in ("gaussian", "t")
        parts.append(
            copula(
                fam,
                None if elliptical else one(theta, j),
                corr=(
                    (one(corr, j) if corr is not None else one(theta, j))
                    if elliptical
                    else None
                ),
                dof=one(dof, j) if fam == "t" else None,
                dim=dim,
                survival=survival,
            )
        )
    return CopulaModel("mixture", parts[0].dim, components=parts, weights=w / w.sum())


__all__ = ["copula", "CopulaModel"]
