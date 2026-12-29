"""The constrained fits behind ``sp.profile_ci``.

One likelihood, written as "minus twice the log-likelihood up to a constant"
(the deviance, divided by the dispersion where the family has one), and its
minimum over all coefficients but one. Fisher scoring with step halving; the
negative binomial alternates it with a one-dimensional search for alpha.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.special import gammaln, xlogy

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, MethodIncompatibility

__all__ = ["ProfiledModel", "profiled_model"]

_BINARY = {"Logit": "logit", "Probit": "probit", "Complementary log-log": "cloglog"}


def _nb2_minus_two_ll(
    y: np.ndarray, mu: np.ndarray, w: np.ndarray, alpha: float
) -> float:
    """NB2 ``-2 log L`` without ``log y!``, accurate down to ``alpha = 0``.

    The textbook form subtracts two log-gamma values of size ``1/alpha``,
    which near the Poisson limit leaves noise larger than the changes the
    search for alpha has to see.
    """
    if alpha > 1e-5:
        r = 1.0 / alpha
        rising = gammaln(y + r) - gammaln(r) + y * np.log(alpha)
    else:  # sum of log(1 + alpha k), k < y, in powers of alpha
        m = y - 1.0
        rising = (
            alpha * y * m / 2.0
            - alpha**2 * m * y * (2.0 * y - 1.0) / 12.0
            + alpha**3 * (y * m) ** 2 / 12.0
        )
    tail = (y + 1.0 / alpha) * np.log1p(alpha * mu)
    log_mu = np.log(np.clip(mu, 1e-300, None))
    return float(-2.0 * np.sum(w * (rising + y * log_mu - tail)))


class ProfiledModel:
    """``-2 log L`` of a fitted model, minimised with a coefficient held."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        offset: np.ndarray,
        weights: np.ndarray,
        family: Any,
        link: Any,
        dispersion: float,
        estimate_alpha: bool,
    ) -> None:
        # Columns in units of their largest entry: the normal equations then
        # stay accurate for regressors measured in thousands or thousandths.
        self.scale = np.abs(X).max(axis=0)
        self.scale[self.scale == 0] = 1.0
        self.X = X / self.scale
        self.y, self.offset, self.w = y, offset, weights
        self.family, self.link = family, link
        self.dispersion = dispersion
        self.estimate_alpha = estimate_alpha
        self.is_logit = family.name == "binomial" and link.name == "logit"
        # log-likelihood of the saturated model (0 for a 0/1 outcome)
        self.saturated = xlogy(y, y) + xlogy(1 - y, 1 - y) if self.is_logit else 0.0
        self.best = np.zeros(X.shape[1])
        self.minimum = np.nan
        self._start_alpha = float(getattr(family, "alpha", 0.0))

    # -- the criterion ----------------------------------------------------
    def criterion(self, eta: np.ndarray) -> float:
        if self.is_logit:
            # exact however large the linear predictor
            loss = np.logaddexp(0.0, eta) - self.y * eta + self.saturated
            return 2.0 * float(np.sum(self.w * loss))
        mu = self.link.inverse(eta)
        if self.estimate_alpha:
            # the normalising constant depends on alpha
            return _nb2_minus_two_ll(self.y, mu, self.w, self.family.alpha)
        return float(self.family.deviance(self.y, mu, self.w)) / self.dispersion

    def at(self, beta: np.ndarray) -> float:
        """The criterion at coefficients on the scale of the fit."""
        return self.criterion(self.offset + self.X @ (beta * self.scale))

    # -- minimisation -----------------------------------------------------
    def _score_step(
        self, Z: np.ndarray, gamma: np.ndarray, base: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """The scoring step and how far it expects to lower the criterion."""
        mu = self.link.inverse(base + Z @ gamma)
        d = self.link.deriv(mu)
        W = self.w / (self.family.variance(mu) * d**2)
        W = np.where(np.isfinite(W), W, 0.0)
        if self.family.name == "binomial":
            # fitted exactly: no information, and the link has no digits left
            W = np.where(np.abs(self.y - mu) < 1e-13, 0.0, W)
        WZ = Z * W[:, None]
        right = WZ.T @ (np.where(W > 0, (self.y - mu) * d, 0.0))
        try:
            move = np.linalg.solve(Z.T @ WZ, right)
        except np.linalg.LinAlgError:
            move = _lstsq(Z.T @ WZ, right, rcond=None)[0]
        return np.asarray(move), float(move @ right) / self.dispersion

    def fresh_start(self, Z: np.ndarray, base: np.ndarray) -> Optional[np.ndarray]:
        """Least squares of the link of the smoothed outcome, as IRLS begins."""
        mu = self.family.initialize_mu(self.y)
        eta = self.link.link(mu)
        W = self.w / (self.family.variance(mu) * self.link.deriv(mu) ** 2)
        if not (np.all(np.isfinite(W)) and np.all(np.isfinite(eta))):
            return None
        root = np.sqrt(W)
        gamma = _lstsq(Z * root[:, None], (eta - base) * root, rcond=None)[0]
        return gamma if self.link.valid_eta(base + Z @ gamma) else None

    def _scoring(
        self, Z: np.ndarray, gamma: np.ndarray, base: np.ndarray, tol: float
    ) -> Tuple[np.ndarray, float]:
        value = self.criterion(base + Z @ gamma)
        quiet, promise = 0, 0.0
        for _ in range(500):
            move, promise = self._score_step(Z, gamma, base)
            if not np.all(np.isfinite(move)):
                promise = np.inf
                break
            step, improved = 1.0, False
            for _ in range(40):
                trial = gamma + step * move
                eta = base + Z @ trial
                if self.link.valid_eta(eta):
                    new = self.criterion(eta)
                    if np.isfinite(new) and new <= value + 1e-13 * (abs(value) + 1):
                        improved = True
                        break
                step /= 2.0
            if not improved:
                break
            gain = value - new
            gamma, value = trial, min(new, value)
            # Two quiet steps in a row: Fisher scoring converges linearly
            # under a link that is not canonical.
            quiet = quiet + 1 if gain <= tol * (abs(value) + 1) else 0
            if quiet == 2:
                return gamma, value
        else:
            promise = np.inf
        # The step stalled. At a minimum it promised nothing; anywhere else
        # (fitted values at the edge of the link) the value is not a profile.
        if promise > 1e-7 * (abs(value) + 1):
            raise ConvergenceFailure(
                "profile_ci: the model with one coefficient held did not converge.",
                recovery_hint="Use the Wald intervals of the fit, conf_int().",
            )
        return gamma, value

    def _alpha_step(self, eta: np.ndarray) -> None:
        from scipy.optimize import minimize_scalar

        mu = self.link.inverse(eta)

        def minus_two_ll(log_alpha: float) -> float:
            return _nb2_minus_two_ll(self.y, mu, self.w, float(np.exp(log_alpha)))

        now = float(np.log(max(self.family.alpha, 1e-8)))
        found = minimize_scalar(
            minus_two_ll,
            bounds=(max(now - 4.0, -18.5), min(now + 4.0, 12.0)),
            method="bounded",
            options={"xatol": 1e-9},
        )
        self.family.alpha = float(np.exp(found.x))

    def minimise(
        self, Z: np.ndarray, gamma: np.ndarray, base: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Minimum over ``gamma`` (and alpha) with ``eta = base + Z gamma``."""
        if not self.estimate_alpha:
            if Z.shape[1] == 0:
                return gamma, self.criterion(base)
            return self._scoring(Z, gamma, base, 1e-13)
        value = np.inf
        for _ in range(200):
            if Z.shape[1]:
                gamma, _unused = self._scoring(Z, gamma, base, 1e-12)
            self._alpha_step(base + Z @ gamma)
            new = self.criterion(base + Z @ gamma)
            if value - new <= 1e-12 * (abs(new) + 1):
                return gamma, min(new, value)
            value = new
        raise ConvergenceFailure(
            "profile_ci: the negative binomial fit with one coefficient held "
            "did not converge.",
            recovery_hint="Use the Wald intervals of the fit, conf_int().",
        )

    def fit_all(self, start: np.ndarray) -> np.ndarray:
        """Own minimum over every coefficient, from the reported ones."""
        gamma, self.minimum = self.minimise(self.X, start * self.scale, self.offset)
        self.best = gamma / self.scale
        self._start_alpha = float(getattr(self.family, "alpha", 0.0))
        return self.best

    def path(self, j: int) -> "Path":
        return Path(self, j)


class Path:
    """Constrained minima along one coefficient, each from the nearest one."""

    def __init__(self, model: ProfiledModel, j: int) -> None:
        self.model, self.j = model, j
        self.Z = np.delete(model.X, j, axis=1)
        self.column = model.X[:, j] * model.scale[j]
        start = np.delete(model.best * model.scale, j)
        self.seen: List[Tuple[float, np.ndarray, float]] = [
            (float(model.best[j]), start, model._start_alpha)
        ]

    def excess(self, value: float, depth: int = 0) -> float:
        """Rise of ``-2 log L`` above its minimum with the coefficient at value."""
        model = self.model
        near = min(self.seen, key=lambda s: abs(s[0] - value))
        base = model.offset + self.column * value
        start = near[1]
        if model.estimate_alpha:
            model.family.alpha = near[2]
        if self.Z.shape[1]:
            # Far from the last fit (a separated model above all) the usual
            # IRLS start is the better one.
            fresh = model.fresh_start(self.Z, base)
            if fresh is not None:
                here = model.criterion(base + self.Z @ start)
                there = model.criterion(base + self.Z @ fresh)
                valid = model.link.valid_eta(base + self.Z @ start)
                if there < here or not valid:
                    start = fresh
        if not model.link.valid_eta(base + self.Z @ start):
            # A link with a restricted domain (inverse, identity on counts):
            # walk there in smaller steps.
            if depth >= 25:
                return np.inf
            if not np.isfinite(self.excess((near[0] + value) / 2, depth + 1)):
                return np.inf
            return self.excess(value, depth + 1)
        gamma, criterion = model.minimise(self.Z, start, base)
        self.seen.append((value, gamma, float(getattr(model.family, "alpha", 0.0))))
        return max(criterion - model.minimum, 0.0)


# ---------------------------------------------------------------------------
# From a StatsPAI result
# ---------------------------------------------------------------------------


def _refuse(message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"profile_ci: {message}", recovery_hint=hint)


_WALD = "Use the Wald intervals of the fit, conf_int()."


def _family_and_link(result: Any) -> Tuple[Any, Any, float, bool]:
    """Family, link, dispersion, and whether alpha is estimated."""
    import copy

    from ..regression.glm import (
        LINK_FUNCTIONS,
        Binomial,
        LogLink,
        NegativeBinomial,
        Poisson,
    )

    info = getattr(result, "model_info", None) or {}
    data = getattr(result, "data_info", None) or {}
    kind = str(info.get("model_type", ""))
    if kind in _BINARY:
        return Binomial(), LINK_FUNCTIONS[_BINARY[kind]](), 1.0, False
    if kind == "Poisson":
        return Poisson(), LogLink(), 1.0, False
    if kind.startswith("NegBin"):
        if info.get("dispersion_type") != "NB2":
            raise _refuse(
                "the negative binomial is supported with its NB2 variance "
                "(dispersion='mean').",
                _WALD,
            )
        if info.get("dispersion_at_boundary"):
            return Poisson(), LogLink(), 1.0, False
        alpha = float(info["dispersion"])
        return NegativeBinomial(alpha=alpha), LogLink(), 1.0, True
    if kind == "GLM" and data.get("family_obj") is not None:
        family = copy.copy(data["family_obj"])
        nb = isinstance(family, NegativeBinomial)
        free = nb and not family.fixed
        scale = float(info.get("vcov_scale") or 1.0)
        return family, data["link_obj"], scale, free
    raise _refuse(
        f"no profile likelihood for this model (model_type={kind or None!r}); it "
        "covers sp.logit, sp.probit, sp.cloglog, sp.poisson, sp.nbreg and sp.glm.",
        _WALD,
    )


def _column(result: Any, key: str, n: int) -> Optional[np.ndarray]:
    """The fitted rows of the weight / offset / exposure column."""
    from ._design import model_setting
    from ._me_model import _fitted_frame

    name = model_setting(result, key)
    if name is None:
        return None
    data = getattr(result, "data_info", None) or {}
    if not isinstance(name, str):
        values = np.asarray(name, dtype=float)
        if values.shape == (n,):
            return values
        name = key
    frame = _fitted_frame(result)
    if frame is not None and name in frame.columns:
        column = frame[name]
        index = data.get("sample_index")
        if index is not None and len(index) == n and frame.index.is_unique:
            if index.isin(frame.index).all():
                return np.asarray(column.loc[index], dtype=float)
        if len(column) == n:
            return np.asarray(column, dtype=float)
    raise _refuse(
        f"the {key} column {name!r} of the fit cannot be reached.",
        "Keep the DataFrame the model was fitted on, and fit it there.",
    )


def _grouped_trials(result: Any, n: int) -> Optional[np.ndarray]:
    """The number of trials of a ``cbind(successes, failures)`` outcome."""
    from ..core._call_record import get_call_record
    from ._me_model import _fitted_frame

    formula = str((getattr(result, "model_info", None) or {}).get("formula", ""))
    found = re.match(
        r"""^\s*Q\(["']cbind\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)""", formula
    )
    if found is None:
        return None
    frame = _fitted_frame(result)
    index = (getattr(result, "data_info", None) or {}).get("sample_index")
    columns = found.groups()
    if frame is None or index is None or not all(c in frame.columns for c in columns):
        raise _refuse(
            "the counts of the cbind() outcome cannot be reached.",
            "Fit the share of successes with weights= set to the number of trials.",
        )
    trials = frame[columns[0]] + frame[columns[1]]
    record = get_call_record(result)
    copies = None if record is None else record.kwargs.get("weights")
    if isinstance(copies, str) and copies in frame.columns:
        trials = trials * frame[copies]  # frequency weights on the groups
    if len(index) == n and frame.index.is_unique and index.isin(frame.index).all():
        return np.asarray(trials.loc[index].to_numpy(dtype=float))
    raise _refuse(
        "the counts of the cbind() outcome cannot be matched to the fitted rows.",
        "Give the data a unique index and fit again.",
    )


def _fit_weights(result: Any, n: int) -> Optional[np.ndarray]:
    data = getattr(result, "data_info", None) or {}
    weights = data.get("fit_weights")
    if weights is not None and np.shape(weights) == (n,):
        return np.asarray(weights, dtype=float)
    trials = _grouped_trials(result, n)
    return trials if trials is not None else _column(result, "weights", n)


def profiled_model(result: Any) -> Tuple[ProfiledModel, np.ndarray, List[int]]:
    """The likelihood of ``result``, its coefficients and their columns."""
    info = getattr(result, "model_info", None) or {}
    data = getattr(result, "data_info", None) or {}
    family, link, dispersion, free_alpha = _family_and_link(result)
    robust = str(info.get("robust") or "nonrobust").lower()
    if robust not in ("nonrobust", "oim", "eim", "none") or info.get("cluster"):
        raise _refuse(
            f"the fit has {robust if not info.get('cluster') else 'clustered'} "
            "standard errors. A profile-likelihood interval takes the likelihood "
            "as the model of the data and has no robust version.",
            "Fit with the model-based variance, or use conf_int().",
        )
    if info.get("fixed_effects"):
        raise _refuse("absorbed fixed effects are not supported.", _WALD)
    X, y = data.get("X"), data.get("y")
    if X is None or y is None or np.ndim(X) != 2:
        raise _refuse("the result does not carry its design matrix.", _WALD)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    params = np.asarray(result.params, dtype=float)
    if info.get("irr"):
        params = np.log(params)
    if X.shape != (n, len(params)):
        raise _refuse("the design matrix does not match the coefficients.", _WALD)
    weights = _fit_weights(result, n)
    offset = _column(result, "offset", n)
    exposure = _column(result, "exposure", n)
    total = np.zeros(n) if offset is None else offset
    if exposure is not None:
        total = total + np.log(exposure)
    used = [j for j in range(len(params)) if np.isfinite(params[j])]
    model = ProfiledModel(
        X[:, used],
        y,
        total,
        np.ones(n) if weights is None else weights,
        family,
        link,
        dispersion,
        free_alpha,
    )
    return model, params[used], used
