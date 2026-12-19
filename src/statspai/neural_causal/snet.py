"""SNet: shared and private representations ([@curth2021nonparametric]).

TARNet feeds one representation to both outcome heads. SNet splits the
representation by what it is for:

* ``c``: confounders, used by both outcomes and the propensity;
* ``o``: prognostic factors, used by both outcomes;
* ``mu0``, ``mu1``: used by one potential outcome only;
* ``w``: used by the propensity only, such as instruments.

A penalty on the first layers keeps the five from reading the same
covariates. DragonNet, TARNet and two separate regressions are the special
cases in which some of them are empty.

Needs PyTorch (``pip install statspai[neural]``).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core.results import CausalResult
from ..exceptions import ConvergenceFailure, MethodIncompatibility
from ..utils._rng import preserve_global_rng
from .models import (
    _basic_neural_info,
    _bootstrap_ate_se,
    _build_head,
    _build_repr_net,
    _check_torch,
    _checkpoint_modules,
    _inference,
    _mark_no_bootstrap,
    _prepare_data,
    _restore_modules,
    _standardise,
    _train_val_indices,
)

__all__ = ["snet"]

PARTS = ("c", "o", "mu0", "mu1", "w")


def _build(
    x_dim: int,
    shared: Sequence[int],
    private: Sequence[int],
    heads: Sequence[int],
    dropout: float,
) -> Any:
    """The five representations and the three heads, in one module."""
    _, nn = _check_torch()
    net = nn.ModuleDict()
    for part in PARTS:
        widths = shared if part in ("c", "w") else private
        net[f"repr_{part}"], _ = _build_repr_net(x_dim, tuple(widths), dropout)
    net["head_0"] = _build_head(shared[-1] + 2 * private[-1], tuple(heads))
    net["head_1"] = _build_head(shared[-1] + 2 * private[-1], tuple(heads))
    net["head_w"] = _build_head(2 * shared[-1], tuple(heads))
    return net


def _forward(net: Any, x: Any) -> Tuple[Any, Any, Any]:
    """Both outcome regressions and the logit of the propensity."""
    torch, _ = _check_torch()
    r = {part: net[f"repr_{part}"](x) for part in PARTS}
    y0 = net["head_0"](torch.cat([r["c"], r["o"], r["mu0"]], dim=1))
    y1 = net["head_1"](torch.cat([r["c"], r["o"], r["mu1"]], dim=1))
    w = net["head_w"](torch.cat([r["c"], r["w"]], dim=1))
    return y0.reshape(-1), y1.reshape(-1), w.reshape(-1)


def _orthogonality(net: Any) -> Any:
    """How much the five first layers lean on the same inputs: the sum over
    pairs of layers and over inputs of the products of their absolute
    weights on that input."""
    use = [net[f"repr_{part}"][0].weight.abs().sum(dim=0) for part in PARTS]
    return sum((a * b).sum() for a, b in combinations(use, 2))


def _loss(
    net: Any, x: Any, y: Any, d: Any, propensity_weight: float, ortho_weight: float
) -> Tuple[Any, Any]:
    """Penalised objective and, for validation, its unpenalised part."""
    _, nn = _check_torch()
    y0, y1, logit = _forward(net, x)
    fit = ((y - (d * y1 + (1 - d) * y0)) ** 2).mean()
    fit = fit + propensity_weight * nn.functional.binary_cross_entropy_with_logits(
        logit, d
    )
    return fit + ortho_weight * _orthogonality(net), fit


class _Fit:
    """One trained network with the scales it was trained on."""

    def __init__(self, data: pd.DataFrame, opts: Dict[str, Any], seed: int) -> None:
        self.covariates = opts["covariates"]
        Y, D, X, self.n = _prepare_data(data, opts["y"], opts["treat"], self.covariates)
        self.D = D
        Xs, self.x_mean, self.x_sd = _standardise(X)
        Ys, y_mean, y_sd = _standardise(Y.reshape(-1, 1))
        self.y_mean, self.y_sd = float(y_mean[0]), float(y_sd[0])
        self._train(Xs, Ys.ravel(), D, opts, seed)
        self.mu0, self.mu1, self.propensity = self.predict(X)

    @preserve_global_rng
    def _train(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        D: np.ndarray,
        o: Dict[str, Any],
        seed: int,
    ) -> None:
        torch, _ = _check_torch()
        from ..utils._torch_device import resolve_torch_device

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = device = resolve_torch_device()
        self.net = net = _build(
            X.shape[1],
            o["repr_layers"],
            o["private_layers"],
            o["head_layers"],
            o["dropout"],
        ).to(device)
        opt = torch.optim.Adam(
            net.parameters(), lr=o["learning_rate"], weight_decay=o["weight_decay"]
        )
        x, y, d = (
            torch.tensor(a, dtype=torch.float32, device=device) for a in (X, Y, D)
        )
        weights = (o["propensity_weight"], o["ortho_weight"])
        train, held = _train_val_indices(len(X), o["validation_fraction"], seed)
        best, state, wait = float("inf"), None, 0
        self.history: List[Dict[str, Any]] = []
        for epoch in range(o["epochs"]):
            net.train()
            total = 0.0
            order = rng.permutation(train)
            for at in range(0, len(order), o["batch_size"]):
                idx = torch.as_tensor(order[at : at + o["batch_size"]], device=device)
                opt.zero_grad()
                loss, _ = _loss(net, x[idx], y[idx], d[idx], *weights)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(idx)
            row = {
                "epoch": epoch + 1,
                "train_loss": total / len(train),
                "val_loss": None,
            }
            self.history.append(row)
            if not len(held):
                continue
            net.eval()
            with torch.no_grad():
                v = torch.as_tensor(held, device=device)
                val = float(_loss(net, x[v], y[v], d[v], *weights)[1])
            row["val_loss"] = val
            if val + o["min_delta"] < best:
                best = val
                state, wait = _checkpoint_modules(net), 0
            else:
                wait += 1
                if o["early_stopping"] and wait >= o["patience"]:
                    _restore_modules(state or _checkpoint_modules(net), net)
                    break
        net.eval()
        if not np.isfinite(self.history[-1]["train_loss"]):
            raise ConvergenceFailure(
                "snet: the training loss is not finite.",
                recovery_hint="Lower learning_rate.",
            )

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch, _ = _check_torch()
        Xs = (np.asarray(X, dtype=np.float64) - self.x_mean) / self.x_sd
        with torch.no_grad():
            y0, y1, logit = _forward(
                self.net, torch.tensor(Xs, dtype=torch.float32, device=self.device)
            )
        out = [a.cpu().numpy().astype(float) for a in (y0, y1, torch.sigmoid(logit))]
        return (
            out[0] * self.y_sd + self.y_mean,
            out[1] * self.y_sd + self.y_mean,
            out[2],
        )

    def effect(self, X_new: Optional[np.ndarray] = None) -> np.ndarray:
        """Effects at new covariates, or those of the training rows."""
        if X_new is None:
            return np.asarray(self.mu1 - self.mu0)
        mu0, mu1, _ = self.predict(np.atleast_2d(np.asarray(X_new, dtype=np.float64)))
        return np.asarray(mu1 - mu0)


def snet(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    *,
    repr_layers: Sequence[int] = (100, 100),
    private_layers: Sequence[int] = (50, 50),
    head_layers: Sequence[int] = (100,),
    propensity_weight: float = 1.0,
    ortho_weight: float = 0.01,
    epochs: int = 300,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    validation_fraction: float = 0.2,
    early_stopping: bool = True,
    patience: int = 20,
    min_delta: float = 1e-4,
    n_bootstrap: int = 500,
    refit_bootstrap: int = 0,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """
    Heterogeneous treatment effects with SNet.

    One network with separate representations for what drives both
    outcomes, one outcome, the treatment, or all of them. Compared with
    :func:`sp.tarnet` it can keep out of the effect what only predicts the
    treatment, and fit each arm's own part apart from the common one.

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit; rows with a missing value are dropped.
    y : str
        Outcome.
    treat : str
        Treatment, coded 0/1.
    covariates : list of str
        Covariates.
    repr_layers : sequence of int, default (100, 100)
        Hidden layers of the two representations the propensity uses:
        confounders and treatment-only.
    private_layers : sequence of int, default (50, 50)
        Hidden layers of the three others: both outcomes, untreated
        outcome, treated outcome.
    head_layers : sequence of int, default (100,)
        Hidden layers of the three heads.
    propensity_weight : float, default 1.0
        Weight of the propensity's cross-entropy.
    ortho_weight : float, default 0.01
        Weight of the penalty that keeps the representations from using
        the same covariates.
    epochs : int, default 300
        Passes over the data, at most.
    batch_size : int, default 256
        Rows per gradient step.
    learning_rate : float, default 0.001
        Step size of Adam.
    weight_decay : float, default 0.0001
        L2 penalty on all weights.
    dropout : float, default 0.1
        Dropout rate of the representations.
    validation_fraction : float, default 0.2
        Share of the rows held out to decide when to stop.
    early_stopping : bool, default True
        Stop after ``patience`` epochs without progress on the held-out
        rows and go back to the best epoch.
    patience : int, default 20
        See ``early_stopping``.
    min_delta : float, default 0.0001
        Smallest improvement that counts.
    n_bootstrap : int, default 500
        Draws of the plug-in dispersion reported as ``se`` when
        ``refit_bootstrap`` is 0. It holds the network fixed and is not a
        standard error of the average effect.
    refit_bootstrap : int, default 0
        Refits on resampled rows for a standard error that is one; 0 or at
        least 5, and 20 or more is reasonable.
    alpha : float, default 0.05
        One minus the confidence level.
    seed : int, default 42
        Seed of the starting weights, the split and the batches.

    Returns
    -------
    CausalResult
        The average effect; ``.effect(X_new)`` predicts for new rows.
        ``model_info`` holds ``'cate'``, ``'mu0'``, ``'mu1'``,
        ``'propensity'`` and ``'loss_history'``.

    Notes
    -----
    The penalty only discourages the representations from sharing inputs;
    do not read the first-layer weights as a classification of covariates.

    Outcome regression, with the propensity as a side task: nothing
    corrects the average for errors of the outcome heads. For an average
    effect with a valid standard error prefer :func:`sp.dml` or
    :func:`sp.aipw`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(400, 3))
    >>> d = rng.binomial(1, 1 / (1 + np.exp(-X[:, 0])))
    >>> y = X[:, 0] + d * (1 + X[:, 1]) + rng.normal(scale=0.5, size=400)
    >>> df = pd.DataFrame(X, columns=["a", "b", "c"]).assign(d=d, y=y)
    >>> res = sp.snet(df, "y", "d", ["a", "b", "c"])  # doctest: +SKIP
    >>> res.effect(df[["a", "b", "c"]])[:3]  # doctest: +SKIP

    References
    ----------
    [@curth2021nonparametric]
    """
    layers = {
        "repr_layers": repr_layers,
        "private_layers": private_layers,
        "head_layers": head_layers,
    }
    bad = [k for k, v in layers.items() if not len(v) or min(v) < 1]
    if bad:
        raise MethodIncompatibility(
            f"snet: {bad} must hold at least one positive layer width.",
            recovery_hint="Use repr_layers=(100, 100), private_layers=(50, 50).",
        )
    if min(propensity_weight, ortho_weight, weight_decay) < 0 or epochs < 1:
        raise MethodIncompatibility(
            "snet: the penalty weights must be non-negative and epochs at least 1.",
            recovery_hint="Use propensity_weight=1, ortho_weight=0.01.",
        )
    _check_torch()
    opts: Dict[str, Any] = {
        **{k: tuple(int(w) for w in v) for k, v in layers.items()},
        "y": y,
        "treat": treat,
        "covariates": list(covariates),
        "propensity_weight": float(propensity_weight),
        "ortho_weight": float(ortho_weight),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "dropout": float(dropout),
        "validation_fraction": float(validation_fraction),
        "early_stopping": bool(early_stopping),
        "patience": int(patience),
        "min_delta": float(min_delta),
    }

    def run(frame: pd.DataFrame, run_seed: int, draws: int) -> CausalResult:
        fit = _Fit(frame, opts, run_seed)
        cate = fit.effect()
        se = _bootstrap_ate_se(cate, draws, run_seed)
        ate = float(cate.mean())
        pvalue, ci = _inference(ate, se, alpha)
        info = _basic_neural_info(
            architecture="SNet",
            cate=cate,
            mu0=fit.mu0,
            mu1=fit.mu1,
            D=fit.D,
            device=fit.device,
            history=fit.history,
            validation_fraction=opts["validation_fraction"],
            early_stopping=opts["early_stopping"],
            n_epochs_trained=len(fit.history),
        )
        info.update(
            propensity=fit.propensity,
            **{k: v for k, v in opts.items() if k not in ("y", "treat")},
        )
        _mark_no_bootstrap(info, draws)
        out = CausalResult(
            method="SNet (Curth and van der Schaar 2021)",
            estimand="ATE",
            estimate=ate,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=alpha,
            n_obs=fit.n,
            detail=None,
            model_info=info,
        )
        out._effect_fn = fit.effect  # type: ignore[attr-defined]
        return out

    result = run(data, int(seed), int(n_bootstrap))
    if refit_bootstrap:
        from ..core._refit_bootstrap import apply_refit_bootstrap

        apply_refit_bootstrap(
            result,
            data,
            lambda sample, s: run(sample, s, 2),
            n_refits=int(refit_bootstrap),
            random_state=int(seed),
            alpha=alpha,
            label="snet",
        )
    return result
