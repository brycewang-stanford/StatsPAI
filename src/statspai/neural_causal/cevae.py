"""
Causal Effect Variational Auto-Encoder (CEVAE).

Louizos et al. (2017) "Causal Effect Inference with Deep Latent-Variable
Models" -- a VAE-based estimator that imputes a latent confounder Z
from noisy observed proxies X, then estimates ITE as

    tau(x) = E[Y | do(T=1), Z=z] - E[Y | do(T=0), Z=z]

where expectations are taken over q(Z | X).

This implementation provides a minimal but functional CEVAE with a
Gaussian latent, MLP encoder/decoder, and a treatment head — fine for
educational use and small-to-medium datasets. Scale to production via
``torch.compile`` or pyro ports of the original.

Notes
-----
PyTorch is required (``pip install statspai[neural]``); without it the fit
raises ``ImportError``, as TARNet, CFRNet and DragonNet do. Until October
2026 a numpy fallback ran instead. Its encoder step had a zero gradient, so
it regressed the outcome on a fixed random projection of ``X`` and missed
whatever confounding the projection dropped.

The columns of ``X`` and the outcome are standardised before training and
the effects scaled back, so the result does not depend on their units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._export_path import checks_export_path
from .._result_serialize import ResultProtocolMixin
from ..core._validate import require_binary_treatment
from ..exceptions import ConvergenceFailure
from ..utils._rng import preserve_global_rng


@dataclass
class CEVAEResult(ResultProtocolMixin):
    """Container for CEVAE estimates (ATE, unit-level ITE, loss history).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> # CEVAE requires the `neural` extra (pip install statspai[neural]);
    >>> # the result object is produced by fitting and then inspected:
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(120, 3))
    >>> t = rng.binomial(1, 0.5, size=120)
    >>> y = 2.0 * t + X[:, 0] + rng.normal(scale=0.5, size=120)
    >>> res = sp.cevae(X, t, y, n_epochs=50)  # doctest: +SKIP
    >>> print(res.summary())  # doctest: +SKIP
    >>> res.tidy()  # one-row ATE table  # doctest: +SKIP
    >>> res.effects_frame().head()  # unit-level ITE  # doctest: +SKIP
    """

    ate: float
    ite: np.ndarray
    loss_history: list[float]
    backend: str

    def summary(self) -> str:
        return (
            f"CEVAE (backend={self.backend}) ATE = {self.ate:.4f}\n"
            f"  ITE spread: [{self.ite.min():.3f}, {self.ite.max():.3f}] "
            f"(median {np.median(self.ite):.3f})"
        )

    def tidy(self) -> pd.DataFrame:
        """Return a one-row CEVAE ATE table."""
        return pd.DataFrame(
            [
                {
                    "term": "ATE",
                    "estimate": self.ate,
                    "backend": self.backend,
                    "ite_mean": float(np.mean(self.ite)),
                    "ite_std": float(np.std(self.ite)),
                    "ite_q25": float(np.percentile(self.ite, 25)),
                    "ite_median": float(np.median(self.ite)),
                    "ite_q75": float(np.percentile(self.ite, 75)),
                }
            ]
        )

    def effects_frame(self) -> pd.DataFrame:
        """Return unit-level ITE estimates."""
        return pd.DataFrame({"unit": np.arange(len(self.ite)), "ite": self.ite})

    def training_frame(self) -> pd.DataFrame:
        """Return per-epoch CEVAE loss history."""
        return pd.DataFrame(
            {
                "epoch": np.arange(1, len(self.loss_history) + 1),
                "loss": self.loss_history,
            }
        )

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def to_markdown(  # type: ignore[override]
        self, path: str | None = None, digits: int = 4
    ) -> str:
        parts = [
            "# CEVAE",
            "",
            "## Summary",
            self.tidy().round(digits).to_markdown(index=False),
            "",
            "## Unit-Level Effects",
            self.effects_frame().head(20).round(digits).to_markdown(index=False),
        ]
        training = self.training_frame().round(digits)
        if not training.empty:
            parts.extend(
                ["", "## Training Diagnostics", training.to_markdown(index=False)]
            )
        text = "\n".join(parts) + "\n"
        if path is not None:
            from pathlib import Path

            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_html(self, path: str | None = None, digits: int = 4) -> str:
        html = "\n".join(
            [
                "<html><body>",
                "<h1>CEVAE</h1>",
                "<h2>Summary</h2>",
                self.tidy().round(digits).to_html(index=False),
                "<h2>Unit-Level Effects</h2>",
                self.effects_frame().head(50).round(digits).to_html(index=False),
                "<h2>Training Diagnostics</h2>",
                self.training_frame().round(digits).to_html(index=False),
                "</body></html>",
            ]
        )
        if path is not None:
            from pathlib import Path

            Path(path).write_text(html, encoding="utf-8")
        return html

    @checks_export_path("excel")
    def to_excel(self, path: str, digits: int = 6) -> str:
        with pd.ExcelWriter(path) as writer:
            self.tidy().round(digits).to_excel(
                writer, sheet_name="Summary", index=False
            )
            self.effects_frame().round(digits).to_excel(
                writer, sheet_name="Effects", index=False
            )
            self.training_frame().round(digits).to_excel(
                writer, sheet_name="Training", index=False
            )
        return path

    def plot(
        self,
        type: str = "ite",
        *,
        ax: Any = None,
        figsize: Any = (8, 5),
        bins: int = 30,
    ) -> Any:
        """Plot ITE distribution or training loss."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib required for CEVAE plots. "
                "Install: pip install statspai[plotting]"
            ) from exc
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()
        typ = type.lower()
        if typ in {"ite", "cate", "effects", "distribution"}:
            ax.hist(self.ite, bins=bins, color="#2563EB", alpha=0.72, edgecolor="white")
            ax.axvline(self.ate, color="#111827", linewidth=1.5, label="ATE")
            ax.axvline(0, color="#9CA3AF", linestyle=":", linewidth=1)
            ax.set_xlabel("Estimated individual treatment effect")
            ax.set_ylabel("Count")
            ax.set_title("CEVAE ITE Distribution")
            ax.legend(frameon=False)
        elif typ in {"loss", "training"}:
            frame = self.training_frame()
            ax.plot(frame["epoch"], frame["loss"], color="#2563EB", linewidth=1.6)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title("CEVAE Training Loss")
        else:
            raise ValueError("type must be 'ite' or 'loss'")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        return fig, ax


class CEVAE:
    """Minimal CEVAE (requires PyTorch).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> # CEVAE requires the `neural` extra (pip install statspai[neural]);
    >>> # illustrative object-oriented usage:
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(120, 3))
    >>> t = rng.binomial(1, 0.5, size=120)
    >>> y = 2.0 * t + X[:, 0] + rng.normal(scale=0.5, size=120)
    >>> est = sp.CEVAE(z_dim=4, hidden=32, n_epochs=50, seed=0)
    >>> res = est.fit(X, t, y)  # doctest: +SKIP
    >>> float(res.ate)  # doctest: +SKIP
    """

    def __init__(
        self,
        z_dim: int = 4,
        hidden: int = 32,
        lr: float = 1e-2,
        n_epochs: int = 500,
        seed: int | None = 0,
        n_draws: int = 100,
    ):
        self.z_dim = z_dim
        self.hidden = hidden
        self.lr = lr
        self.n_epochs = n_epochs
        self.seed = seed
        self.n_draws = n_draws
        self._torch_ok = _try_import_torch()

    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray,
    ) -> CEVAEResult:
        if not self._torch_ok:
            raise ImportError(
                "PyTorch is required for CEVAE. "
                "Install: pip install statspai[neural]  or: pip install torch"
            )
        require_binary_treatment(treatment, function="cevae", argument="treatment")
        X = np.asarray(X, dtype=float)
        t = np.asarray(treatment, dtype=float)
        y = np.asarray(outcome, dtype=float)
        return self._fit_torch(X, t, y)

    # --------- Torch path (preferred) ---------
    @preserve_global_rng
    def _fit_torch(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> CEVAEResult:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(self.seed or 0)
        from ..utils._torch_device import resolve_torch_device

        device = resolve_torch_device()

        # The decoder and the weights of the loss terms are built for
        # variables of unit scale. On raw values the answer depends on the
        # units: adding 50 to the outcome used to nearly double the effect.
        x_sd, y_sd = X.std(axis=0), float(y.std())
        X = (X - X.mean(axis=0)) / np.where(x_sd > 0, x_sd, 1.0)
        y_sd = y_sd if y_sd > 0 else 1.0
        y = (y - y.mean()) / y_sd

        Xt = torch.tensor(X, dtype=torch.float32, device=device)
        tt = torch.tensor(t, dtype=torch.float32, device=device).unsqueeze(-1)
        yt = torch.tensor(y, dtype=torch.float32, device=device).unsqueeze(-1)
        d, H, Z = Xt.shape[1], self.hidden, self.z_dim

        def net(a: int, b: int) -> Any:
            return nn.Sequential(nn.Linear(a, H), nn.ELU(), nn.Linear(H, b))

        # Generative side: p(x|z), p(t|z) and one p(y|t, z) per arm, with
        # noise scales that are estimated. Inference side: q(z|x, t, y), and
        # q(t|x), q(y|x, t) to fill in the two a new unit does not have.
        m = nn.ModuleDict(
            {
                "x": net(Z, d),
                "t": net(Z, 1),
                "y0": net(Z, 1),
                "y1": net(Z, 1),
                "z": net(d + 2, 2 * Z),
                "qt": net(d, 1),
                "qy": net(d + 1, 1),
            }
        ).to(device)
        log_sd = nn.ParameterDict(
            {
                "x": nn.Parameter(torch.zeros(d)),
                "y": nn.Parameter(torch.zeros(1)),
                "qy": nn.Parameter(torch.zeros(1)),
            }
        ).to(device)
        opt = torch.optim.Adam([*m.parameters(), *log_sd.parameters()], lr=self.lr)

        def draw_z(x: Any, t_: Any, y_: Any) -> Any:
            mu, logv = m["z"](torch.cat([x, t_, y_], dim=1)).chunk(2, dim=1)
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logv), mu, logv

        def normal(residual: Any, scale: Any) -> Any:
            """Minus the Gaussian log density, without its constant."""
            return (0.5 * (residual * torch.exp(-scale)) ** 2 + scale).sum(dim=1)

        def bernoulli(logit: Any) -> Any:
            return F.binary_cross_entropy_with_logits(logit, tt, reduction="none").sum(
                dim=1
            )

        history = []
        for _ in range(self.n_epochs):
            z, mu, logv = draw_z(Xt, tt, yt)
            y_hat = tt * m["y1"](z) + (1 - tt) * m["y0"](z)
            # minus the evidence lower bound of one unit
            loss = (
                normal(Xt - m["x"](z), log_sd["x"])
                + bernoulli(m["t"](z))
                + normal(yt - y_hat, log_sd["y"])
                - 0.5 * (1 + logv - mu**2 - logv.exp()).sum(dim=1)
            ).mean()
            # and the two auxiliary regressions
            loss = (
                loss
                + (
                    bernoulli(m["qt"](Xt))
                    + normal(yt - m["qy"](torch.cat([Xt, tt], dim=1)), log_sd["qy"])
                ).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(float(loss.item()))
        if not np.isfinite(history).all():
            raise ConvergenceFailure(
                "cevae: the training loss is not finite.",
                recovery_hint="Lower lr (the default is 0.01).",
            )

        # E[y | do(t), x], the latent integrated out over q(z | x)
        with torch.no_grad():
            effect = torch.zeros_like(yt)
            for _ in range(self.n_draws):
                t_ = torch.bernoulli(torch.sigmoid(m["qt"](Xt)))
                y_ = m["qy"](torch.cat([Xt, t_], dim=1))
                y_ = y_ + torch.exp(log_sd["qy"]) * torch.randn_like(yt)
                z, _, _ = draw_z(Xt, t_, y_)
                effect += (m["y1"](z) - m["y0"](z)) / self.n_draws
        ite = effect.squeeze(-1).cpu().numpy().astype(float) * y_sd
        return CEVAEResult(
            ate=float(ite.mean()),
            ite=ite,
            loss_history=history,
            backend="torch",
        )


@accepts_aliases(treat="treatment", y="outcome")
def cevae(
    X: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    **kw: Any,
) -> CEVAEResult:
    """Functional CEVAE wrapper.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> # CEVAE requires the `neural` extra (pip install statspai[neural]);
    >>> # X/treatment/outcome are plain numpy arrays:
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(120, 3))
    >>> t = rng.binomial(1, 0.5, size=120)
    >>> y = 2.0 * t + X[:, 0] + rng.normal(scale=0.5, size=120)
    >>> res = sp.cevae(X, t, y, n_epochs=50, seed=0)  # doctest: +SKIP
    >>> print(res.summary())  # doctest: +SKIP
    """
    return CEVAE(**kw).fit(X, treatment, outcome)


def _try_import_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False
