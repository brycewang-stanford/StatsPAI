"""DECI: one model for the graph and the effects ([@geffner2022deep]).

The data follow an additive-noise model on an unknown graph ``G``,

    x_i = z( sum_j G[j, i] l(x_j, u_j), u_i ) + e_i,    e_i ~ N(0, s_i^2),

with the networks ``z`` and ``l`` shared by all variables, told apart by
their trained embeddings ``u``. A posterior over graphs, one choice per pair
(either direction or no edge), is fitted with the networks by maximising
the evidence lower bound under a prior that charges for edges and, through
an augmented Lagrangian, for cycles. Effects are averages over graphs drawn
from the posterior, each simulated under the two actions.

Needs PyTorch (``pip install statspai[neural]``). The Gaussian-noise
version of the article; its spline-flow noise, missing-data encoder and
conditional effects are not implemented.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from .._result_serialize import ResultProtocolMixin
from ..exceptions import (
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    MissingDependencyError,
)
from ..utils._rng import preserve_global_rng
from ._data import check_gaussian_columns, is_acyclic_matrix, numeric_columns

__all__ = ["deci", "DECIResult"]


def _torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "deci: needs PyTorch.",
            recovery_hint="pip install statspai[neural], or use "
            "sp.notears_mlp, which does not.",
        ) from exc


def _order(G: np.ndarray) -> List[int]:
    """Causal order of an acyclic 0/1 matrix, ``G[i, j]`` for i -> j."""
    left, out = set(range(len(G))), []
    while left:
        ready = [j for j in sorted(left) if not any(G[i, j] for i in left)]
        out += ready
        left -= set(ready)
    return out


class _Model:
    """Edge logits, the two shared networks, embeddings and noise scales."""

    def __init__(self, d: int, hidden: int, device: Any) -> None:
        torch = _torch()
        nn = torch.nn
        self.d = d
        k = max(8, d)
        self.net = nn.ModuleDict(
            {
                "inner": nn.Sequential(
                    nn.Linear(1 + k, hidden),
                    nn.LeakyReLU(),
                    nn.Linear(hidden, hidden),
                    nn.LeakyReLU(),
                    nn.Linear(hidden, hidden),
                ),
                "outer": nn.Sequential(
                    nn.Linear(hidden + k, hidden),
                    nn.LeakyReLU(),
                    nn.Linear(hidden, hidden),
                    nn.LeakyReLU(),
                    nn.Linear(hidden, 1),
                ),
            }
        ).to(device)
        self.u = nn.Parameter(0.1 * torch.randn(d, k, device=device))
        # one choice per pair: i -> j, j -> i or no edge
        self.row, self.col = torch.triu_indices(d, d, offset=1, device=device)
        self.logit = nn.Parameter(torch.zeros(len(self.row), 3, device=device))
        self.log_sd = nn.Parameter(torch.zeros(d, device=device))

    def mean(self, x: Any, G: Any) -> Any:
        """Conditional means of all variables given their parents in G."""
        torch = _torch()
        n, d = x.shape
        u = self.u.expand(n, d, -1)
        sent = self.net["inner"](torch.cat([x[:, :, None], u], dim=2))
        # one graph for all rows, or one per row
        got = torch.einsum("nih,ij->njh" if G.dim() == 2 else "nih,nij->njh", sent, G)
        return self.net["outer"](torch.cat([got, u], dim=2))[:, :, 0]

    def _matrix(self, choice: Any) -> Any:
        """Pairwise choices (graphs, pairs, 3) as matrices over (from, to)."""
        flat = _torch().zeros(
            len(choice), self.d**2, dtype=choice.dtype, device=choice.device
        )
        flat = flat.index_add(1, self.row * self.d + self.col, choice[:, :, 0])
        flat = flat.index_add(1, self.col * self.d + self.row, choice[:, :, 1])
        return flat.reshape(-1, self.d, self.d)

    def edge_probability(self) -> Any:
        return self._matrix(_torch().softmax(self.logit, dim=1)[None])[0]

    def draw_graphs(self, count: int, temperature: float = 0.25) -> Any:
        """0/1 graphs whose gradient is that of their relaxation."""
        return self._matrix(
            _torch().nn.functional.gumbel_softmax(
                self.logit.expand(count, -1, 3), tau=temperature, hard=True, dim=2
            )
        )

    def cyclicity(self, G: Any) -> Any:
        """``tr(exp(G)) - d`` of each graph, zero without cycles."""
        torch = _torch()
        return torch.matrix_exp(G).diagonal(dim1=1, dim2=2).sum(dim=1) - self.d

    def loss(self, x: Any, sparsity: float, rho: float, alpha: float, n: int) -> Any:
        torch = _torch()
        # A graph per row: the choice of an edge is judged on many at once
        G = self.draw_graphs(len(x))
        r = (x - self.mean(x, G)) * torch.exp(-self.log_sd)
        nll = (0.5 * r**2 + self.log_sd).sum(dim=1).mean()
        share = torch.softmax(self.logit, dim=1)
        entropy = -(share * torch.log_softmax(self.logit, dim=1)).sum()
        prior = (sparsity * share[:, :2].sum() - entropy) / n
        h = self.cyclicity(G).mean()
        return nll + prior + alpha * h + 0.5 * rho * h * h

    def h(self, draws: int = 500) -> float:
        """Expected acyclicity penalty under the posterior."""
        with _torch().no_grad():
            return float(self.cyclicity(self.draw_graphs(draws)).mean())


def _train(
    x: Any,
    n: int,
    hidden: int,
    sparsity: float,
    rounds: int,
    steps: int,
    batch_size: int,
    learning_rate: float,
    h_tol: float,
) -> Tuple[_Model, List[float], float]:
    """One run of the augmented Lagrangian: model, objective at the end of
    each round and remaining acyclicity penalty."""
    torch = _torch()
    device = x.device
    model = _Model(x.shape[1], hidden, device)
    weights = [*model.net.parameters(), model.u, model.log_sd]
    # Per observation, like the prior: a penalty of order one at the start
    # would remove edges before the networks know what they carry.
    rho, alpha, h, h_old = 1.0 / n, 0.0, np.inf, np.inf
    history: List[float] = []
    for number in range(rounds + 1):
        # Round 0 trains the networks alone, on graphs drawn at random: an
        # edge can only be judged once the networks can use it.
        pace = 4.0 if number else 0.0
        opt = torch.optim.Adam(
            [
                {"params": weights, "lr": learning_rate},
                {"params": [model.logit], "lr": pace * learning_rate},
            ]
        )
        recent = []
        for _ in range(steps):
            rows = (
                x
                if n <= batch_size
                else x[torch.randint(n, (batch_size,), device=device)]
            )
            loss = model.loss(rows, sparsity, rho, alpha, n)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*weights, model.logit], 5.0)
            opt.step()
            recent.append(float(loss.item()))
        history.append(float(np.mean(recent[-50:])))
        if not np.isfinite(history[-1]):
            raise ConvergenceFailure(
                "deci: the objective is not finite.",
                recovery_hint="Lower learning_rate.",
            )
        if not number:
            continue
        h = model.h()
        if h <= h_tol and number >= 3:
            break
        alpha += rho * h
        if h > 0.65 * h_old:
            rho *= 10.0
        h_old = h
    return model, history, h


@dataclass
class DECIResult(ResultProtocolMixin):
    """Posterior over graphs and the fitted model of :func:`deci`.

    Attributes
    ----------
    edge_probability : pd.DataFrame
        Posterior probability of each edge, row to column.
    adjacency : pd.DataFrame
        Edges with probability above one half.
    variables : list of str
    noise_sd : pd.Series
        Standard deviation of each equation's noise, in data units.
    n_obs : int
    loss_history : list of float
        Objective at the end of each round of the augmented Lagrangian.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.deci(df, ["a", "b", "c"])  # doctest: +SKIP
    >>> res.edge_probability.round(2)  # doctest: +SKIP
    >>> res.average_effect("c", "a", treated=1, control=0)  # doctest: +SKIP
    """

    edge_probability: pd.DataFrame
    adjacency: pd.DataFrame
    variables: List[str]
    noise_sd: pd.Series
    n_obs: int
    loss_history: List[float] = field(default_factory=list, repr=False)
    model_info: Dict[str, Any] = field(default_factory=dict, repr=False)
    _model: Any = field(default=None, repr=False)
    _scale: Tuple[np.ndarray, np.ndarray] = field(
        default=(np.zeros(0), np.ones(0)), repr=False
    )

    @property
    def edges(self) -> List[Tuple[str, str, float]]:
        """Edges of ``adjacency`` with their probability, most likely first."""
        A, P = self.adjacency.to_numpy(), self.edge_probability.to_numpy()
        v = self.variables
        found = [
            (v[i], v[j], float(P[i, j]))
            for i in range(len(v))
            for j in range(len(v))
            if A[i, j]
        ]
        return sorted(found, key=lambda e: -e[2])

    @preserve_global_rng
    def interventional(
        self, do: Dict[str, float], n: int = 1000, n_graphs: int = 20, seed: int = 0
    ) -> pd.DataFrame:
        """``n`` draws under ``do()``, spread over ``n_graphs`` posterior
        graphs. The same ``seed`` uses the same graphs and noise."""
        torch = _torch()
        unknown = [v for v in do if v not in self.variables]
        if unknown:
            raise MethodIncompatibility(
                f"DECIResult: do= names {unknown}, not in the model.",
                recovery_hint=f"The variables are {self.variables}.",
            )
        m, (mu, sd) = self._model, self._scale
        rng = np.random.default_rng(seed)
        P = m.edge_probability().detach().cpu().numpy()
        fixed = {
            self.variables.index(v): (float(x) - mu[self.variables.index(v)])
            / sd[self.variables.index(v)]
            for v, x in do.items()
        }
        noise_sd = np.exp(m.log_sd.detach().cpu().numpy())
        device = m.logit.device
        sizes = np.full(n_graphs, n // n_graphs)
        sizes[: n % n_graphs] += 1
        out = []
        for size in sizes[sizes > 0]:
            for _ in range(1000):
                G = (rng.uniform(size=P.shape) < P).astype(float)
                if is_acyclic_matrix(G):
                    break
            else:
                raise ConvergenceFailure(
                    "DECIResult: the posterior puts nearly all its mass on "
                    "graphs with cycles.",
                    recovery_hint="Fit again with more rounds= or steps=.",
                )
            e = rng.normal(size=(size, m.d)) * noise_sd
            x = torch.zeros((size, m.d), dtype=torch.float32, device=device)
            Gt = torch.as_tensor(G, dtype=torch.float32, device=device)
            with torch.no_grad():
                for j in _order(G):
                    if j in fixed:
                        x[:, j] = fixed[j]
                    else:
                        x[:, j] = m.mean(x, Gt)[:, j] + torch.as_tensor(
                            e[:, j], dtype=torch.float32, device=device
                        )
            out.append(x.cpu().numpy().astype(float) * sd + mu)
        return pd.DataFrame(np.vstack(out), columns=self.variables)

    def average_effect(
        self,
        y: str,
        treat: str,
        *,
        treated: float = 1.0,
        control: float = 0.0,
        n: int = 5000,
        n_graphs: int = 50,
        seed: int = 0,
    ) -> float:
        """Mean of ``y`` under ``do(treat=treated)`` minus that under
        ``do(treat=control)``, over the graphs of the posterior.

        No standard error: the spread over posterior graphs leaves out the
        uncertainty of the networks. ``sp.fit_scm`` on the graph found
        gives one, conditional on that graph.
        """
        if y not in self.variables or y == treat:
            raise MethodIncompatibility(
                f"DECIResult.average_effect: y={y!r} must be another variable "
                "of the model.",
                recovery_hint=f"The variables are {self.variables}.",
            )
        a, b = (
            self.interventional({treat: v}, n, n_graphs, seed)[y].to_numpy()
            for v in (treated, control)
        )
        return float(np.mean(a - b))

    def summary(self) -> str:
        """Printed form."""
        lines = [
            "DECI: posterior over graphs",
            "=" * 48,
            f"n = {self.n_obs}, {len(self.variables)} variables",
            "edges with probability above 0.5:",
        ]
        lines += [f"  {i} -> {j}  ({p:.2f})" for i, j, p in self.edges] or ["  none"]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


@preserve_global_rng
def deci(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    *,
    hidden: int = 32,
    sparsity: float = 5.0,
    rounds: int = 25,
    steps: int = 300,
    batch_size: int = 512,
    learning_rate: float = 0.005,
    h_tol: float = 1e-3,
    n_starts: int = 3,
    seed: int = 0,
) -> DECIResult:
    """
    Learn a graph and its causal effects together (DECI).

    Fits a nonlinear additive-noise model with a posterior over the edge
    between every pair, by variational inference. The result gives edge
    probabilities and simulates interventions, averaging over the graphs
    that remain plausible.

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with a missing value are dropped. The
        columns are standardised for training.
    variables : list of str, optional
        Columns to use. All numeric columns by default.
    hidden : int, default 32
        Units per layer of the two shared networks.
    sparsity : float, default 5.0
        Log prior odds against each edge.
    rounds : int, default 25
        Rounds of the augmented Lagrangian that removes cycles, at most.
        One more at the start trains the networks alone.
    steps : int, default 300
        Gradient steps per round.
    batch_size : int, default 512
        Rows per step.
    learning_rate : float, default 0.005
        Step size of Adam.
    h_tol : float, default 0.001
        Expected acyclicity penalty at which the rounds stop.
    n_starts : int, default 3
        Independent fits; the one with the lowest objective is kept.
    seed : int, default 0
        Seed of the starting values and of the draws.

    Returns
    -------
    DECIResult
        ``.edge_probability``, ``.adjacency``, ``.edges``,
        ``.interventional(do)`` and ``.average_effect(y, treat)``.

    Notes
    -----
    The direction of an edge is identified by the nonlinearity: in a linear
    Gaussian model both directions fit equally well and the posterior may
    settle on either. No common cause may be missing.

    The fit is not convex. ``model_info["objectives"]`` lists the objective
    of every start: if they differ, the best was found once, and more
    starts may find a better one.

    An effect is only as good as the networks where the action puts the
    data. Setting a variable to a value that never occurs with the values
    its causes take asks for extrapolation.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> a = rng.uniform(-2, 2, 800)
    >>> b = np.sin(2 * a) + 0.3 * rng.normal(size=800)
    >>> res = sp.deci(pd.DataFrame({"b": b, "a": a}))  # doctest: +SKIP
    >>> [e[:2] for e in res.edges]  # doctest: +SKIP
    [('a', 'b')]

    References
    ----------
    [@geffner2022deep]
    """
    names = list(variables) if variables is not None else numeric_columns(data)
    check_columns(data, {"variables": names}, function="sp.deci")
    if len(names) < 2:
        raise MethodIncompatibility(
            f"deci: needs at least two numeric columns, got {names}.",
            recovery_hint="Pass variables=[...] with two or more columns.",
        )
    text = [c for c in names if not pd.api.types.is_numeric_dtype(data[c])]
    if text:
        raise MethodIncompatibility(
            f"deci: needs numeric columns; {text} are not.",
            recovery_hint="For categorical data use sp.pc_algorithm("
            "ci_test='chi-square').",
            diagnostics={"non_numeric_columns": text},
        )
    if sparsity < 0 or min(hidden, rounds, steps, batch_size, n_starts) < 1:
        raise MethodIncompatibility(
            "deci: sparsity must be non-negative and hidden, rounds, steps, "
            "batch_size and n_starts at least 1.",
            recovery_hint="Leave them at their defaults.",
        )
    require_finite(data, names, function="sp.deci")
    X = data[names].dropna().to_numpy(dtype=float)
    n, d = X.shape
    if n < 50:
        raise DataInsufficient(
            f"deci: {n} complete rows; at least 50 needed.",
            recovery_hint="Use more rows, or sp.pc_algorithm.",
        )
    check_gaussian_columns(X, names, "deci")
    mu, sd = X.mean(axis=0), X.std(axis=0)

    torch = _torch()
    from ..utils._torch_device import resolve_torch_device

    device = resolve_torch_device()
    x = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    runs = []
    for k in range(int(n_starts)):
        torch.manual_seed(seed + 1000 * k)
        runs.append(
            _train(
                x,
                n,
                int(hidden),
                float(sparsity),
                int(rounds),
                int(steps),
                int(batch_size),
                float(learning_rate),
                float(h_tol),
            )
        )
    objectives = [run[1][-1] for run in runs]
    # acyclic solutions first, then the lowest objective
    model, history, h = runs[
        min(range(len(runs)), key=lambda k: (runs[k][2] > h_tol, objectives[k]))
    ]
    if h > h_tol:
        warnings.warn(
            f"deci: graphs drawn from the posterior still have cycles (expected "
            f"penalty {h:.2g}) after {rounds} rounds; raise rounds= or steps=.",
            ConvergenceWarning,
            stacklevel=3,
        )
    P = model.edge_probability().detach().cpu().numpy().astype(float)
    return DECIResult(
        edge_probability=pd.DataFrame(P, index=names, columns=names),
        adjacency=pd.DataFrame((P > 0.5).astype(int), index=names, columns=names),
        variables=names,
        noise_sd=pd.Series(
            np.exp(model.log_sd.detach().cpu().numpy().astype(float)) * sd, index=names
        ),
        n_obs=n,
        loss_history=history,
        model_info={
            "h_value": float(h),
            "hidden": int(hidden),
            "sparsity": float(sparsity),
            "rounds": len(history),
            "steps": int(steps),
            "seed": int(seed),
            "objectives": objectives,
        },
        _model=model,
        _scale=(mu, sd),
    )
