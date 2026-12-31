"""Effects adjusted for text with a fine-tuned encoder (CausalBERT).

[@veitch2019adapting] learn a representation of each document that keeps
what predicts the treatment and the outcome, and drop the rest: one
encoder, a propensity head and one outcome head per arm on top of it, all
trained together, with the encoder's masked-language-model loss alongside
so that it does not forget the language it was pretrained on.

The encoder is the user's: a PyTorch module (a Hugging Face model, say)
with its tokenizer, or fixed embeddings from anywhere. No model is
downloaded here.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns, require_finite
from ..core._validate import require_binary_treatment
from ..core.results import CausalResult
from ..exceptions import (
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    MissingDependencyError,
)
from ..utils._rng import preserve_global_rng

__all__ = ["causal_bert"]


def _torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise MissingDependencyError(
            "causal_bert: needs PyTorch.",
            recovery_hint="pip install statspai[neural]. Without it, "
            "sp.text_treatment_effect adjusts linearly for an embedding.",
        ) from exc


def _tokens(tokenizer: Callable[..., Any], texts: List[str]) -> Dict[str, np.ndarray]:
    """Token ids, and the attention mask if the tokenizer gives one."""
    out = tokenizer(texts)
    if isinstance(out, Mapping) or hasattr(out, "input_ids"):
        pieces = {
            k: np.asarray(out[k])
            for k in ("input_ids", "attention_mask", "token_type_ids")
            if k in out
        }
    else:
        pieces = {"input_ids": np.asarray(out)}
    ids = pieces.get("input_ids")
    if ids is None or ids.ndim != 2 or ids.shape[0] != len(texts):
        raise MethodIncompatibility(
            "causal_bert: the tokenizer must return one row of token ids per "
            f"document; got shape {None if ids is None else ids.shape} for "
            f"{len(texts)} documents.",
            recovery_hint="Pad to a common length: lambda t: tok(t, padding=True, "
            "truncation=True, return_tensors='np').",
        )
    return {k: v.astype(np.int64) for k, v in pieces.items()}


class _Net:
    """Encoder (or embeddings), shared layer and the three heads."""

    def __init__(
        self, encoder: Any, width: int, n_cov: int, hidden: int, mlm: Optional[Dict]
    ) -> None:
        torch = _torch()
        nn = torch.nn

        def head() -> Any:
            return nn.Sequential(
                nn.Linear(hidden + n_cov, hidden), nn.ELU(), nn.Linear(hidden, 1)
            )

        self.encoder = encoder
        self.parts = nn.ModuleDict(
            {
                "shared": nn.Sequential(nn.Linear(width, hidden), nn.ELU()),
                "y0": head(),
                "y1": head(),
                "g": head(),
            }
        )
        if mlm:
            self.parts["mlm"] = nn.Linear(width, int(mlm["vocab_size"]))

    def encode(self, inputs: Dict[str, Any]) -> Tuple[Any, Any]:
        """Document vectors and, if the encoder gives them, token vectors."""
        if self.encoder is None:
            return inputs["embedding"], None
        if len(inputs) > 1:
            out = self.encoder(**inputs)
        else:
            out = self.encoder(inputs["input_ids"])
        seq = getattr(out, "last_hidden_state", out)
        return (seq[:, 0], seq) if seq.dim() == 3 else (seq, None)

    def heads(self, vec: Any, cov: Any) -> Tuple[Any, Any, Any]:
        h = _torch().cat([self.parts["shared"](vec), cov], dim=1)
        return tuple(  # type: ignore[return-value]
            self.parts[k](h).reshape(-1) for k in ("y0", "y1", "g")
        )

    def modules(self) -> List[Any]:
        return [self.parts] + ([] if self.encoder is None else [self.encoder])


@preserve_global_rng
def _fit_predict(
    inputs: Dict[str, np.ndarray],
    cov: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    train: np.ndarray,
    held: np.ndarray,
    encoder: Any,
    o: Dict[str, Any],
    seed: int,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, Tuple[List[float], List[Dict[str, float]]]
]:
    """Train on ``train``; predict both outcomes and the propensity on
    ``held``."""
    torch = _torch()
    F = torch.nn.functional
    from ..utils._torch_device import resolve_torch_device

    device = resolve_torch_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = None if encoder is None else copy.deepcopy(encoder).to(device)
    data = {
        k: torch.as_tensor(
            v, device=device, dtype=torch.float32 if k == "embedding" else torch.long
        )
        for k, v in inputs.items()
    }
    if enc is None:
        width = data["embedding"].shape[1]
    else:
        enc.eval()
        with torch.no_grad():
            probe = _Net(enc, 1, 0, 1, None).encode({k: v[:2] for k, v in data.items()})
        width = probe[0].shape[1]
        if o["mlm"] and probe[1] is None:
            raise MethodIncompatibility(
                "causal_bert: mlm= needs an encoder that returns one vector per "
                "token, shape (documents, tokens, width).",
                recovery_hint="Drop mlm=, or return the last hidden state.",
            )
    net = _Net(enc, width, cov.shape[1], o["hidden"], o["mlm"])
    for m in net.modules():
        m.to(device)
    groups = [{"params": net.parts.parameters(), "lr": o["learning_rate"]}]
    if enc is not None:
        groups.append(
            {
                "params": [p for p in enc.parameters() if p.requires_grad],
                "lr": o["encoder_learning_rate"],
            }
        )
    opt = torch.optim.AdamW(groups, weight_decay=o["weight_decay"])

    binary = o["binary"]
    centre, scale = (0.0, 1.0) if binary else (y[train].mean(), y[train].std() or 1.0)
    yt = torch.as_tensor((y - centre) / scale, dtype=torch.float32, device=device)
    dt = torch.as_tensor(d, dtype=torch.float32, device=device)
    mu, sd = cov[train].mean(axis=0), cov[train].std(axis=0)
    ct = torch.as_tensor(
        (cov - mu) / np.where(sd > 0, sd, 1.0), dtype=torch.float32, device=device
    )

    def outcome_loss(q: Any, target: Any) -> Any:
        if binary:
            return F.binary_cross_entropy_with_logits(q, target)
        return ((target - q) ** 2).mean()

    def masked_language_loss(batch: Dict[str, Any]) -> Any:
        ids = batch["input_ids"]
        real = ids != int(o["mlm"].get("pad_id", 0))
        real[:, 0] = False  # the document token
        hide = real & (torch.rand(ids.shape, device=device) < 0.15)
        if not bool(hide.any()):
            return torch.zeros((), device=device)
        shown = {**batch, "input_ids": ids.masked_fill(hide, int(o["mlm"]["mask_id"]))}
        _, seq = net.encode(shown)
        return F.cross_entropy(net.parts["mlm"](seq[hide]), ids[hide])

    # The held-out rows decide the epoch, one for the outcome heads and one
    # for the propensity: they overfit at different speeds, and a propensity
    # that does biases the score.
    stop = rng.permutation(train)[: max(2, int(round(o["validation"] * len(train))))]
    fitting = np.setdiff1d(train, stop)
    best = {"outcome": np.inf, "propensity": np.inf}
    state: Dict[str, Any] = {}
    wait = 0

    def predict(rows: np.ndarray) -> List[Any]:
        for m in net.modules():
            m.eval()
        got: List[List[Any]] = [[], [], []]
        with torch.no_grad():
            for at in range(0, len(rows), 256):
                idx = torch.as_tensor(rows[at : at + 256], device=device)
                vec, _ = net.encode({k: v[idx] for k, v in data.items()})
                for k, v in enumerate(net.heads(vec, ct[idx])):
                    got[k].append(v)
        return [torch.cat(v) for v in got]

    history: List[float] = []
    checks: List[Dict[str, float]] = []
    for _ in range(o["epochs"]):
        for m in net.modules():
            m.train()
        total = 0.0
        order = rng.permutation(fitting)
        for at in range(0, len(order), o["batch_size"]):
            idx = torch.as_tensor(order[at : at + o["batch_size"]], device=device)
            batch = {k: v[idx] for k, v in data.items()}
            vec, _ = net.encode(batch)
            q0, q1, g = net.heads(vec, ct[idx])
            q = dt[idx] * q1 + (1 - dt[idx]) * q0
            fit = outcome_loss(q, yt[idx])
            loss = fit + o["propensity_weight"] * F.binary_cross_entropy_with_logits(
                g, dt[idx]
            )
            if o["mlm"]:
                loss = loss + float(o["mlm"].get("weight", 0.1)) * (
                    masked_language_loss(batch)
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        history.append(total / len(fitting))
        q0, q1, g = predict(stop)
        now = {
            "outcome": float(
                outcome_loss(dt[stop] * q1 + (1 - dt[stop]) * q0, yt[stop])
            ),
            "propensity": float(F.binary_cross_entropy_with_logits(g, dt[stop])),
        }
        checks.append(now)
        wait += 1
        for k, v in now.items():
            if v < best[k]:
                best[k], wait = v, 0
                state[k] = [copy.deepcopy(m.state_dict()) for m in net.modules()]
        if wait >= o["patience"]:
            break
    if not np.isfinite(history[-1]) or len(state) < 2:
        raise ConvergenceFailure(
            "causal_bert: the training loss is not finite.",
            recovery_hint="Lower learning_rate and encoder_learning_rate.",
        )

    def at_best(k: str) -> List[np.ndarray]:
        for m, saved in zip(net.modules(), state[k]):  # noqa: B905
            m.load_state_dict(saved)
        q0, q1, g = predict(held)
        if binary:
            q0, q1 = torch.sigmoid(q0), torch.sigmoid(q1)
        return [v.cpu().numpy().astype(float) for v in (q0, q1, torch.sigmoid(g))]

    q0, q1, _ = at_best("outcome")
    e = at_best("propensity")[2]
    return q0 * scale + centre, q1 * scale + centre, e, (history, checks)


def causal_bert(
    data: pd.DataFrame,
    y: str,
    treat: str,
    text: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    *,
    embeddings: Optional[Union[np.ndarray, Sequence[str], Callable]] = None,
    encoder: Any = None,
    tokenizer: Optional[Callable[..., Any]] = None,
    mlm: Optional[Dict[str, Any]] = None,
    estimand: Literal["ATE", "ATT"] = "ATE",
    n_folds: int = 5,
    hidden: int = 32,
    propensity_weight: float = 1.0,
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    encoder_learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    validation_fraction: float = 0.2,
    patience: int = 5,
    trim: float = 0.01,
    alpha: float = 0.05,
    seed: int = 0,
) -> CausalResult:
    """
    Average treatment effect with confounding carried by text (CausalBERT).

    Trains one network per fold: a document encoder under a propensity head
    and one outcome head per arm, all jointly, so that the representation
    keeps the part of the text that matters for confounding. The held-out
    predictions go into the augmented inverse-probability score.

    Parameters
    ----------
    data : pd.DataFrame
        One row per document.
    y : str
        Outcome. With values 0 and 1 only, the outcome heads are logistic.
    treat : str
        Treatment, coded 0/1.
    text : str, optional
        Column with the documents. Needed unless ``embeddings`` is an array
        or a list of columns.
    covariates : list of str, optional
        Numeric covariates given to the three heads beside the document.
    embeddings : array, list of str or callable, optional
        Fixed document vectors: an array with one row per row of ``data``,
        the names of the columns that hold them, or a function from a list
        of texts to such an array. A layer on top of them is trained. Give
        this or ``encoder``.
    encoder : torch.nn.Module, optional
        Document encoder, fine-tuned within each fold from a copy of the
        weights given. Called as ``encoder(ids)``, or with the keywords
        ``input_ids`` and ``attention_mask`` if the tokenizer returns a
        mask, as Hugging Face models are. It returns one vector per
        document, or one per token, of which the first stands for the
        document.
    tokenizer : callable, optional
        From a list of texts to padded token ids: an array, or a mapping
        with ``'input_ids'``. Required with ``encoder``.
    mlm : dict, optional
        Adds the masked-language-model loss of the article: ``'mask_id'``
        and ``'vocab_size'``, and optionally ``'pad_id'`` (0) and
        ``'weight'`` (0.1). Needs an encoder that returns token vectors.
    estimand : {'ATE', 'ATT'}, default 'ATE'
        Average effect on everybody or on the treated.
    n_folds : int, default 5
        Folds of the cross-fitting; each trains a network.
    hidden : int, default 32
        Width of the shared layer and of the heads.
    propensity_weight : float, default 1.0
        Weight of the propensity's cross-entropy in the loss.
    epochs : int, default 30
        Passes over the data, at most; 2 to 5 are usual with a pretrained encoder.
    batch_size : int, default 64
        Documents per gradient step.
    learning_rate : float, default 0.001
        Step size for the heads.
    encoder_learning_rate : float, default 2e-05
        Step size for the encoder.
    weight_decay : float, default 0.01
        Weight decay of AdamW.
    validation_fraction : float, default 0.2
        Share of each training fold held out to choose the epoch, one for
        the outcome heads and one for the propensity.
    patience : int, default 5
        Epochs without progress of either before training stops.
    trim : float, default 0.01
        Propensities are kept within ``[trim, 1 - trim]``.
    alpha : float, default 0.05
        One minus the confidence level.
    seed : int, default 0
        Seed of folds, starting weights and batches.

    Returns
    -------
    CausalResult
        Standard error from the influence function. ``model_info`` holds
        the held-out ``'propensity'``, ``'mu0'``, ``'mu1'``,
        ``'plugin'`` (the mean difference of the outcome heads),
        ``'n_trimmed'``, and by fold ``'loss_history'`` and
        ``'validation_history'``, the held-out losses of every epoch.

    Notes
    -----
    Identified if the text (with the covariates) carries all the
    confounding, and no document settles its own treatment: text written
    after the treatment, or that names it, breaks overlap. Look at
    ``model_info['propensity']``.

    Documents the network has not learned to read leave confounding behind,
    and the standard error does not know. In simulations with twenty word
    counts as embeddings, a confounder that is a steep nonlinear function
    of them and a raw bias of 0.96, the defaults left a bias of 0.06 at
    1,000 documents (standard error 0.047, 95% interval coverage 0.72 in 60
    draws) and still 0.06 at 4,000 (standard error 0.023, coverage 0.25 in
    16 draws): the learning error of the heads shrinks more slowly than
    the standard error. With either true nuisance function in the score
    the bias was below 0.01, so the score itself is right. Read the
    interval as a lower bound on the uncertainty, and
    check that the estimate is stable in ``epochs``, ``hidden`` and
    ``seed``.

    The article reports plug-in and doubly robust versions with sample
    splitting; this is the doubly robust one.

    Examples
    --------
    >>> import statspai as sp
    >>> # fixed embeddings from any model
    >>> sp.causal_bert(
    ...     df, "sales", "has_photo", "review", embeddings=embed
    ... )  # doctest: +SKIP
    >>> # a Hugging Face encoder, fine-tuned
    >>> from transformers import AutoModel, AutoTokenizer  # doctest: +SKIP
    >>> tok = AutoTokenizer.from_pretrained(name)  # doctest: +SKIP
    >>> sp.causal_bert(
    ...     df, "sales", "has_photo", "review",
    ...     encoder=AutoModel.from_pretrained(name),
    ...     tokenizer=lambda t: tok(
    ...         t, padding=True, truncation=True, return_tensors="np"
    ...     ),
    ...     mlm={"mask_id": tok.mask_token_id, "vocab_size": tok.vocab_size},
    ...     epochs=3,
    ... )  # doctest: +SKIP

    References
    ----------
    [@veitch2019adapting]
    """
    if (embeddings is None) == (encoder is None):
        raise MethodIncompatibility(
            "causal_bert: give either embeddings= or encoder=.",
            recovery_hint="embeddings= for fixed vectors, encoder= with "
            "tokenizer= to fine-tune a model.",
        )
    if encoder is not None and (tokenizer is None or text is None):
        raise MethodIncompatibility(
            "causal_bert: encoder= needs text= and tokenizer=.",
            recovery_hint="tokenizer maps a list of texts to padded token ids.",
        )
    if estimand not in ("ATE", "ATT"):
        raise MethodIncompatibility(
            f"causal_bert: estimand={estimand!r} is not 'ATE' or 'ATT'.",
            recovery_hint="Use estimand='ATE' or 'ATT'.",
        )
    if mlm is not None and (
        encoder is None or not {"mask_id", "vocab_size"} <= set(mlm)
    ):
        raise MethodIncompatibility(
            "causal_bert: mlm= needs encoder= and the keys 'mask_id' and "
            "'vocab_size'.",
            recovery_hint="mlm={'mask_id': ..., 'vocab_size': ...}.",
        )
    if not (0 <= trim < 0.5 and int(n_folds) >= 2 and 0 < validation_fraction < 1):
        raise MethodIncompatibility(
            "causal_bert: trim must lie in [0, 0.5), validation_fraction in "
            "(0, 1) and n_folds be at least 2.",
            recovery_hint="Use trim=0.01, validation_fraction=0.2, n_folds=5.",
        )
    cov_names = list(covariates or [])
    if isinstance(embeddings, np.ndarray) or embeddings is None or callable(embeddings):
        vector_cols: List[str] = []
    else:
        vector_cols = list(embeddings)
    if callable(embeddings) and text is None:
        raise MethodIncompatibility(
            "causal_bert: a function as embeddings= needs text=.",
            recovery_hint="Name the column with the documents.",
        )
    used = [y, treat, *cov_names, *vector_cols, *([text] if text else [])]
    check_columns(data, {"columns": used}, function="sp.causal_bert")
    require_finite(data, [y, *cov_names, *vector_cols], function="sp.causal_bert")
    if isinstance(embeddings, np.ndarray) and (
        embeddings.ndim != 2 or len(embeddings) != len(data)
    ):
        raise MethodIncompatibility(
            f"causal_bert: embeddings has shape {embeddings.shape} for "
            f"{len(data)} rows of data.",
            recovery_hint="One row per document, in the order of data.",
        )
    keep = data[used].notna().all(axis=1).to_numpy()
    frame = data.loc[keep]
    require_binary_treatment(frame[treat], function="causal_bert")
    d = frame[treat].to_numpy(dtype=float)
    out = frame[y].to_numpy(dtype=float)
    n = len(frame)
    if min(d.sum(), (1 - d).sum()) < 2 * int(n_folds):
        raise DataInsufficient(
            f"causal_bert: {int(d.sum())} treated and {int((1 - d).sum())} "
            f"untreated documents for {n_folds} folds.",
            recovery_hint="Use more documents or fewer folds.",
        )
    _torch()
    if encoder is not None:
        assert tokenizer is not None
        inputs = _tokens(tokenizer, frame[text].astype(str).tolist())
    else:
        if isinstance(embeddings, np.ndarray):
            vectors = embeddings[keep]
        elif callable(embeddings):
            vectors = np.asarray(embeddings(frame[text].astype(str).tolist()))
        else:
            vectors = frame[vector_cols].to_numpy()
        vectors = np.asarray(vectors, dtype=float)
        if vectors.ndim != 2 or len(vectors) != n or not np.isfinite(vectors).all():
            raise MethodIncompatibility(
                f"causal_bert: the embeddings have shape {vectors.shape} or hold "
                f"missing values; expected ({n}, k) finite numbers.",
                recovery_hint="Return one row per document.",
            )
        sd = vectors.std(axis=0)
        inputs = {"embedding": (vectors - vectors.mean(0)) / np.where(sd > 0, sd, 1.0)}

    options = {
        "mlm": dict(mlm) if mlm else None,
        "hidden": int(hidden),
        "propensity_weight": float(propensity_weight),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "encoder_learning_rate": float(encoder_learning_rate),
        "weight_decay": float(weight_decay),
        "validation": float(validation_fraction),
        "patience": int(patience),
        "binary": bool(np.isin(out, (0.0, 1.0)).all()),
    }
    rng = np.random.default_rng(seed)
    fold = np.empty(n, dtype=int)
    for arm in (0.0, 1.0):
        rows = rng.permutation(np.flatnonzero(d == arm))
        fold[rows] = np.arange(len(rows)) % int(n_folds)
    e: np.ndarray
    mu0, mu1, e = np.empty(n), np.empty(n), np.empty(n)
    history, checks, cut = [], [], []
    cov = frame[cov_names].to_numpy(dtype=float).reshape(n, len(cov_names))
    for k in range(int(n_folds)):
        held = np.flatnonzero(fold == k)
        mu0[held], mu1[held], e[held], h = _fit_predict(
            inputs,
            cov,
            out,
            d,
            np.flatnonzero(fold != k),
            held,
            encoder,
            options,
            int(seed) + k,
        )
        history.append(h[0])
        checks.append(h[1])
        # still improving when the epochs ran out: the last check is the best
        # by more than 1 per cent
        past = [c["outcome"] for c in h[1]]
        if len(past) == int(epochs) and (
            len(past) == 1 or past[-1] < 0.99 * min(past[:-1])
        ):
            cut.append(k)
    if cut:
        warnings.warn(
            f"causal_bert: in {len(cut)} of {int(n_folds)} folds the held-out "
            f"outcome loss was still falling after {int(epochs)} epochs. An "
            "undertrained network leaves confounding in the estimate; raise "
            "epochs= and see whether the estimate moves.",
            ConvergenceWarning,
            stacklevel=2,
        )
    raw = e.copy()
    e = np.clip(e, trim, 1 - trim)
    if estimand == "ATE":
        psi = mu1 - mu0 + d * (out - mu1) / e - (1 - d) * (out - mu0) / (1 - e)
        estimate = float(psi.mean())
        influence = psi - estimate
        plugin = float(np.mean(mu1 - mu0))
    else:
        share = d.mean()
        psi = (d - (1 - d) * e / (1 - e)) * (out - mu0) / share
        estimate = float(psi.mean())
        influence = psi - d / share * estimate
        plugin = float(np.mean((mu1 - mu0)[d == 1]))
    se = float(np.std(influence, ddof=1) / np.sqrt(n))
    z = float(stats.norm.ppf(1 - alpha / 2))
    return CausalResult(
        method="CausalBERT (Veitch, Sridhar and Blei)",
        estimand=estimand,
        estimate=estimate,
        se=se,
        pvalue=float(2 * stats.norm.sf(abs(estimate / se))) if se > 0 else np.nan,
        ci=(estimate - z * se, estimate + z * se),
        alpha=alpha,
        n_obs=n,
        model_info={
            "outcome": y,
            "treat": treat,
            "representation": (
                "fixed embeddings" if encoder is None else type(encoder).__name__
            ),
            "mu0": mu0,
            "mu1": mu1,
            "propensity": raw,
            "plugin": plugin,
            "n_trimmed": int(np.sum(raw != e)),
            "n_dropped": int(len(data) - n),
            "n_folds": int(n_folds),
            "loss_history": history,
            "validation_history": checks,
            "se_method": "influence function, cross-fitted",
            **options,
        },
    )
