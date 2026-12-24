"""Shared helpers for ``causal_text``: text embedding, projection and OLS.

All embedders return an ``(n, k)`` numeric array suitable as confounder
features.  No heavy dependencies are imported at top level — torch /
sentence-transformers are pulled in lazily when the user picks an
embedder that requires them.
"""

from __future__ import annotations

import hashlib
import re
from typing import Callable, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import solve_triangular

__all__ = [
    "hash_embed_texts",
    "embed_texts",
    "ols_hc1",
]


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list:
    if not isinstance(text, str):
        return []
    return _TOKEN_RE.findall(text.lower())


def hash_embed_texts(
    texts: Sequence[str],
    *,
    n_components: int = 32,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic hashing-vectoriser embedding.

    Each token is hashed (md5) and bucketed into one of ``n_components``
    dimensions; document vectors are L2-normalised counts in those
    buckets.  Reproducible, dependency-free, and good enough for a
    confounder-projection MVP.

    Parameters
    ----------
    texts : sequence of str
    n_components : int, default 32
        Embedding dimensionality.
    seed : int, default 0
        Salt for the bucket hash; changing the seed changes the
        embedding.  Pinned ``seed=0`` yields the documented default.

    Returns
    -------
    np.ndarray of shape (n_texts, n_components)
    """
    if n_components < 1:
        raise ValueError("n_components must be >= 1")
    n = len(texts)
    out = np.zeros((n, n_components), dtype=np.float64)
    salt = str(int(seed)).encode("utf-8")
    for i, text in enumerate(texts):
        for tok in _tokenize(text):
            h = hashlib.md5(
                salt + tok.encode("utf-8"),
                usedforsecurity=False,
            ).digest()
            bucket = int.from_bytes(h[:4], "little") % n_components
            out[i, bucket] += 1.0
        norm = np.linalg.norm(out[i])
        if norm > 0:
            out[i] /= norm
    return out


def embed_texts(
    texts: Sequence[str],
    *,
    embedder: Union[str, Callable[[Sequence[str]], np.ndarray]] = "hash",
    n_components: int = 32,
    seed: int = 0,
) -> np.ndarray:
    """Dispatch to the named embedder.

    Parameters
    ----------
    texts : sequence of str
    embedder : {'hash', 'sbert'} or callable, default 'hash'
        - ``'hash'``: deterministic dependency-free hashing vectoriser
          (see :func:`hash_embed_texts`).
        - ``'sbert'``: lazy-import ``sentence-transformers`` and use
          ``all-MiniLM-L6-v2`` by default.  Optional dep — install
          with ``pip install statspai[text]``.
        - Callable: ``f(texts) -> np.ndarray`` of shape ``(n, k)``.
    n_components : int, default 32
        Used by 'hash' only; sbert dimensionality is fixed by the model.
    seed : int, default 0

    Returns
    -------
    np.ndarray of shape (n_texts, k)
    """
    if callable(embedder):
        out = embedder(list(texts))
        out = np.asarray(out, dtype=np.float64)
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        if out.shape[0] != len(texts):
            raise ValueError(
                "Custom embedder returned shape "
                f"{out.shape} (expected first dim = {len(texts)})"
            )
        return out
    if embedder == "hash":
        return hash_embed_texts(
            texts,
            n_components=n_components,
            seed=seed,
        )
    if embedder == "sbert":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover (lazy dep)
            raise ImportError(
                "embedder='sbert' requires sentence-transformers. "
                "Install via `pip install sentence-transformers` or "
                "`pip install statspai[text]`."
            ) from exc
        model = SentenceTransformer("all-MiniLM-L6-v2")
        out = np.asarray(model.encode(list(texts)), dtype=np.float64)
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        return out
    raise ValueError(
        f"Unknown embedder={embedder!r}. Use 'hash', 'sbert', or a callable."
    )


def ols_hc1(
    X: np.ndarray,
    y: np.ndarray,
    treat_idx: Sequence[int],
    *,
    not_identified: str,
    recovery_hint: str,
    classical: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Least squares with an HC1 covariance on a possibly deficient design.

    ``classical=True`` returns ``s^2 (X'X)^-1`` instead.

    ``X`` has the intercept in column 0. The other controls are scanned next
    and the columns ``treat_idx`` last, so a redundant control is the one
    left out (its row of the result is zero); a column of interest that the
    controls reproduce raises ``IdentificationFailure(not_identified)``.

    The small-sample factor is ``n / (n - rank)``, as R
    ``sandwich::vcovHC`` computes it after ``lm`` drops aliased columns. The
    solve is a QR of the unit-length columns, so the units of a control do
    not matter. The pseudo-inverse of ``X'X`` used through 1.60.0 cut
    directions relative to the largest eigenvalue: next to a control
    recorded in units of 1e8 the treatment's own direction was lost.

    Returns ``(beta, cov, rank)`` with a row for every column of ``X``.
    """
    from ..core._collinear import independent_columns
    from ..core._vcov import sandwich_vcov

    p = X.shape[1]
    last = [int(j) for j in treat_idx]
    order = [j for j in range(p) if j not in last] + last
    labels = ["_cons"] + [f"x{j}" for j in range(1, p)]
    keep, _ = independent_columns(X, labels, order)
    if not set(last) <= set(keep):
        from ..exceptions import IdentificationFailure

        raise IdentificationFailure(
            not_identified,
            recovery_hint=recovery_hint,
            diagnostics={"rank": len(keep), "n_columns": int(p)},
        )
    Z = X[:, keep]
    length = np.sqrt(np.einsum("ij,ij->j", Z, Z))
    q, r = np.linalg.qr(Z / length)
    r_inv = solve_triangular(r, np.eye(len(keep))) / length[:, None]
    b = r_inv @ (q.T @ y)
    scores = Z * (y - Z @ b)[:, None]
    beta = np.zeros(p)
    beta[keep] = b
    cov = np.zeros((p, p))
    bread = r_inv @ r_inv.T
    if classical:
        e = y - Z @ b
        cov[np.ix_(keep, keep)] = bread * float(e @ e) / (len(y) - len(keep))
    else:
        cov[np.ix_(keep, keep)] = sandwich_vcov(bread, scores, correction="hc1")
    return beta, cov, len(keep)
