"""Data for ``test_causal_text_parity.py``.

* ``causal_text_tte.csv``: 220 short documents with an outcome ``y``, a
  binary treatment ``t`` and a covariate ``x``. The columns ``z1..z6`` are
  the hashing embedding ``sp.text_treatment_effect(embedder="hash",
  n_components=6, seed=0)`` builds from ``doc`` (L2-normalised token counts
  in six md5 buckets), written here so that R regresses on the same numbers.
  If the embedding rule changes the test fails, as it should.
* ``causal_text_annot.csv``: 600 rows, 180 of them with a human label, for
  ``sp.llm_annotator_correct``: a binary label (``tl_b`` from the annotator,
  ``th_b`` human, outcome ``y_b``), a continuous score (``sl``, ``sh``,
  ``y_c``), a three-class label (``ml``, ``mh``, ``y_m``) and a covariate
  ``x1`` that predicts all three.

Run from the repository root::

    PYTHONPATH=src python tests/reference_parity/_fixtures/_generate_causal_text_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from statspai.causal_text._common import hash_embed_texts

HERE = Path(__file__).resolve().parent
VOCAB = (
    "price quality refund delay friendly broken fast slow happy angry "
    "warranty shipping support manual battery screen"
).split()


def main() -> None:
    rng = np.random.default_rng(2026122002)

    # ---- text block --------------------------------------------------------
    n = 220
    x = rng.normal(size=n)
    docs, tone = [], np.zeros(n)
    for i in range(n):
        words = rng.choice(VOCAB, size=rng.integers(4, 12))
        docs.append(" ".join(words))
        tone[i] = np.mean(np.isin(words, ["refund", "delay", "broken", "angry"]))
    t = (rng.uniform(size=n) < 0.3 + 0.8 * tone).astype(int)
    y = 1.0 + 0.8 * t - 2.0 * tone + 0.5 * x + rng.normal(scale=0.6, size=n)
    z = hash_embed_texts(docs, n_components=6, seed=0)
    tte = pd.DataFrame({"doc": docs, "y": y, "t": t, "x": x})
    for j in range(6):
        tte[f"z{j + 1}"] = z[:, j]
    tte.to_csv(HERE / "causal_text_tte.csv", index=False, float_format="%.17g")

    # ---- annotation block --------------------------------------------------
    n, n_val = 600, 180
    x1 = rng.normal(size=n)
    human = np.arange(n) < n_val
    # binary
    t_true = (rng.uniform(size=n) < 1 / (1 + np.exp(-1.2 * x1))).astype(int)
    flip = rng.uniform(size=n) < np.where(t_true == 1, 0.25, 0.12)
    tl_b = np.where(flip, 1 - t_true, t_true)
    y_b = 0.5 + 1.5 * t_true + 0.8 * x1 + rng.normal(size=n)
    # continuous
    s_true = 0.6 * x1 + rng.normal(size=n)
    sl = 0.2 + 0.9 * s_true + rng.normal(scale=0.7, size=n)
    y_c = 1.0 + 2.0 * s_true - 0.5 * x1 + rng.normal(size=n)
    # three classes
    m_true = np.digitize(x1 + rng.normal(size=n), [-0.6, 0.6])
    noisy = rng.uniform(size=n) < 0.3
    ml = np.where(noisy, rng.integers(0, 3, size=n), m_true)
    y_m = 1.0 * (m_true == 1) + 2.5 * (m_true == 2) + 0.7 * x1 + rng.normal(size=n)
    annot = pd.DataFrame(
        {
            "x1": x1,
            "y_b": y_b,
            "tl_b": tl_b,
            "th_b": np.where(human, t_true, np.nan),
            "y_c": y_c,
            "sl": sl,
            "sh": np.where(human, s_true, np.nan),
            "y_m": y_m,
            "ml": ml,
            "mh": np.where(human, m_true, np.nan),
        }
    )
    annot.to_csv(
        HERE / "causal_text_annot.csv", index=False, float_format="%.17g", na_rep="NA"
    )


if __name__ == "__main__":
    main()
