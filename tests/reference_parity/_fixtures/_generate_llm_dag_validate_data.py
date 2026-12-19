"""Data for ``test_llm_dag_validate_parity.py``.

``llm_dag_validate_data.csv``: 300 draws of a six-variable linear system.
``x6`` is independent noise and ``x5`` does not depend on ``x3`` given
``x4``, so the declared edges ``x1 -> x6`` and ``x3 -> x5`` are false;
``x1 -> x4`` and ``x2 -> x5`` are weak. The declared graph is in
``llm_dag_validate_edges.csv`` (one ``parent,child`` row per edge), read by
both sides.

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_llm_dag_validate_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EDGES = [
    ("x1", "x3"),
    ("x2", "x3"),
    ("x3", "x4"),
    ("x1", "x4"),
    ("x2", "x5"),
    ("x4", "x5"),
    ("x3", "x5"),
    ("x1", "x6"),
]


def main() -> None:
    rng = np.random.default_rng(2026122003)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = 0.8 * x1 - 0.5 * x2 + rng.normal(size=n)
    x4 = 0.6 * x3 + 0.15 * x1 + rng.normal(size=n)
    x5 = 0.08 * x2 + 0.7 * x4 + rng.normal(size=n)
    x6 = rng.normal(size=n)
    pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "x6": x6}).to_csv(
        HERE / "llm_dag_validate_data.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(EDGES, columns=["parent", "child"]).to_csv(
        HERE / "llm_dag_validate_edges.csv", index=False
    )


if __name__ == "__main__":
    main()
