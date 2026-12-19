"""Write the three panels of the heterogeneous-panel parity fixtures.

    python tests/reference_parity/_fixtures/_generate_panel_het_data.py

The frames are those of ``tests/_book_dec05r2_panel_het_data`` (numpy
``default_rng`` streams, stable across numpy versions), written once with
``%.17g`` so that R ``read.csv``, Stata ``import delimited, asdouble`` and
pandas (``float_precision="round_trip"``) read the same doubles.

* ``panel_het.csv``: 12 units x 15 periods, unit-specific slopes and a common
  factor. ``unb == 1`` marks the rows of the unbalanced sample (units 2, 5, 9
  start in periods 4, 6, 3).
* ``panel_het_rw.csv``: 10 units x 25 periods, a common factor plus unit
  random walks (the CIPS panel).
* ``panel_het_swamy.csv``: 10 units x 30 periods with widely dispersed unit
  slopes (the Swamy random-coefficients panel).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from _book_dec05r2_panel_het_data import (  # noqa: E402
    het_panel,
    het_panel_unbalanced,
    random_walk_panel,
    swamy_panel,
)


def main() -> None:
    het = het_panel()
    unb = het_panel_unbalanced()
    key = set(zip(unb["id"], unb["t"]))
    het["unb"] = [int((i, t) in key) for i, t in zip(het["id"], het["t"])]
    assert het["unb"].sum() == len(unb)
    for name, frame in [
        ("panel_het.csv", het),
        ("panel_het_rw.csv", random_walk_panel()),
        ("panel_het_swamy.csv", swamy_panel()),
    ]:
        frame.to_csv(
            HERE / name, index=False, float_format="%.17g", lineterminator="\n"
        )


if __name__ == "__main__":
    main()
