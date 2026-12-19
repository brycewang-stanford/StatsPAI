"""Data for the ``sp.ps_select`` fixture (Stata ``psestimate``).

The bundled NSW / PSID-1 sample of ``sp.datasets.nsw_lalonde()`` with the
two zero-earnings indicators, written once so that Stata reads the same
bytes.

    python tests/reference_parity/_fixtures/_generate_ps_select_data.py
"""

from __future__ import annotations

import pathlib

import statspai as sp

OUT = pathlib.Path(__file__).parent / "ps_select_data.csv"
COLS = [
    "treat",
    "age",
    "educ",
    "black",
    "hispanic",
    "married",
    "nodegree",
    "re74",
    "re75",
    "u74",
    "u75",
    "re78",
]


def main() -> None:
    df = sp.datasets.nsw_lalonde()
    df["u74"] = (df["re74"] == 0).astype(int)
    df["u75"] = (df["re75"] == 0).astype(int)
    df[COLS].to_csv(OUT, index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
