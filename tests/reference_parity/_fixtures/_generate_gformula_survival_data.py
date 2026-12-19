"""Data for the ``sp.gformula_survival`` fixture (Stata 18).

The columns of the bundled NHEFS data (``sp.datasets.nhefs()``) that
Programs 17.2-17.4 of Hernan and Robins, *What If*, use, written once so
that Stata reads the same bytes.

    python tests/reference_parity/_fixtures/_generate_gformula_survival_data.py
"""

from __future__ import annotations

import pathlib

import statspai as sp

OUT = pathlib.Path(__file__).parent / "gformula_survival_data.csv"
COLS = [
    "seqn",
    "qsmk",
    "death",
    "yrdth",
    "modth",
    "sex",
    "race",
    "age",
    "education",
    "smokeintensity",
    "smokeyrs",
    "exercise",
    "active",
    "wt71",
]


def main() -> None:
    sp.datasets.nhefs()[COLS].to_csv(OUT, index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
