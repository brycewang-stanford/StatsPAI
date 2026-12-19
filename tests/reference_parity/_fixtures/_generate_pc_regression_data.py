"""Write the data files of the 2026-12-20 regression parity round.

Run from the repository root (``PYTHONPATH=src``)::

    python tests/reference_parity/_fixtures/_generate_pc_regression_data.py

Every file is written once with ``%.17g`` so that Python
(``float_precision="round_trip"``), R (``read.csv``) and Stata
(``set type double`` + ``import delimited``) read the same doubles. The
simulated frames are the ones the textbook rounds already used
(``tests/_book_dec05r2_*_data.py``, ``tests/_book_dec05_count_data.py``);
they are frozen here as files so that the reference generators
(``_generate_pc_regression_R.R`` / ``_generate_pc_regression_Stata.do``)
and ``test_pc_regression_*_parity.py`` share bytes.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from tests._book_dec05_count_data import counts  # noqa: E402
from tests._book_dec05r2_ldv_data import make  # noqa: E402
from tests._book_dec05r2_learn_data import frame  # noqa: E402
from tests._book_dec05r2_postest_data import d1, d2, d5  # noqa: E402


def _write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(HERE / f"pc_regression_{name}.csv", index=False, float_format="%.17g")
    print(name, df.shape)


def _zero_inflated() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 300
    x = np.round(rng.normal(size=n), 3)
    y = rng.poisson(np.exp(0.8 + 0.4 * x)) * (rng.uniform(size=n) > 0.25)
    return pd.DataFrame({"y": y, "x": x})


def _pobs() -> pd.DataFrame:
    # three columns: continuous, heavily tied (rounded to one decimal),
    # and integer counts; ties exercise every rank rule
    rng = np.random.default_rng(20261220)
    n = 60
    a = rng.normal(size=n)
    return pd.DataFrame(
        {
            "a": np.round(a, 6),
            "b": np.round(0.6 * a + rng.normal(size=n), 1),
            "c": rng.poisson(3.0, size=n).astype(float),
        }
    )


def _invlogit() -> pd.DataFrame:
    # the whole double range where the answer is neither 0 nor 1, plus
    # the two tails
    x = np.r_[np.linspace(-40.0, 40.0, 161), [-745.0, -700.0, -36.5, 36.5, 700.0]]
    return pd.DataFrame({"x": x})


def _factor() -> pd.DataFrame:
    # six indicators of two orthogonal factors, far from a Heywood case
    rng = np.random.default_rng(20261221)
    n = 300
    load = np.array(
        [[0.8, 0.0], [0.7, 0.2], [0.6, 0.3], [0.0, 0.8], [0.2, 0.7], [0.3, 0.6]]
    )
    f = rng.normal(size=(n, 2))
    x = f @ load.T + rng.normal(size=(n, 6)) * np.sqrt(1 - (load**2).sum(1))
    x = x * np.array([1.0, 2.0, 0.5, 1.5, 1.0, 3.0])  # unequal units
    return pd.DataFrame(np.round(x, 6), columns=list("abcdef"))


def _fp() -> pd.DataFrame:
    d = d1()
    d["z"] = d["x2"] + 0.25
    d["yy"] = d["ly"] + 0.8 * np.log(d["z"]) - 0.3 * d["z"] ** 2
    return d[["yy", "x1", "z"]]


def _snaft() -> pd.DataFrame:
    """The 318 deaths of *What If* Program 17.5 with the fitted propensity.

    The propensity is rounded to single precision, as Stata's ``predict``
    stores it; the reference and ``sp.snaft`` then read the same column.
    """
    import statspai as sp

    x5 = (
        "sex + race + age + I(age**2) + C(education) + smokeintensity"
        " + I(smokeintensity**2) + smokeyrs + I(smokeyrs**2) + C(exercise)"
        " + C(active) + wt71 + I(wt71**2)"
    )
    df = sp.datasets.nhefs()
    df["survtime"] = np.where(df.death == 1, (df.yrdth - 83) * 12 + df.modth, 120.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.asarray(sp.logit("qsmk ~ " + x5, data=df).predict(df), float)
    df["p_qsmk"] = p.astype(np.float32).astype(float)
    out = df[(df.death == 1) & (df.survtime <= 120)]
    return out[["seqn", "survtime", "death", "qsmk", "p_qsmk"]].reset_index(drop=True)


def main() -> None:
    _write(frame("CLUSTER"), "cluster")
    _write(frame("DISCRIM"), "discrim")
    _write(frame("KNN"), "knn")
    _write(make(), "ldv")
    _write(counts(), "counts")
    _write(_zero_inflated(), "zi")
    _write(_fp(), "fp")
    _write(d2(), "anova")
    _write(d5(), "cf")
    _write(_pobs(), "pobs")
    _write(_invlogit(), "invlogit")
    _write(_snaft(), "snaft")
    _write(_factor(), "factor")


if __name__ == "__main__":
    main()
