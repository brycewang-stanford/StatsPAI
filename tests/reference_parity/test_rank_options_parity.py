"""``exact=``, ``correction=`` and ``zeros=`` of the Wilcoxon tests.

R's ``wilcox.test`` (default, normal, corrected, exact, one-sided) and Stata's
``ranksum, exact`` / ``signrank, exact`` on ten samples with and without ties and
zero differences. Generators: ``_generate_rank_options.R`` and ``.do``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "rank_options_data.csv")
R = pd.read_csv(FIX / "rank_options_R.csv")
STATA = pd.read_csv(FIX / "rank_options_Stata.csv", skipinitialspace=True)

TWO = ["small", "ties", "wide", "mid", "tiesmid"]
PAIRS = ["psmall", "pties", "pwide", "pmid", "pones"]

OPTIONS = {
    "default": {"exact": "auto", "correction": True},
    "normal": {"exact": False, "correction": False},
    "corrected": {"exact": False, "correction": True},
    "exact": {"exact": True},
}


def _fit(name, **options):
    d = DATA[DATA["id"] == name]
    if name in TWO:
        return sp.ranksum(d, y="y", by="g", **options)
    return sp.signrank(d, y="y", other="x", **options)


@pytest.mark.parametrize(
    "row", R.to_dict("records"), ids=lambda r: f"{r['id']}-{r['call']}"
)
def test_r_wilcox_test(row):
    side = {"less": "p_lower", "greater": "p_upper"}.get(row["call"])
    options = dict(OPTIONS["exact" if side else row["call"]])
    if row["id"] in PAIRS:
        options["zeros"] = "drop"
    res = _fit(row["id"], **options)
    p = res.estimates[side] if side else res.pvalue
    np.testing.assert_allclose(p, row["p"], rtol=1e-10)
    stat = res.estimates["w" if row["id"] in TWO else "v"]
    np.testing.assert_allclose(stat, row["stat"], rtol=1e-12)


@pytest.mark.parametrize("name", TWO + PAIRS)
def test_stata_exact(name):
    ref = STATA.set_index("id").loc[name]
    options = {} if name in TWO else {"zeros": "rank"}
    normal = _fit(name, **options)
    np.testing.assert_allclose(normal.statistic, ref["z"], rtol=1e-12)
    np.testing.assert_allclose(normal.pvalue, ref["p"], rtol=1e-10)
    exact = _fit(name, exact=True, **options)
    np.testing.assert_allclose(exact.statistic, ref["z"], rtol=1e-12)
    np.testing.assert_allclose(exact.pvalue, ref["p_exact"], rtol=1e-10)
    np.testing.assert_allclose(exact.estimates["p_lower"], ref["p_l_exact"], rtol=1e-10)
    np.testing.assert_allclose(exact.estimates["p_upper"], ref["p_u_exact"], rtol=1e-10)


def test_exact_distribution_by_enumeration():
    """Every assignment of six observations with a tie, counted one by one."""
    from itertools import combinations

    df = pd.DataFrame({"y": [1.0, 2, 2, 4, 5, 7], "g": [0, 0, 1, 0, 1, 1]})
    ranks = df["y"].rank().to_numpy()
    sums = np.array([ranks[list(c)].sum() for c in combinations(range(6), 3)])
    seen = ranks[df["g"] == 0].sum()
    res = sp.ranksum(df, "y", by="g", exact=True)
    np.testing.assert_allclose(res.estimates["p_lower"], np.mean(sums <= seen))
    np.testing.assert_allclose(res.estimates["p_upper"], np.mean(sums >= seen))
    np.testing.assert_allclose(res.pvalue, 2 * np.mean(sums <= seen))


def test_what_is_refused():
    d = DATA[DATA["id"] == "small"]
    with pytest.raises(MethodIncompatibility, match="exact="):
        sp.ranksum(d, y="y", by="g", exact="yes")
    with pytest.raises(MethodIncompatibility, match="zeros="):
        sp.signrank(DATA[DATA["id"] == "pones"], y="y", other="x", zeros="split")
    big = pd.DataFrame({"y": np.arange(500.0), "g": np.arange(500) % 2})
    with pytest.raises(MethodIncompatibility, match="400"):
        sp.ranksum(big, y="y", by="g", exact=True)
