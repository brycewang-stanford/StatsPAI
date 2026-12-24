"""Stata commands that round on the way: the rounding imitated.

``kwallis`` accumulates its statistic in single precision, SSC ``imbalance``
stores set means as ``float``, and SPost13 ``countfit`` refits its models at
Stata's default tolerance. StatsPAI does none of this, so its numbers differ
in the sixth digit. Each test repeats the reference's step and gets its number,
or runs the reference converged and gets ours.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


def _kwallis_reference():
    out = {}
    for line in (
        (FIX / "kk_syllabus_stata.txt").read_text(encoding="utf-8").splitlines()
    ):
        cells = line.replace("|", " ").split()
        if cells and cells[0].startswith("kwallis_"):
            out[cells[0]] = float(cells[-1])
    return out


def test_kwallis_sums_in_single_precision():
    d = pd.read_csv(FIX / "kk_syllabus.csv").dropna(subset=["y", "g"])
    ref = _kwallis_reference()
    ranks = d["y"].rank()
    n = len(d)
    total, single = 0.0, 0.0
    for _, r in ranks.groupby(d["g"]):
        term = float(r.sum()) ** 2 / len(r)
        total += term
        single = float(np.float32(single + term))
    ties = d["y"].value_counts().to_numpy(dtype=float)
    correction = 1 - (ties**3 - ties).sum() / (n**3 - n)

    def chi2(s):
        return 12 / (n * (n + 1)) * s - 3 * (n + 1)

    res = sp.kwallis(d, y="y", by="g")
    assert res.statistic == pytest.approx(chi2(total) / correction, rel=1e-10)
    assert ref["kwallis_chi2"] == pytest.approx(chi2(single), rel=1e-12)
    assert ref["kwallis_chi2_adj"] == pytest.approx(
        chi2(single) / correction, rel=1e-12
    )
    assert 1e-6 < abs(ref["kwallis_chi2"] / chi2(total) - 1) < 3e-6


def test_imbalance_stores_set_means_in_single_precision():
    df = pd.read_csv(FIX / "te_balance_data.csv").fillna({"mset": -1})
    X = ["x1", "x2", "x3"]
    ref = {}
    for line in (FIX / "te_balance_Stata.txt").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.split("|")]
        if cells[:2] == ["imbalance", "all"]:
            ref[cells[2]] = float(cells[4])
    ours = sp.matched_set_balance(df, "d", X, strata="mset").table["dxm"]
    gaps = []
    for x in X:
        sets = df.groupby(["mset", "d"])[x].mean().unstack().dropna()
        s0, s1 = (df.loc[df["d"] == g, x].var() for g in (0, 1))
        sd = np.sqrt((s0 + s1) / 2)
        exact = abs((sets[1] - sets[0]).mean()) / sd
        one = np.float32(sets[1].mean())
        zero = np.float32(sets[0].mean())
        assert abs(ours[x]) == pytest.approx(exact, rel=1e-10)
        assert abs(ref[x]) == pytest.approx(
            abs(float(one) - float(zero)) / sd, rel=1e-7
        )
        gaps.append(abs(abs(ref[x]) / exact - 1))
    assert 1e-6 < max(gaps) < 1e-5


@pytest.mark.parametrize("model", ["poisson", "nbreg", "zip", "zinb"])
def test_countfit_against_converged_fits(model):
    """countfit's four models refitted in Stata with tight tolerances."""
    ref = pd.read_csv(FIX / "countfit_tight_Stata.csv", sep="|")
    ref = ref.set_index(["model", "name"])["value"].astype(float)
    d = pd.read_csv(FIX / "ldv_margins_counts.csv")
    out = sp.countfit("y ~ x + f", data=d, inflate=["z", "x"], vuong=True)
    block = out.probabilities.query("model == @model").set_index("count")
    want = [ref[model, f"pr{k}"] for k in range(10)]
    np.testing.assert_allclose(block["predicted"], want, rtol=1e-8)
    want = [ref[model, f"pearson{k}"] for k in range(10)]
    np.testing.assert_allclose(block["pearson"], want, rtol=5e-7)
    tests = out.tests.set_index(["model", "versus", "criterion"])["statistic"]
    ll, k = ref[model, "ll"], ref[model, "k"]
    for (a, b, criterion), value in tests.items():
        if b != model:
            continue
        lr, dk = 2 * (ll - ref[a, "ll"]), k - ref[a, "k"]
        want = {
            "LR": lr,
            "AIC": lr - 2 * dk,
            "BIC": lr - np.log(ref[model, "N"]) * dk,
            "Vuong": ref.get((model, "vuong"), np.nan),
        }[criterion]
        assert value == pytest.approx(want, rel=1e-8)
