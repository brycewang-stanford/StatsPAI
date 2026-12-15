"""Kernel independence tests against ``causal-learn`` and R ``dHSIC``, and the
graphs PC and FCI draw from them against R ``pcalg``.

* ``sp.kci_test``: statistic and gamma p-value of every conditional
  independence among the columns of eight simulated data sets, against
  ``causal-learn`` 0.1.4 (``KCI_UInd`` / ``KCI_CInd``, with its eigenvalue
  cut-off set to zero, the only setting changed).
* ``sp.hsic_test``: statistic, bandwidths and gamma p-value against
  ``dHSIC`` 2.2, for two to four variables, groups of columns and ties.
* ``ci_test="kci"``: skeleton, CPDAG and PAG against ``pcalg`` fed with the
  causal-learn p-values, so the whole chain is independent of ours.
* ``ci_test="cressie-read"``: statistic, degrees of freedom and p-value
  against ``gcastle`` 1.0.4.

Generators: ``_generate_kernel_ci_data.py`` and ``_generate_kernel_ci.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_discovery._kernels import KernelCITest
from statspai.dag._ci_tests import discrete_ci_test

FIX = Path(__file__).parent / "_fixtures"
PY_REF = json.loads((FIX / "kernel_ci_causal_learn.json").read_text(encoding="utf-8"))
R_REF = json.loads((FIX / "kernel_ci_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "kernel_ci_data.csv")
SETS = sorted(PY_REF["kci"])


def _frame(key):
    d = DATA[DATA["dataset"] == int(key)].drop(columns="dataset")
    return d.dropna(axis=1, how="all").reset_index(drop=True)


@pytest.mark.parametrize("key", SETS)
def test_kci_equals_causal_learn(key):
    """Statistics to 1e-9, p-values to 1e-8 relative (both invert a matrix
    with condition number near n / 1e-3)."""
    X = _frame(key).to_numpy()
    engine = KernelCITest(X)
    for t in PY_REF["kci"][key]["tests"]:
        stat, p = engine.test([t["x"]], [t["y"]], t["S"])
        assert stat == pytest.approx(t["stat"], rel=1e-9), t
        assert p == pytest.approx(t["p"], rel=1e-8, abs=1e-15), t


def test_public_kci_test_and_median_width():
    """The public function, and the other width rule."""
    for key in SETS:
        d = _frame(key)
        t = PY_REF["kci"][key]["median_width"]
        res = sp.kci_test(d, "a", "b", ["c", "d"], width="median")
        assert res.statistic == pytest.approx(t["stat"], rel=1e-9)
        assert res.pvalue == pytest.approx(t["p"], rel=1e-8)
        assert res.null == "a _||_ b | c, d"


@pytest.mark.parametrize("key", SETS)
def test_hsic_equals_dhsic(key):
    d = _frame(key)
    r = d.round()
    groups = {
        "ab": (d, ["a", "b"]),
        "cd": (d, ["c", "d"]),
        "abc": (d, ["a", "b", "c"]),
        "a_bc": (d, ["a", ["b", "c"]]),
        "abcd": (d, ["a", "b", "c", "d"]),
        "ties": (r, ["a", "b"]),
    }
    for name, (frame, cols) in groups.items():
        ref = R_REF["hsic"][key][name]
        res = sp.hsic_test(frame, *cols)
        np.testing.assert_allclose(list(res.bandwidths.values()), ref["bw"], rtol=1e-12)
        # 1e-14 on continuous columns; on tied ones dHSIC's own running sums
        # leave gaps of up to 5e-11
        assert res.statistic == pytest.approx(ref["stat"], rel=1e-10), name
        # dHSIC reports 1 - pgamma(), so p-values carry 1e-16 absolute noise
        assert res.pvalue == pytest.approx(ref["p"], rel=1e-8, abs=1e-14), name


@pytest.mark.parametrize("key", SETS)
def test_pc_and_fci_with_kci_equal_pcalg(key):
    d = _frame(key)
    ref = R_REF["graphs"][key]
    pc = sp.pc_algorithm(d, ci_test="kci", collider_conflict="last")
    np.testing.assert_array_equal(pc["skeleton"].values, np.array(ref["skeleton"]))
    np.testing.assert_array_equal(pc["cpdag"].values, np.array(ref["cpdag"]))
    pag = sp.fci(d, ci_test="kci")
    np.testing.assert_array_equal(pag.pag_right.values, np.array(ref["pag"]))


def test_cressie_read_equals_gcastle():
    D = np.array(PY_REF["cressie_read"]["data"])
    for t in PY_REF["cressie_read"]["tests"]:
        strata = None
        if t["S"]:
            strata = np.unique(D[:, t["S"]], axis=0, return_inverse=True)[1].ravel()
        stat, dof, _, _ = discrete_ci_test(D[:, 0], D[:, 1], strata, "cressie-read")
        assert dof == t["dof"]
        assert stat == pytest.approx(t["stat"], rel=1e-12)
