"""Book problem reports of 2026-12-08, causal discovery and design items.

* molak-causal-discovery-python C2 / C3 / D1: ``sp.fci`` takes the
  categorical CI tests and ``forbidden=`` / ``required=``; CI-test aliases;
  ``sp.partial_corr_pvalue`` documents its Fisher z test.
* blair-coppock-humphreys C3: ``sp.randomize(block_prob=, block_m=,
  prob_unit=)`` and ``sp.random_sample`` (edge cases here; the randomizr
  counts in ``reference_parity/test_random_sample_randomizr_parity.py``).

The FCI references against ``pcalg::fci`` are in
``reference_parity/test_fci_bk_pcalg_parity.py``; the weighted
``nnmatch`` ones in ``reference_parity/test_nnmatch_weights_ado_parity.py``.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "reference_parity" / "_fixtures"

# 25 rows from default_rng(13): x and y share the driver z; w is noise.
D1 = pd.DataFrame(
    {
        "x": [2.53, -2.92, 1.46, 0.36, 2.16, 1.79, 2.29, 1.49, -1.28, 0.07,
              0.37, 0.7, -1.0, -0.55, 1.77, -0.06, -0.06, -4.86, 1.1, -1.18,
              0.36, 0.15, 3.42, 1.5, 0.29],
        "y": [3.28, -3.89, 1.52, -0.51, 1.96, 1.36, 0.6, -1.13, 0.18, 1.44,
              0.04, -1.17, -0.73, -0.64, 0.9, 1.14, -0.25, -2.1, 1.79, -0.21,
              2.83, -0.87, 2.62, 1.83, 0.69],
        "z": [1.83, -3.08, 0.96, 0.07, 1.32, 0.39, 1.83, 0.03, -0.52, 0.58,
              0.43, -0.36, -0.25, 0.72, 0.7, -0.49, -0.37, -1.81, 1.68, -0.22,
              1.34, 0.42, 1.94, 1.54, 0.32],
        "w": [1.48, -0.95, 1.26, -1.48, 0.34, 1.06, 0.22, -0.37, -0.81, -0.34,
              1.05, 0.89, -0.26, -1.25, 0.67, -1.45, -0.53, -0.73, 0.74, 0.24,
              0.46, 0.27, -0.68, 0.54, 1.41],
    }
)  # fmt: skip


# ---------------------------------------------------------------- D1
def test_partial_corr_pvalue_is_statas_fisher_z():
    # Stata 18: pcorr x y z w ; r = el(r(p_corr),1,1)
    #   display 2*normal(-abs(atanh(r))*sqrt(_N-2-3))  -> .940126090993003
    # (pcorr's own t-based "Significance value" is .9394, a different test)
    p = sp.partial_corr_pvalue(D1["x"], D1["y"], D1[["z", "w"]].to_numpy())
    assert p == pytest.approx(0.940126090993003, rel=1e-10)
    # pcorr x y z ; 2*normal(-abs(atanh(r))*sqrt(_N-1-3)) -> .886399619867513
    p1 = sp.partial_corr_pvalue(D1["x"], D1["y"], D1["z"].to_numpy())
    assert p1 == pytest.approx(0.886399619867513, rel=1e-10)


def test_partial_corr_docstring_states_the_test():
    doc = sp.partial_corr_pvalue.__doc__
    assert "n - |Z| - 2" not in doc.replace("``", "").split("It is not")[0]
    assert "sqrt(n - |Z| - 3)" in doc


# ---------------------------------------------------------------- C2
def _cat(n=600, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 3, n)
    b = (a + (rng.random(n) < 0.3)) % 3
    c = (b + (rng.random(n) < 0.3)) % 3
    return pd.DataFrame({"A": a, "B": b, "C": c})


@pytest.mark.parametrize(
    "alias,canon", [("chi2", "chi-square"), ("chisq", "chi-square"),
                    ("g2", "g-test"), ("gsq", "g-test")]
)  # fmt: skip
def test_ci_test_aliases(alias, canon):
    d = _cat()
    a = sp.pc_algorithm(d, ci_test=alias)
    b = sp.pc_algorithm(d, ci_test=canon)
    assert a["ci_test"] == canon
    pd.testing.assert_frame_equal(a["cpdag"], b["cpdag"])
    f = sp.fci(d, ci_test=alias)
    assert f.ci_test == canon
    np.testing.assert_array_equal(
        f.pag_right.values, sp.fci(d, ci_test=canon).pag_right.values
    )


def test_fci_categorical_skeleton_is_pcs():
    # Both learners run the same PC-stable search with the same test, so
    # without the Possible-D-SEP pass the skeletons coincide.
    d = pd.read_csv(FIX / "fci_discrete_data.csv")
    for case in range(8):
        x = d[d["case"] == case].drop(columns="case")
        for kind in ("chi-square", "g-test"):
            f = sp.fci(x, ci_test=kind, possible_dsep=False, max_cond_size=2)
            p = sp.pc_algorithm(x, ci_test=kind, max_cond_size=2)
            np.testing.assert_array_equal(f.skeleton.values, p["skeleton"].values)


def test_fci_categorical_takes_labels():
    d = _cat().replace({0: "lo", 1: "mid", 2: "hi"})
    out = sp.fci(d, ci_test="chi-square")
    assert out.variables == ["A", "B", "C"]
    assert out.skeleton.values[0, 2] == 0  # A _||_ C | B in the chain


def test_unknown_or_unimplemented_ci_test_raises():
    with pytest.raises(MethodIncompatibility, match="KCI"):
        sp.fci(_cat(), ci_test="kci")
    with pytest.raises(MethodIncompatibility, match="not one of"):
        sp.pc_algorithm(_cat(), ci_test="spearman")


# ---------------------------------------------------------------- C3
def _chain(n=500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    m = x + rng.normal(size=n)
    y = m + rng.normal(size=n)
    return pd.DataFrame({"X": x, "M": m, "Y": y})


def test_required_orients_the_chain():
    d = _chain()
    assert sorted(sp.fci(d).edges) == [("M", "o-o", "Y"), ("X", "o-o", "M")]
    # X -> M o-o Y with X, Y non-adjacent: Zhang's R1 gives M -> Y
    out = sp.fci(d, required=[("X", "M")])
    assert sorted(out.edges) == [("M", "-->", "Y"), ("X", "-->", "M")]
    assert out.orientation_conflicts == []


def test_forbidden_removes_and_required_keeps():
    d = _chain()
    out = sp.fci(d, forbidden=[("Y", "M")])
    assert out.skeleton.loc["M", "Y"] == 0 and ("M", "Y") not in out.separating_sets
    # X and Y are separated by M; requiring X -> Y keeps the edge
    out = sp.fci(d, required=[("X", "Y")])
    assert out.skeleton.loc["X", "Y"] == 1
    assert out.pag_right.loc["X", "Y"] == 2 and out.pag_right.loc["Y", "X"] == 3
    # a pair in both lists is required
    out = sp.fci(d, required=[("X", "M")], forbidden=[("M", "X")])
    assert out.skeleton.loc["X", "M"] == 1


def test_required_agreeing_with_the_pag_changes_nothing():
    d = pd.read_csv(FIX / "fci_latent_data.csv")
    checked = 0
    for case in range(12):
        x = d[d["case"] == case].drop(columns="case").dropna(axis=1, how="all")
        plain = sp.fci(x)
        P = plain.pag_right.values
        names = plain.variables
        pairs = [
            (names[i], names[j])
            for i in range(len(names))
            for j in range(len(names))
            if P[i, j] == 2 and P[j, i] == 3
        ]
        for a, b in pairs[:1]:
            out = sp.fci(x, required=[(a, b)])
            np.testing.assert_array_equal(out.pag_right.values, P)
            checked += 1
    assert checked >= 5


def test_required_against_a_collider_is_reported():
    # X -> Z <- Y: the data orient Z <-* Y; requiring Z -> Y overrules it
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(2, 2000))
    z = x + y + rng.normal(size=2000)
    d = pd.DataFrame({"X": x, "Y": y, "Z": z})
    out = sp.fci(d, required=[("Z", "Y")])
    assert out.orientation_conflicts == [("Z", "Y")]
    assert out.pag_right.loc["Z", "Y"] == 2 and out.pag_right.loc["Y", "Z"] == 3


def test_background_knowledge_input_checks():
    d = _chain()
    with pytest.warns(UserWarning, match="ignored"):
        sp.fci(d, forbidden=[("X", "nope")])
    with pytest.raises(MethodIncompatibility, match="pair"):
        sp.fci(d, required=["XM"])
    with pytest.raises(MethodIncompatibility, match="itself"):
        sp.fci(d, required=[("X", "X")])


# ------------------------------------------- blair-coppock-humphreys C3
BLK = pd.DataFrame({"blk": np.repeat(["a", "b"], [10, 20]), "cl": np.arange(30) // 2})


def test_randomize_block_options_need_strata_and_exclude_prob():
    with pytest.raises(MethodIncompatibility, match="strata"):
        sp.randomize(BLK, block_prob=[0.2, 0.5])
    with pytest.raises(MethodIncompatibility, match="not both"):
        sp.randomize(BLK, strata="blk", prob=[0.5, 0.5], block_m=[2, 3])
    with pytest.raises(MethodIncompatibility, match="only one"):
        sp.randomize(BLK, strata="blk", block_m=[2, 3], block_prob=[0.2, 0.5])
    with pytest.raises(MethodIncompatibility, match="2 strata"):
        sp.randomize(BLK, strata="blk", block_m=[2, 3, 4])
    with pytest.raises(MethodIncompatibility, match="stratum has 10"):
        sp.randomize(BLK, strata="blk", n_arms=3, block_m=[[1, 1, 1], [5, 5, 10]])
    with pytest.raises(MethodIncompatibility, match="whole numbers"):
        sp.randomize(BLK, strata="blk", block_m=[11, 3])
    with pytest.raises(MethodIncompatibility, match="keys"):
        sp.randomize(BLK, strata="blk", block_prob={"a": 0.2, "z": 0.5})


def test_randomize_block_m_with_clusters_counts_clusters():
    res = sp.randomize(
        BLK, strata="blk", cluster="cl", block_m={"a": 1, "b": 4}, seed=2
    )
    treated = res.data[res.data["treatment"] == 1]
    assert treated.groupby("blk")["cl"].nunique().to_dict() == {"a": 1, "b": 4}
    assert res.data.groupby("cl")["treatment"].nunique().max() == 1


def test_prob_unit_rules():
    d = BLK.assign(p=np.linspace(0.1, 0.9, 30))
    # unit-specific Bernoulli under simple assignment: mean of the draws
    draws = np.mean(
        [sp.randomize(d, prob_unit="p", seed=k).data["treatment"] for k in range(1000)],
        axis=0,
    )
    # 1000 draws per unit; 5 standard errors of a proportion at p(1-p) <= .25
    assert np.max(np.abs(draws - d["p"].to_numpy())) < 5 * np.sqrt(0.25 / 1000)
    with pytest.raises(MethodIncompatibility, match="constant within"):
        sp.randomize(d, strata="blk", prob_unit="p")
    with pytest.raises(MethodIncompatibility, match="two-arm"):
        sp.randomize(d, n_arms=3, prob_unit="p")
    with pytest.raises(MethodIncompatibility, match="probabilities"):
        sp.randomize(d.assign(p=1.5), prob_unit="p")


def test_random_sample_edge_cases():
    assert sp.random_sample(0, n=0).empty
    s = sp.random_sample(BLK, strata="blk", n=10, seed=0)
    assert s.groupby(BLK["blk"]).sum().to_dict() == {"a": 10, "b": 10}
    with pytest.raises(MethodIncompatibility, match="strata_n"):
        sp.random_sample(BLK, strata="blk", strata_n={"a": 11, "b": 1})
    with pytest.raises(MethodIncompatibility, match="only one"):
        sp.random_sample(BLK, n=3, prob=0.2)
    with pytest.raises(MethodIncompatibility, match="simple"):
        sp.random_sample(BLK, method="simple", strata="blk")
    with pytest.raises(MethodIncompatibility, match="need strata"):
        sp.random_sample(BLK, strata_n=[1, 2])
    with pytest.raises(MethodIncompatibility, match="data frame"):
        sp.random_sample(10, strata="blk")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = sp.random_sample(BLK, method="simple", prob=0.0, seed=1)
    assert int(out.sum()) == 0
