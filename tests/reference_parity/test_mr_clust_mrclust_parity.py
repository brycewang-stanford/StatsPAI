"""``sp.mr_clust`` against R ``mrclust`` 0.1.0 (Foley et al.; GPL-3, black box).

Fixtures: ``_fixtures/_generate_mr_clust_data.py`` writes three data sets
(``mr_clust_data``: three groups; ``mr_clust_paper``: the paper's Scenario 3
design with junk variants; ``mr_clust_many``: twelve groups) and
``_fixtures/_generate_mr_clust_R.R`` runs ``mr_clust_em(tol = 1e-12)`` on
each, once as is and once with ratio estimates and SEs times 1e6 (the model
is scale-equivariant; mrclust prints three decimals, so the scaled run gives
the cluster means to nine).

What is compared, and at what tolerance
---------------------------------------
* The junk scale mrclust uses when ``junk_sd`` is not given, recovered from
  mrclust's own BIC of the null + junk model, against
  ``_default_junk_sd``: relative 1e-9 on five perturbations of each data set
  (observed 3e-12).
* BIC per K where both programs reach the same maximum: absolute 1e-8
  (observed 2.2e-9; mrclust's EM at tol 1e-12 stops about 1e-9 short of the
  maximum where a cluster overlaps the null one).
* Cluster means, and the 'cluster_mean' mrclust reports for the null and
  junk components (the responsibility-weighted IVW mean): relative 1e-6 or
  absolute 2e-9 against the scaled run (half a unit in the ninth decimal
  plus mrclust's EM stopping error; observed 2e-10 absolute on three groups
  and up to 2e-7 relative on the paper design, where an almost empty
  cluster at -35 makes EM converge slowly).
* Allocation probabilities of every variant to every component: mrclust
  prints three decimals; absolute 5e-4 + 1e-9.

Where the two differ, and why
-----------------------------
mrclust keeps the best of six random k-means starts per K. With one
substantive cluster its k-means start is the mean of all ratio estimates for
every start, and on ``mr_clust_data`` EM from there stops at a local maximum
76 BIC units above the one ``sp.mr_clust`` reaches; at three clusters its
six starts miss the maximum (an earlier seed found it); on the other two
data sets its starts miss the maximum at several K. ``sp.mr_clust`` adds starts
that split a component of the K - 1 fit and reaches an equal or higher
likelihood at the selected K. On ``mr_clust_paper`` and ``mr_clust_many``
this changes the selected K: mrclust selects six (with a one-variant and an
empty cluster) and thirteen (with a duplicated cluster) substantive
clusters; ``sp.mr_clust`` selects four and twelve, with a lower BIC than
mrclust's choice. The comparison of means and probabilities is therefore
made at mrclust's selected fit where ``sp.mr_clust`` reaches the same
maximum, and the selection is checked as an inequality.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.mendelian.frontier.clust import _default_junk_sd

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "mr_clust_R.json").read_text(encoding="utf-8"))["fits"]
N_STARTS_R = 6  # mrclust's starts per K (len(bic) / number of K)


def _data(name):
    d = pd.read_csv(FX / f"{name}.csv")
    return (
        d["bx"].to_numpy(),
        d["by"].to_numpy(),
        d["bxse"].to_numpy(),
        d["byse"].to_numpy(),
    )


def _r_bic_by_k(name):
    """mrclust's best BIC per K, keyed like ``sp.mr_clust`` (K incl. null)."""
    b = np.asarray(REF[name]["bic"], dtype=float).reshape(-1, N_STARTS_R)
    return {k + 1: float(row.min()) for k, row in enumerate(b)}


def _r_selected(name):
    """mrclust's selected fit: means (scaled run) and the 'all' table."""
    sc = REF[name]["scaled"]
    tab = pd.DataFrame(sc["tables"]["all"])
    tab["cluster_mean"] = tab["cluster_mean"] / sc["scale"]
    return tab


@pytest.fixture(scope="module")
def fit_data():
    return sp.mr_clust(*_data("mr_clust_data"), tol=1e-12, max_iter=100_000)


@pytest.mark.parametrize("name", ["mr_clust_data", "mr_clust_paper", "mr_clust_many"])
def test_default_junk_scale_is_mrclusts(name):
    bx, by, sx, sy = _data(name)
    r, tau = by / bx, sy / np.abs(bx)
    probe = REF[name]["junk_sd_probe"]
    base = probe["base"]
    assert _default_junk_sd(r, tau) == pytest.approx(base["implied"], rel=1e-9)
    for case, v in probe.items():
        # the rule evaluated in R on the perturbed data equals the scale
        # mrclust's own likelihood implies
        assert v["rule"] == pytest.approx(v["implied"], rel=1e-9), case
    # a ratio estimate in the middle and the SE of another variant do not
    # move it; the largest estimate and the SE of j* do
    assert probe["move_middle"]["implied"] == pytest.approx(base["implied"], rel=1e-9)
    assert probe["se_other"]["implied"] == pytest.approx(base["implied"], rel=1e-9)
    assert probe["move_max"]["implied"] > base["implied"] * (1 + 1e-6)
    assert probe["se_jstar"]["implied"] > base["implied"] * (1 + 1e-6)


def test_bic_path_equals_mrclust_on_three_groups(fit_data):
    ref = _r_bic_by_k("mr_clust_data")
    assert set(fit_data.bic) == set(ref)  # K = 0..10 substantive, then stop
    equal, higher = [], []
    for k, b in ref.items():
        if abs(fit_data.bic[k] - b) <= 1e-8:
            equal.append(k)
        else:
            # otherwise sp.mr_clust found a higher likelihood than all six
            # mrclust starts
            assert fit_data.bic[k] < b - 0.1, k
            higher.append(k)
    # one substantive cluster (K = 2): every mrclust start begins at the
    # mean of all ratio estimates and stops at a local maximum; with three,
    # this seed's six starts miss the split of the -0.4 group
    assert higher == [2, 4]
    assert fit_data.K == 3  # null + two clusters, as mrclust


def _compare_selected_fit(res, name):
    tab = _r_selected(name)
    est = res.cluster_estimates
    classes = tab.groupby("cluster_class")["cluster_mean"].first()
    subs = classes.drop(["Null", "Junk"]).sort_values()
    ours_sub = est.loc[est["component"] == "substantive", "estimate"].to_numpy()
    np.testing.assert_allclose(np.sort(ours_sub), subs.to_numpy(), rtol=1e-6, atol=2e-9)
    member = dict(zip(est["component"], est["member_mean"]))
    assert member["null"] == pytest.approx(classes["Null"], rel=1e-6, abs=2e-9)
    assert member["junk"] == pytest.approx(classes["Junk"], rel=1e-6, abs=2e-9)
    # allocation probabilities, variant by component, at mrclust's 3 decimals
    order = {c: i for i, c in enumerate(subs.index)}
    j = res.n_snps
    theirs = np.zeros((j, len(est)))
    sub_cols = np.where(est["component"] == "substantive")[0]
    sub_cols = sub_cols[np.argsort(est["estimate"].to_numpy()[sub_cols])]
    for _, row in tab.iterrows():
        i = int(row["observation"][1:]) - 1
        cls = row["cluster_class"]
        if cls == "Null":
            col = 0
        elif cls == "Junk":
            col = len(est) - 1
        else:
            col = sub_cols[order[cls]]
        theirs[i, col] = row["probability"]
    np.testing.assert_allclose(res.responsibilities, theirs, rtol=0, atol=5e-4 + 1e-9)
    # mixing proportions are the mean allocation probabilities (EM fixed point)
    np.testing.assert_allclose(
        est["weight"].to_numpy(), res.responsibilities.mean(axis=0), rtol=0, atol=1e-9
    )


def test_selected_fit_equals_mrclust_on_three_groups(fit_data):
    _compare_selected_fit(fit_data, "mr_clust_data")


def test_paper_design_fit_at_mrclusts_k_equals_mrclust():
    # mrclust selects six substantive clusters (K = 7 with the null one);
    # fit that K and compare
    ref = _r_bic_by_k("mr_clust_paper")
    res = sp.mr_clust(*_data("mr_clust_paper"), K_range=(7, 7), n_starts=40, tol=1e-12)
    assert res.bic[7] == pytest.approx(ref[7], abs=1e-8)
    _compare_selected_fit(res, "mr_clust_paper")


@pytest.mark.slow
@pytest.mark.parametrize("name", ["mr_clust_paper", "mr_clust_many"])
def test_selection_reaches_a_lower_bic_than_mrclusts_choice(name):
    ref = _r_bic_by_k(name)
    k_r = min(ref, key=ref.get)
    res = sp.mr_clust(*_data(name), K_range=(1, max(ref)), n_starts=40)
    # the selected model has a lower BIC than the one mrclust selected, and
    # at mrclust's K the BIC is no higher than mrclust's
    assert res.bic[res.K] < ref[k_r] - 1.0
    assert res.bic[k_r] <= ref[k_r] + 1e-8
    assert res.K < k_r


@pytest.mark.slow
def test_twelve_groups_means_equal_mrclusts_distinct_means():
    # mrclust's choice (13 substantive) duplicates one of the twelve groups;
    # its distinct means are the twelve group means sp.mr_clust selects
    res = sp.mr_clust(*_data("mr_clust_many"), n_starts=40, tol=1e-12, max_iter=100_000)
    tab = _r_selected("mr_clust_many")
    classes = tab.groupby("cluster_class")["cluster_mean"].first()
    theirs = np.unique(np.round(classes.drop(["Null", "Junk"]).to_numpy(), 9))
    est = res.cluster_estimates
    ours = np.sort(est.loc[est["component"] == "substantive", "estimate"].to_numpy())
    assert len(ours) == 12 == len(theirs)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=2e-9)


def test_junk_false_is_the_pre_1_62_model():
    bx, by, sx, sy = _data("mr_clust_data")
    old = sp.mr_clust(bx, by, sx, sy, junk=False)
    assert old.K == 3 and not old.junk and old.junk_sd is None
    assert set(old.bic) == {1, 2, 3, 4, 5}
    assert old.responsibilities.shape == (60, 3)
    assert "component" not in old.cluster_estimates.columns
