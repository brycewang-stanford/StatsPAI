"""``sp.mr_lap`` and ``sp.mr_clust`` against R, as far as a reference goes.

Both read ``_fixtures/mr_clust_data.csv`` (60 variants in three groups with
causal ratios 0, 0.5 and -0.4; ``_generate_mr_clust_data.py``).

``sp.mr_lap``: the deterministic core, exact
-------------------------------------------
``sp.mr_lap`` is first-order inverse-variance weighting minus a closed-form
overlap term, ``overlap_fraction * overlap_rho / F_mean``. Its IVW core is
compared with ``MendelianRandomization::mr_ivw(model = "fixed")`` 0.10.0
(``_generate_mr_lap_core_R.R`` -> ``mr_lap_core_R.json``): estimate,
standard error, confidence limits at two levels and p-value, to 1e-12
(closed forms on both sides; observed 1e-15). The overlap term has no R
counterpart on summary statistics of this kind (``MRlap`` works from
genome-wide statistics and LD-score regression and applies a different
correction), so it is checked as an identity. This is not a parity grade
for the correction.

``sp.mr_clust``: a screen
-------------------------
R ``mrclust`` 0.1.0 (the authors' package) fits a mixture with a null
component, a "junk" component and K substantive clusters, searches K with
random starts and reports cluster means rounded to three decimals;
``sp.mr_clust`` has no junk component. On three well-separated groups the
two must still agree on which variants cluster together and, to the three
decimals R reports, on the non-null cluster means
(``_generate_mr_clust_R.R`` -> ``mr_clust_R.json``, three seeds; only the
labels depend on the seed). A screen, not a parity grade: the models differ.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
D = pd.read_csv(FX / "mr_clust_data.csv")
IVW = json.loads((FX / "mr_lap_core_R.json").read_text(encoding="utf-8"))
CLUST = json.loads((FX / "mr_clust_R.json").read_text(encoding="utf-8"))
ARGS = (
    D["bx"].to_numpy(),
    D["by"].to_numpy(),
    D["bxse"].to_numpy(),
    D["byse"].to_numpy(),
)


@pytest.mark.parametrize("key", ["a05", "a10"])
def test_mr_lap_without_overlap_is_mr_ivw_fixed(key):
    ref = IVW[key]
    r = sp.mr_lap(*ARGS, overlap_fraction=0.0, alpha=ref["alpha"])
    assert r.n_snps == ref["n_snps"]
    for ours, name in [
        (r.estimate, "estimate"),
        (r.se, "se"),
        (r.ci_lower, "ci_lower"),
        (r.ci_upper, "ci_upper"),
    ]:
        assert ours == pytest.approx(ref[name], rel=1e-12), name
    # a tail probability of 1.6e-15: relative 1e-9 (the normal tail function)
    assert r.p_value == pytest.approx(ref["p_value"], rel=1e-9)
    assert r.estimate_ivw == r.estimate and r.bias_correction == 0.0


def test_mr_lap_correction_is_the_documented_closed_form():
    """Identity: estimate = IVW - p * rho / F_mean, F_mean = mean((bx/sx)^2);
    the standard error is the IVW one."""
    ref = IVW["a05"]
    bx, _, sx, _ = ARGS
    f_mean = float(np.mean((bx / sx) ** 2))
    r = sp.mr_lap(*ARGS, overlap_fraction=0.6, overlap_rho=0.3)
    assert r.f_mean == pytest.approx(f_mean, rel=1e-12)
    assert r.bias_correction == pytest.approx(0.6 * 0.3 / f_mean, rel=1e-12)
    assert r.estimate == pytest.approx(ref["estimate"] - 0.6 * 0.3 / f_mean, rel=1e-12)
    assert r.se == pytest.approx(ref["se"], rel=1e-12)


def test_mrclust_answer_depends_on_the_seed_only_through_labels():
    assert CLUST["meta"]["seeds_identical_up_to_labels"] is True
    means = [run["cluster_mean"] for run in CLUST["runs"]]
    assert means[0] == means[1] == means[2]


def test_mr_clust_partition_and_cluster_means_agree_with_mrclust():
    run = CLUST["runs"][0]
    r = sp.mr_clust(*ARGS)
    labels = np.asarray(run["cluster_class"])
    # same partition: a one-to-one map between the two sets of labels
    pairs = set(zip(labels.tolist(), r.assignments.tolist()))
    assert len(pairs) == len(set(labels.tolist())) == r.K == 3
    theirs = dict(zip(run["cluster_class"], run["cluster_mean"]))
    est = r.cluster_estimates.set_index("cluster")["estimate"]
    for r_label, our_label in pairs:
        if r_label == "Null":
            assert est[our_label] == 0.0
            continue
        # mrclust prints three decimals: half a unit in the last place, plus
        # the difference between the two mixtures (observed 3.5e-4 in all)
        assert abs(est[our_label] - theirs[r_label]) <= 6e-4
