"""sp.did_few_treated(method='ferman_pinto', fp_variant='authors') against
Ferman and Pinto's own Stata code.

``_fixtures/_generate_did_few_treated_ferman_pinto_Stata.py`` runs the
authors' "Do-file - ACS.do" (one treated state, Massachusetts from 2011,
ACS 2005-2013, employment; person weights set to 1 as the code's header
allows) as a black box. Both sides start from the state x year panel the
do-file builds (``did_few_treated_fp_panel.csv``).

Deterministic pieces, 1e-6: the cell-size-weighted DiD coefficient, and per
state the residual contrast W with the null imposed, q, the fitted variance
A + B q and the normalised residual. The do-file keeps W^2, the fitted
variance and the normalised residual as floats, so the observed gaps are
about 6e-8.

The bootstrap is random on both sides (Stata's and NumPy's generators), so
it is compared by a T3 seed-replication study whose design was fixed before
it was run (see the generator): 20 runs per side, 1,000 draws each, the
mean p-value within 0.02 and the mean log ratios of the bootstrap standard
deviation and of the 95th percentile of |alpha_b| within 0.05, by two
one-sided Welch tests at 5 percent.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "did_few_treated_fp_panel.csv")


@pytest.fixture(scope="module")
def ref():
    return json.loads(
        (FIX / "did_few_treated_fp_Stata.json").read_text(encoding="utf-8")
    )


def _fit(panel, **kw):
    kw.setdefault("fp_variant", "authors")
    return sp.did_few_treated(
        panel,
        y="employed",
        id="state",
        time="year",
        treat="DD",
        method="ferman_pinto",
        group_size="P_jt",
        **kw,
    )


def test_weighted_coefficient_matches_authors_code(panel, ref):
    res = _fit(panel)
    assert res.model_info["treated_groups"] == ["Massachusetts"]
    assert res.estimate == pytest.approx(ref["alpha_hat"], rel=1e-12)


def test_variance_function_pieces_match_authors_code(panel, ref):
    groups = _fit(panel).model_info["groups"].set_index("group")
    theirs = pd.DataFrame(ref["groups"]).set_index("state")
    assert sorted(groups.index) == sorted(theirs.index) and len(theirs) == 51
    ours = groups.loc[theirs.index]
    for col, ref_col in (
        ("W", "W"),
        ("q", "q"),
        ("var_W", "var_M"),
        ("W_normalized", "W_normalized"),
    ):
        scale = np.max(np.abs(theirs[ref_col]))
        assert np.max(np.abs(ours[col] - theirs[ref_col])) <= 1e-6 * scale, col
    assert ours["treated"].sum() == 1 and theirs["D"].sum() == 1


def _tost(x, y, margin):
    """Upper p-value of the two one-sided Welch tests of |mean(x - y)| < margin."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x.mean() - y.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))
    p_lo = stats.t.sf((d + margin) / se, df)
    p_hi = stats.t.cdf((d - margin) / se, df)
    return max(p_lo, p_hi)


def test_bootstrap_seed_equivalence_with_authors_code(panel, ref):
    t3 = ref["t3"]
    stata = pd.DataFrame(t3["stata"])
    assert list(stata["seed"].astype(int)) == t3["seeds"]
    rows = []
    for s in t3["seeds"]:
        res = _fit(panel, n_boot=t3["n_boot"], seed=s)
        w = res.detail["w"].to_numpy()
        rows.append(
            dict(
                p_fp=res.pvalue, sd=np.std(w, ddof=1), q95=np.quantile(np.abs(w), 0.95)
            )
        )
    py = pd.DataFrame(rows)
    m = t3["margins"]
    assert _tost(py["p_fp"], stata["p_fp"], m["p_fp_abs"]) < 0.05
    # log ratios: compare the logs of each side's per-run values
    assert _tost(np.log(py["sd"]), np.log(stata["sd"]), m["log_sd"]) < 0.05
    assert _tost(np.log(py["q95"]), np.log(stata["q95"]), m["log_q95"]) < 0.05


def test_authors_variant_refuses_two_treated_groups(panel):
    extra = panel.copy()
    extra.loc[(extra["state"] == "Maine") & (extra["year"] >= 2011), "DD"] = 1
    with pytest.raises(MethodIncompatibility):
        _fit(extra)
    # the paper's variant takes several treated groups with common timing
    res = _fit(extra, fp_variant="paper")
    assert res.model_info["n_treated_groups"] == 2


def test_bootstrap_variants_refuse_staggered_timing(panel):
    extra = panel.copy()
    extra.loc[(extra["state"] == "Maine") & (extra["year"] >= 2009), "DD"] = 1
    with pytest.raises(MethodIncompatibility):
        _fit(extra, fp_variant="paper")


def test_fp_variant_needs_ferman_pinto(panel):
    with pytest.raises(MethodIncompatibility):
        sp.did_few_treated(
            panel,
            y="employed",
            id="state",
            time="year",
            treat="DD",
            fp_variant="paper",
        )
