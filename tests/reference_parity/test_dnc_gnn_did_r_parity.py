"""``sp.dnc_gnn_did`` against ``stats::lm`` in R on the same bytes (T2).

The function documents itself as a linear version of the method: per unit,
the change in the mean outcome from the pre to the post period is
regressed on the treated indicator, the unit means of the negative-control
outcome and exposure, and the columns of ``embedding``; the standard error
is a unit bootstrap. Both parts have a deterministic reference
(``_fixtures/_generate_dnc_gnn_did_R.R``, R 4.5.2, base ``stats`` only):

* the estimate is the coefficient of ``D`` in ``lm(delta ~ D + nco + nce
  [+ deg + clust])``, with the post period built from the raw panel in R
  (a never-treated unit's post period starts at the median first-treatment
  period of the treated rows);
* the standard error is the standard deviation of that coefficient over
  the 100 unit resamples ``numpy.random.default_rng(seed).choice`` draws.
  R cannot generate them, so ``dnc_gnn_did_resamples.json`` records them
  (the test checks they are still the ones drawn) and R refits ``lm`` on
  each.

Tolerance 1e-9 relative on the estimate, the standard error and both
interval limits (observed 5e-15).

What this does and does not establish: the numbers the function returns
are OLS and its pairs bootstrap, exactly. It is not a comparison with an
implementation of the published estimator (a graph neural network learns
the network features there); none is public, and the function says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "dnc_gnn_did_R.json").read_text(encoding="utf-8"))
PANEL = pd.read_csv(_FIX / "dnc_gnn_did_panel.csv", float_precision="round_trip")
EMB = pd.read_csv(
    _FIX / "dnc_gnn_did_embedding.csv", float_precision="round_trip"
).set_index("id")
RESAMPLES = json.loads(
    (_FIX / "dnc_gnn_did_resamples.json").read_text(encoding="utf-8")
)
RTOL = 1e-9  # OLS normal equations against lm's QR; rounding only
Z = 1.959963984540054


def test_recorded_resamples_are_the_ones_the_seed_draws():
    for seed, draws in RESAMPLES.items():
        g = np.random.default_rng(int(seed))
        assert [g.choice(120, size=120, replace=True).tolist() for _ in draws] == draws
        assert len(draws) == 100


@pytest.mark.parametrize("seed", [0, 7])
@pytest.mark.parametrize("spec", ["plain", "embedding"])
def test_estimate_and_bootstrap_se_equal_lm(spec, seed):
    ref = REF[f"{spec}_seed{seed}"]
    res = sp.dnc_gnn_did(
        PANEL,
        y="y",
        treat="treat",
        time="time",
        id="id",
        nc_outcome=["nco"],
        nc_exposure=["nce"],
        embedding=EMB if spec == "embedding" else None,
        seed=seed,
    )
    assert res.n_obs == ref["n"] == 120
    assert res.estimate == pytest.approx(ref["estimate"], rel=RTOL)
    assert res.se == pytest.approx(ref["se_boot"], rel=RTOL)
    assert res.ci[0] == pytest.approx(ref["estimate"] - Z * ref["se_boot"], rel=RTOL)
    assert res.ci[1] == pytest.approx(ref["estimate"] + Z * ref["se_boot"], rel=RTOL)
    assert res.diagnostics["naive_dim"] == pytest.approx(REF["naive"], rel=RTOL)
    assert res.diagnostics["embedding_used"] is (spec == "embedding")
