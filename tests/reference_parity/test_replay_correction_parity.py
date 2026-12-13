"""``sp.replay_correction`` against the authors' R code.

Reference: ``replay_estimate`` and ``replay_interval_lr`` in the replication
package of Gunsilius, Van Dijcke and Wüthrich [@gunsilius2026inference],
run by ``_generate_replay_correction_R.R``. Both searches bisect [0, 1], so
the interval ends are dyadic numbers and agree exactly, or differ by a grid
step of about 1e-5 if a cell is decided differently.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

FIXTURE = Path(__file__).parent / "_fixtures" / "replay_correction_R.json"
ROWS = json.loads(FIXTURE.read_text(encoding="utf-8"))["rows"]


@pytest.mark.parametrize(
    "row",
    ROWS,
    ids=lambda r: f"{r['pvalue']:.4g}-{r['tail_matches']}-{r['body_matches']}-{r['alpha']}",
)
def test_matches_the_authors_code(row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.replay_correction(
            row["pvalue"],
            row["tail_matches"],
            row["tail_replays"],
            row["body_matches"],
            row["body_replays"],
            alpha=row["alpha"],
        )
    assert out.ci == pytest.approx((row["lower"], row["upper"]), rel=1e-6, abs=1e-12)
    if row["tail_matches"] == 0:
        # The R function returns 0 here and the paper reports only the bound.
        assert row["p"] == 0 and np.isnan(out.p_value)
        assert out.status == "no_tail_match"
    else:
        assert out.p_value == pytest.approx(row["p"], rel=1e-12)


def test_published_minimum_wage_and_immigration_values():
    wage = sp.replay_correction(0.02516931664290065, 143, 1135, 133, 1850)
    assert (round(wage.p_value, 3), round(wage.upper_bound, 3)) == (0.043, 0.052)
    issp = sp.replay_correction(0.0123, 79, 500, 32, 500)
    assert (round(issp.p_value, 3), round(issp.upper_bound, 3)) == (0.030, 0.042)
