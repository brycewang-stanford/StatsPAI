"""``sp.staggered_cs`` / ``sp.staggered_sa``: event study and Fisher test.

Fixture: ``_fixtures/_generate_opt27_did_staggered_R.R`` (R ``staggered``
1.2.2). The Fisher p-value is held to ``sp.staggered_rollout``, whose
estimates ``test_staggered_extended_parity.py`` replays on R's permutations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_did_staggered_R.json").read_text(encoding="utf-8"))
KEYS = dict(y="y", i="unit", t="time", g="first_treat")
CASES = [(w, e, s) for w in ("cs", "sa") for e in range(3) for s in ("se", "neyman")]


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FX / "staggered_rollout_panel.csv")


@pytest.mark.parametrize("which,event,kind", CASES)
def test_wrapper_event_study_matches_r(panel, which, event, kind):
    ref = R[which][str(event)]
    fit = getattr(sp, f"staggered_{which}")(
        panel,
        **KEYS,
        estimand="eventstudy",
        event_time=event,
        se_type="adjusted" if kind == "se" else "neyman",
    )
    assert fit.estimate == pytest.approx(ref["estimate"], rel=1e-10)
    want = ref["se" if kind == "se" else "se_neyman"]
    assert fit.se == pytest.approx(want, rel=1e-10)


@pytest.mark.parametrize("which", ["cs", "sa"])
def test_wrapper_fisher_is_that_of_the_plug_in(panel, which):
    options = dict(fisher=True, n_fisher=60, random_state=4, **KEYS)
    a = getattr(sp, f"staggered_{which}")(panel, **options)
    b = sp.staggered_rollout(
        panel, efficient=False, use_last_treated_only=which == "sa", **options
    )
    assert a.estimate == pytest.approx(b.estimate, rel=1e-12)
    fisher = {k: v for k, v in a.model_info.items() if "fisher" in k}
    assert fisher and fisher == {k: b.model_info[k] for k in fisher}
