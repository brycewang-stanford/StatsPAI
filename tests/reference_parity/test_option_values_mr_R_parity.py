"""``sp.mr_leave_one_out(model=)`` against MendelianRandomization and
``sp.mr_steiger(eaf=)`` against TwoSampleMR
(``_fixtures/_generate_option_values_mr_R.R``)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_mr_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_mr.csv")


@pytest.mark.parametrize("model", ["default", "fixed", "random"])
def test_leave_one_out_model(d, model):
    got = sp.mr_leave_one_out(d.bx, d.by, d.sy, model=model).table
    ref = R["leave_one_out"][model]
    for ours, theirs in [
        ("estimate", "estimate"),
        ("se", "se"),
        ("ci_lower", "lower"),
        ("ci_upper", "upper"),
    ]:
        np.testing.assert_allclose(got[ours], ref[theirs], rtol=1e-10)


def test_steiger_from_allele_frequencies(d):
    got = sp.mr_steiger(d.bx, d.sx, d.nx, d.by, d.sy, d.ny, eaf=d.eaf)
    ref = R["steiger"]
    assert got.r2_exposure == pytest.approx(ref["r2_exp"], rel=1e-12)
    assert got.r2_outcome == pytest.approx(ref["r2_out"], rel=1e-12)
    assert got.steiger_pvalue == pytest.approx(ref["p"], rel=1e-8)
    assert got.correct_direction == ref["direction"]
