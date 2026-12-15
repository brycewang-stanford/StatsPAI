"""``sp.rosenbaum_mstat`` against R sensitivitymult, sensitivitymw,
sensitivitymv and sensitivityfull (Rosenbaum's own packages)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "rosenbaum_mstat_R.json").read_text(encoding="utf-8"))
COLS = ["pvalue", "deviate", "statistic", "expectation", "variance"]


def _fit(design, **kw):
    data = pd.read_csv(FIX / "rosenbaum_mstat_data.csv")
    return sp.rosenbaum_mstat(data[data.design == design], "y", "z", "mset", **kw)


def _close(res, ref, rel=1e-10):
    ours = res.detail.loc[0, COLS].to_numpy(dtype=float)
    assert ours == pytest.approx(np.array(ref), rel=rel, abs=1e-12)


@pytest.mark.parametrize(
    "key, kw",
    [
        ("plain", {}),
        ("g2", dict(gamma=2)),
        ("inner", dict(gamma=2, inner=0.5, trim=2.5)),
        ("lam", dict(gamma=1.5, trim=1, scale_quantile=0.9)),
        ("tont", dict(gamma=1.5, trim=np.inf, average="treated")),
        ("raw", dict(gamma=1.5, trim=np.inf)),
        ("tau", dict(gamma=1.5, tau=0.3)),
    ],
)
def test_senm(key, kw):
    _close(_fit("sets", **kw), REF["senm"][key])


def test_senm_less():
    """R reports the statistic of -y; here it keeps the sign of y."""
    res = _fit("sets", gamma=1.5, tau=2, alternative="less")
    ref = REF["senm"]["less"]
    _close(res, [ref[0], -ref[1], -ref[2], -ref[3], ref[4]])


@pytest.mark.parametrize(
    "key, kw",
    [
        ("g1", dict(alternative="two-sided")),
        ("inner", dict(alternative="two-sided", gamma=1.5, inner=0.5)),
        ("upper", dict(alternative="greater", gamma=1.5)),
        ("lower", dict(alternative="less", gamma=1.5)),
    ],
)
def test_senmci(key, kw):
    res = _fit("sets", ci=True, **kw)
    ref = REF["ci"][key]
    # R's uniroot stops at 1.2e-4; here the root is bisected to 1e-11
    assert res.estimate == pytest.approx(ref["estimate"], abs=1.3e-4)
    assert res.conf_int == pytest.approx([float(v) for v in ref["ci"]], abs=1.3e-4)


@pytest.mark.parametrize(
    "key, kw",
    [
        ("h", {}),
        ("w", dict(phi=(20, 12, 20))),
        ("f", dict(phi=(20, 14, 20))),
        ("s", dict(phi=(20, 16, 20))),
        ("l", dict(phi=(20, 12, 19))),
        ("q", dict(phi="quade")),
        ("t", dict(trim=np.inf)),
    ],
)
def test_senmw(key, kw):
    """The constant of the block weights differs, the test does not."""
    row = _fit("triples", gamma=1.8, **kw).detail.loc[0, COLS].to_numpy(dtype=float)
    ref = np.array(REF["senmw"][key])
    c = row[2] / ref[2]
    assert row[:2] == pytest.approx(ref[:2], rel=1e-10)
    assert row[3:] == pytest.approx([c * ref[3], c**2 * ref[4]], rel=1e-10)


def test_senmv():
    _close(_fit("triples", gamma=1.8, trim=2.5), REF["senmv"])


@pytest.mark.parametrize("key, kw", [("g1", {}), ("g2", dict(gamma=1.6, inner=0.2))])
def test_full_matching_is_senfm(key, kw):
    _close(_fit("full", **kw), REF["senfm"][key])
