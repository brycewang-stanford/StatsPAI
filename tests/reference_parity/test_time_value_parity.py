"""sp.irr, sp.npv, sp.mirr and the annuity functions against
numpy-financial 1.0.0."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

J = json.loads(
    (Path(__file__).parent / "_fixtures" / "time_value_npf.json").read_text(
        encoding="utf-8"
    )
)


def test_cash_flow_functions():
    for (flows, irr), mirr, npv in zip(J["irr"], J["mirr"], J["npv"]):
        assert sp.npv(0.06, flows) == pytest.approx(npv, rel=1e-10, abs=1e-9)
        assert sp.mirr(flows, 0.07, 0.11) == pytest.approx(mirr, rel=1e-11)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # several rates in some sets
            ours = sp.irr(flows)
        if irr is None:
            assert np.isnan(ours)
        else:
            assert ours == pytest.approx(irr, abs=1e-9)


def test_annuity_functions():
    for d in J["ann"]:
        r, n, pv, fv, w = d["rate"], d["n"], d["pv"], d["fv"], d["when"]

        def close(a, b):
            assert a == pytest.approx(b, rel=1e-9, abs=1e-9)

        close(sp.pmt(r, n, pv, fv, w), d["pmt"])
        close(sp.fv(r, n, 0.9 * d["pmt"], pv, w), d["fv_"])
        close(sp.pv(r, n, d["pmt"], fv, w), d["pv_"])
        close(sp.nper(r, d["pmt"], pv, fv, w), d["nper"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a second, negative rate
            close(sp.interest_rate(n, d["pmt"], pv, fv, w), r)
        close(sp.ipmt(r, d["per"], n, pv, fv, w), d["ipmt"])
        close(sp.ppmt(r, d["per"], n, pv, fv, w), d["ppmt"])
