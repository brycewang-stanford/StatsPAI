"""Families of sp.fit_distribution against R MASS::fitdistr."""

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

J = json.loads(
    (Path(__file__).parent / "_fixtures" / "fitdistr_mass.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("family", sorted(J["fit"]))
def test_family_equals_fitdistr(family):
    ref = J["fit"][family]
    m = sp.fit_distribution(J["data"][family], dist=family)
    assert m.loglik == pytest.approx(ref["loglik"], rel=1e-10)
    # fitdistr maximises with optim: its estimates carry the optimiser's
    # tolerance (about 1e-6) and its standard errors a numerical Hessian
    np.testing.assert_allclose(m.params, list(ref["estimate"].values()), rtol=3e-6)
    np.testing.assert_allclose(m.se, list(ref["sd"].values()), rtol=1e-5)


def test_maximum_is_not_below_fitdistr():
    for family, ref in J["fit"].items():
        m = sp.fit_distribution(J["data"][family], dist=family)
        assert m.loglik >= ref["loglik"] - 1e-9 * abs(ref["loglik"]), family
