"""The neural estimators do not depend on the origin of their variables.

``sp.tarnet``, ``sp.cfrnet``, ``sp.dragonnet`` and ``sp.deepiv`` standardise
the outcome, the covariates and (Deep IV) the treatment and instruments
before training, so adding a constant to any of them must leave the
estimated effect where it was. Until 1.60.0 the variables were cast to
single precision *before* they were centred. Single precision keeps 24
bits, so a variable near 1e7 was rounded to whole numbers first, and the
estimate moved with the origin: on a design with a true effect of 1,
adding 1e7 to the outcome moved ``sp.dragonnet`` from 0.994 to 1.045 and
``sp.deepiv`` from 1.28 to 1.10; adding it to a covariate moved
``sp.tarnet`` from 0.991 to 1.034.

The design makes the identity exact instead of approximate. Every value is
a multiple of 1/64 and there are 512 rows, so sums, means and deviations
from the mean are computed without rounding in double precision, with or
without a shift of 2**24. The standardised inputs handed to the network
are then the same bits in both runs, and the same seed trains the same
network. In single precision 2**24 + k/64 is not representable (the
spacing there is 2), which is what the old code tripped over.

No reference implementation exists for these estimators (see
``scripts/parity_ceiling/dec20_mlcausal2.json``); this is an identity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

SHIFT = float(2**24)


def _dyadic(values: np.ndarray) -> np.ndarray:
    return np.round(values * 64.0) / 64.0


@pytest.fixture(scope="module")
def binary_design() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 512
    x1, x2 = rng.normal(size=(2, n))
    d = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.8 * x1)))
    y = 1 + x1 + 0.5 * x2 + (1.0 + 0.5 * x2) * d + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": _dyadic(y), "d": d, "x1": _dyadic(x1), "x2": _dyadic(x2)})


def test_single_precision_cannot_hold_the_shifted_values(binary_design):
    """The premise: the shift is exact in double and lossy in single."""
    shifted = binary_design["y"].to_numpy() + SHIFT
    np.testing.assert_array_equal(shifted - SHIFT, binary_design["y"].to_numpy())
    lossy = shifted.astype(np.float32).astype(np.float64) - SHIFT
    assert np.abs(lossy - binary_design["y"].to_numpy()).max() >= 0.5


@pytest.mark.parametrize("name", ["tarnet", "cfrnet", "dragonnet"])
@pytest.mark.parametrize("column", ["y", "x1"])
def test_outcome_networks_ignore_the_origin(binary_design, name, column):
    pytest.importorskip("torch")
    kw = dict(y="y", treat="d", covariates=["x1", "x2"], epochs=8, n_bootstrap=20)
    moved = binary_design.copy()
    moved[column] = moved[column] + SHIFT
    base = getattr(sp, name)(binary_design, **kw)
    other = getattr(sp, name)(moved, **kw)
    # Same standardised inputs, same seed, same network. What is left is
    # the rounding of mu * sd + mean at a level of 1.7e7 (4e-9 per unit).
    assert other.estimate == pytest.approx(base.estimate, abs=1e-6)
    assert other.se == pytest.approx(base.se, abs=1e-6)
    np.testing.assert_allclose(
        other.model_info["cate"], base.model_info["cate"], rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("column", ["y", "t"])
def test_deepiv_ignores_the_origin(column):
    pytest.importorskip("torch")
    rng = np.random.default_rng(12)
    n = 512
    x1, z, u = rng.normal(size=(3, n))
    t = 0.8 * z + 0.5 * u + rng.normal(0, 0.5, n)
    y = 1 + 1.5 * t + 0.5 * x1 + u + rng.normal(0, 0.5, n)
    df = pd.DataFrame(
        {"y": _dyadic(y), "t": _dyadic(t), "z": _dyadic(z), "x1": _dyadic(x1)}
    )
    kw = dict(
        y="y",
        treat="t",
        instruments=["z"],
        covariates=["x1"],
        first_stage_epochs=5,
        second_stage_epochs=5,
        random_state=1,
    )
    moved = df.copy()
    moved[column] = moved[column] + SHIFT
    base, other = sp.deepiv(df, **kw), sp.deepiv(moved, **kw)
    # the effect is (h(t1, x) - h(t0, x)) * sd(y): no level enters it
    assert other.estimate == pytest.approx(base.estimate, rel=1e-9)
    assert other.se == pytest.approx(base.se, rel=1e-9)
