"""``sp.spatial_treatment``: ring kernels, location weights, coordinates.

Reference: composed in R (``_fixtures/_generate_opt27_spatial_treatment.R``) from
``s2`` distances and ``weighted.mean`` over the pairs of the ring estimator. The
author's own code (``test_spatial_treatment_R_parity.py``) has only the 0/1 rings
and Euclidean distances. The variance under general ring weights is checked
against the enumeration of every assignment in ``tests/test_spatial_treatment*.py``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "opt27_spatial_treatment_R.json").read_text(encoding="utf-8"))
UNITS = pd.read_csv(FX / "spatial_treatment_units.csv")
LOCS = pd.read_csv(FX / "spatial_treatment_locations.csv")


@pytest.mark.parametrize("key", [k for k in REF if k != "s2"])
def test_ring_means(key):
    design, metric, kernel, each = key.split(".")
    u = UNITS[UNITS.design == int(design)]
    loc = LOCS[LOCS.design == int(design)].rename(columns={"x": "lat", "y": "lon"})
    great_circle = metric != "euclidean"
    fit = sp.spatial_treatment(
        u,
        "Y",
        ["x", "y"],
        loc,
        treat="W",
        propensity="p",
        location_coords=["lat", "lon"],
        bins=np.array([0, 0.05, 0.10, 0.15]) * (111 if great_circle else 1),
        kernel=kernel,
        location_weights=each == "TRUE",
        metric="haversine" if great_circle else "euclidean",
        distance_unit=metric if great_circle else "km",
        n_perm=0,
    )
    np.testing.assert_allclose(fit.table.estimate, REF[key], rtol=1e-9)
