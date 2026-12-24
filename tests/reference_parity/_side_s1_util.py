"""Helpers for the ``test_side_s1_*`` files (second reference program)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

FIX = Path(__file__).parent / "_fixtures"


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def close(got, ref, rtol=1e-6, atol=1e-8):
    """``|got - ref| <= rtol |ref|``, or ``<= atol`` for references near zero.

    ``atol`` applies only where ``|ref| < 1e-2``, so it never loosens the
    relative budget of an ordinary number.
    """
    got = np.asarray(got, dtype=float)
    ref = np.asarray(ref, dtype=float)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert np.all(np.isfinite(ref)), "reference has a missing value"
    gap = np.abs(got - ref)
    ok = gap <= rtol * np.abs(ref)
    ok |= (np.abs(ref) < 1e-2) & (gap <= atol)
    _record(gap, ref, atol)
    assert np.all(ok), (
        f"largest gap {np.max(gap):.3e}, relative "
        f"{np.max(gap / np.maximum(np.abs(ref), 1e-300)):.3e}"
    )


def _record(gap, ref, atol):
    """Append the largest relative gap to ``$SIDE_S1_LOG`` when it is set."""
    path = os.environ.get("SIDE_S1_LOG")
    if not path:
        return
    small = (np.abs(ref) < 1e-2) & (gap <= atol)
    rel = np.where(small, 0.0, gap / np.maximum(np.abs(ref), 1e-300))
    test = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{test}\t{float(np.max(rel, initial=0.0)):.3e}\n")
