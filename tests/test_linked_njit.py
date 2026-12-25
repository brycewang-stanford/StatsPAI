"""The disk cache of the compiled Bayesian kernels is found again.

Kernels that took compiled helpers as arguments had a new cache key in every
process: each session of ``sp.bart`` compiled for seconds, left another file
behind, and after some dozens of sessions reading the index could raise
``ReferenceError: underlying object has vanished`` for good.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import statspai as sp

pytest.importorskip("numba")

FITS = """
import warnings
warnings.simplefilter("ignore")
import numpy as np, pandas as pd, statspai as sp
rng = np.random.default_rng(0)
df = pd.DataFrame(rng.normal(size=(60, 2)), columns=["x", "y"])
kw = dict(draws=20, burnin=5, seed=1)
sp.bart("y ~ x", df, n_trees=5, **kw)
sp.bayes_mixture("y ~ x", df, **kw)
sp.bayes_mvn_mixture(df, **kw)
c = pd.DataFrame({"case": np.repeat(np.arange(30), 2), "p": rng.normal(size=60)})
c["alt"] = np.tile(["a", "b"], 30)
c["buy"] = (c["p"] == c.groupby("case")["p"].transform("max")).astype(int)
sp.bayes_mixlogit(c, "buy", "case", x_random=["p"], alt="alt", **kw)
"""


def _run(cache: Path) -> set:
    src = str(Path(sp.__file__).resolve().parents[1])
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache), PYTHONPATH=src)
    subprocess.run([sys.executable, "-c", FITS], env=env, check=True, timeout=600)
    return {p.relative_to(cache).as_posix() for p in cache.rglob("*.nb[ci]")}


def test_a_second_process_finds_the_compiled_kernels(tmp_path):
    first = _run(tmp_path)
    if not first:
        pytest.skip("numba writes no cache here")
    assert {"trees", "mixture", "_mvn_core", "_mixlogit_core"} <= {
        name.split("/")[-1].split(".")[0] for name in first
    }
    # a compiled function in a key is what made it new in every process
    for index in tmp_path.rglob("*.nbi"):
        assert b"Dispatcher" not in index.read_bytes(), index.name
    assert _run(tmp_path) == first


def test_linked_kernels_equal_the_plain_functions():
    import numpy as np

    from statspai.core._linked_njit import linked_njit
    from statspai.mcmc import trees

    names = (trees._bounds, trees._n_splittable)
    fast = linked_njit(*names)["_n_splittable"]
    var = np.array([1, 0, -1, -1, -1, -2, -2], dtype=np.int64)
    cut = np.array([2, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    ncut = np.array([1, 5, 3], dtype=np.int64)
    for node in range(5):
        want = trees._n_splittable(var, cut, node, ncut)
        assert fast(var, cut, node, ncut) == want
    # node 3 lies left of a cut on variable 0, which has no other cut
    assert trees._n_splittable(var, cut, 3, ncut) < trees._n_splittable(
        var, cut, 0, ncut
    )
