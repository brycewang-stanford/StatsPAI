"""Estimators that seed the global RNG must not leak the reseed to the caller.

Several back ends (NOTEARS structure learning, DeepIV, the neural-causal
models, the DML cross-fit engine) call ``np.random.seed(...)`` /
``torch.manual_seed(...)`` because the third-party libraries they wrap read
from the global RNG. The ``preserve_global_rng`` decorator snapshots and
restores the caller's global RNG state around those calls, so a user's own
``np.random`` stream is not silently reset mid-session (CLAUDE.md §7).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.utils._rng import preserve_global_rng


def test_decorator_restores_numpy_global_state():
    @preserve_global_rng
    def reseeds():
        np.random.seed(999)
        return np.random.rand()

    np.random.seed(0)
    expected_stream = [np.random.rand() for _ in range(3)]

    np.random.seed(0)
    _ = reseeds()  # internally reseeds to 999
    got_stream = [np.random.rand() for _ in range(3)]

    assert got_stream == expected_stream


def test_decorator_is_transparent_to_return_and_exceptions():
    @preserve_global_rng
    def boom():
        np.random.seed(1)
        raise ValueError("x")

    state_before = np.random.get_state()[1].copy()
    with pytest.raises(ValueError):
        boom()
    # State restored even though the wrapped call raised.
    assert np.array_equal(np.random.get_state()[1], state_before)


def test_notears_does_not_pollute_caller_rng():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 4)), columns=list("abcd"))
    X["b"] += 0.8 * X["a"]
    X["c"] += 0.7 * X["b"]

    np.random.seed(0)
    expected_next = [np.random.rand() for _ in range(2)]

    np.random.seed(0)
    sp.notears(X, random_state=7)
    got_next = [np.random.rand() for _ in range(2)]

    assert got_next == expected_next


def test_notears_determinism_unchanged():
    """Same random_state must still give byte-identical results (the isolation
    changes only the after-effect on the global stream, not the draws)."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(150, 4)), columns=list("abcd"))
    X["b"] += 0.8 * X["a"]
    r1 = sp.notears(X, random_state=3)
    r2 = sp.notears(X, random_state=3)
    assert str(r1) == str(r2)


# ---------------------------------------------------------------------------
# scikit-learn learners built without a random_state draw a seed from the
# global generator in fit(), even where the algorithm uses no randomness
# (cyclic coordinate descent, libsvm). The call then moves the caller's
# np.random stream, and which numbers the caller sees next depends on it.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rng_frame():
    rng = np.random.default_rng(0)
    n = 240
    x = rng.normal(size=(n, 5))
    z = rng.normal(size=(n, 4))
    d = x[:, 0] + rng.normal(size=n)
    e = z[:, 0] + 0.5 * rng.normal(size=n)
    frame = pd.DataFrame(x, columns=[f"x{j}" for j in range(5)])
    for j in range(4):
        frame[f"z{j}"] = z[:, j]
    frame["d"], frame["e"] = d, e
    frame["t"] = (d > 0).astype(int)
    frame["y"] = x[:, 0] + 0.5 * d + 0.3 * e + rng.normal(size=n)
    frame["id"] = np.repeat(np.arange(n // 4), 4)
    frame["time"] = np.tile(np.arange(4), n // 4)
    return frame


_X = [f"x{j}" for j in range(5)]
_Z = [f"z{j}" for j in range(4)]

_CALLS = {
    "dml": lambda f: sp.dml(f, y="y", treat="d", covariates=_X, model="plr"),
    "dml_irm": lambda f: sp.dml(f, y="y", treat="t", covariates=_X, model="irm"),
    "dml_model_averaging": lambda f: sp.dml_model_averaging(
        f, y="y", treat="d", covariates=_X
    ),
    "tmle": lambda f: sp.tmle(f, y="y", treat="t", covariates=_X),
    "super_learner": lambda f: sp.super_learner(f[_X].to_numpy(), f["y"].to_numpy()),
    "residual_balance": lambda f: sp.residual_balance(f, "y", "t", _X),
    "residual_balance_elnet": lambda f: sp.residual_balance(
        f, "y", "t", _X, outcome_model="elnet"
    ),
    "shrinkage": lambda f: sp.shrinkage(f, "y", _X, method="lasso"),
    "lasso_iv": lambda f: sp.lasso_iv(f, y="y", x_endog=["e"], z=_Z, penalty="bic"),
    "svm_classes": lambda f: sp.svm(f, "t", _X[:2]),
    "svm_regression": lambda f: sp.svm(f, "y", _X[:2]),
    "matchit": lambda f: sp.match(f, y="y", treat="t", covariates=_X),
    "causal_forest": lambda f: sp.causal_forest(
        "y ~ t | x0 + x1", data=f, n_estimators=20
    ),
    "rdrandinf": lambda f: sp.rdrandinf(f, y="y", x="x0", wl=-0.5, wr=0.5, n_perms=50),
    "factor": lambda f: sp.factor(f[_X + _Z], n_factors=1, method="ml", n_starts=5),
}


@pytest.mark.parametrize("name", sorted(_CALLS))
def test_estimators_leave_the_global_generator_alone(name, rng_frame):
    np.random.seed(20)
    before = np.random.get_state()
    _CALLS[name](rng_frame)
    after = np.random.get_state()
    assert before[2:] == after[2:]
    assert np.array_equal(before[1], after[1])


def _takes_random_state():
    import inspect

    from sklearn.utils import all_estimators

    names = {
        name
        for name, cls in all_estimators()
        if "random_state" in inspect.signature(cls.__init__).parameters
    }
    # libsvm wrappers without the argument still draw one: set the attribute
    return names | {"enet_path"}


def test_source_builds_no_learner_without_a_random_state():
    """Every scikit-learn learner StatsPAI builds itself states its seed.

    A learner the caller passes in is the caller's business and is not
    touched. ``**kwargs`` calls are accepted: the seed may be inside, and the
    runtime test above covers what it does.
    """
    import ast
    from pathlib import Path

    learners = _takes_random_state()
    package = Path(sp.__file__).parent
    missing = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name not in learners:
                continue
            keywords = {k.arg for k in node.keywords}
            if not keywords & {"random_state", None}:
                missing.append(f"{path.relative_to(package)}:{node.lineno} {name}")
    assert not missing, "\n".join(missing)
