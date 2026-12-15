"""sp.snet against catenets 0.2.4 at equal weights (needs torch).

Reference numbers: _fixtures/_generate_snet.py. Training is random in both,
so what can be equal is compared: the architecture, through the outputs,
and the objective.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from statspai.neural_causal.snet import (  # noqa: E402
    _build,
    _forward,
    _loss,
    _orthogonality,
)

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "snet_catenets.json").read_text(
        encoding="utf-8"
    )
)


@pytest.fixture(scope="module")
def net():
    # double precision: what is left is the single precision of the reference
    m = _build(4, (5, 5), (3, 3), (4,), 0.0).double()
    for part, weights in REF["weights"].items():
        state = {k: torch.tensor(v, dtype=torch.float64) for k, v in weights.items()}
        if part == "head_w":
            # catenets has a two-class softmax, sp.snet the logit of class 1
            for k in ("2.weight", "2.bias"):
                state[k] = state[k][1:] - state[k][:1]
        m[part].load_state_dict(state)
    return m.eval()


def tensors():
    return [torch.tensor(REF[k], dtype=torch.float64) for k in ("X", "y", "w")]


def test_outputs(net):
    X, _, _ = tensors()
    with torch.no_grad():
        y0, y1, logit = _forward(net, X)
    np.testing.assert_allclose(y0, REF["mu0"], atol=1e-6)
    np.testing.assert_allclose(y1, REF["mu1"], atol=1e-6)
    np.testing.assert_allclose(torch.sigmoid(logit), REF["propensity"], atol=1e-6)


def test_objective(net):
    X, y, w = tensors()
    with torch.no_grad():
        assert 0.01 * float(_orthogonality(net)) == pytest.approx(
            REF["penalty"], rel=1e-6
        )
        total, _ = _loss(net, X, y, w, 0.0, 0.01)
    assert float(total) == pytest.approx(REF["loss_without_propensity"], rel=1e-6)
