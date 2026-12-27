"""Training options of ``sp.snet`` (needs torch).

Training is random, so there is no number to compare with ``catenets``; the
architecture and the objective are (``test_snet_parity.py``). Here every option
of the training is checked for doing what it says, on consequences that are
known: Adam moves a weight by the learning rate per step while the gradient
keeps its sign, and a large weight decay fixes that sign.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

torch = pytest.importorskip("torch")

from statspai.neural_causal.snet import _build, _forward, _loss  # noqa: E402

COV = ["a", "b", "c"]
SMALL = dict(repr_layers=(6,), private_layers=(4,), head_layers=(5,), n_bootstrap=5)


def _data(n=100, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    d = rng.binomial(1, 0.5, n)
    y = X[:, 0] + d * (1 + X[:, 1]) + rng.normal(size=n)
    return pd.DataFrame(X, columns=COV).assign(d=d, y=y)


def _fit(data, **options):
    return sp.snet(data, "y", "d", COV, **{**SMALL, **options})


def _net(fit):
    return fit._effect_fn.__self__.net


def _moved(fit, seed=42):
    """Weights at the start and their total movement."""
    torch.manual_seed(seed)
    start = _build(3, (6,), (4,), (5,), 0.0).state_dict()
    end = _net(fit).state_dict()
    pairs = [
        (start[k].numpy().ravel(), end[k].cpu().numpy().ravel())
        for k in start
        if k.endswith("weight")
    ]
    w = np.concatenate([a for a, _ in pairs])
    return w, np.concatenate([b for _, b in pairs]) - w


@pytest.mark.parametrize("rate, batch, epochs, share", [
    (1e-3, 1000, 1, 0.2),
    (4e-3, 1000, 1, 0.2),
    (1e-3, 16, 1, 0.2),
    (1e-3, 16, 3, 0.2),
    (1e-3, 16, 1, 0.4),
])  # fmt: skip
def test_steps_of_adam(rate, batch, epochs, share):
    """Total movement = learning rate times the number of batches: the rows
    not held out over ``batch_size``, once per epoch."""
    fit = _fit(
        _data(), learning_rate=rate, batch_size=batch, epochs=epochs, dropout=0.0,
        weight_decay=1e6, validation_fraction=share, early_stopping=False,
    )  # fmt: skip
    w, move = _moved(fit)
    steps = epochs * int(np.ceil(100 * (1 - share) / batch))
    far = np.abs(w) > 3 * rate * steps  # those that cannot cross zero
    assert far.sum() > 100
    # single precision and Adam's epsilon
    np.testing.assert_allclose(move[far], -rate * steps * np.sign(w[far]), rtol=2e-2)
    assert len(fit.model_info["loss_history"]) == epochs


def test_weight_decay_pulls_the_weights_in():
    size = [
        np.abs(np.add(*_moved(_fit(_data(), epochs=40, weight_decay=k, dropout=0.0))))
        .mean()
        for k in (0.0, 0.1, 10.0)
    ]  # fmt: skip
    assert size[0] > size[1] > size[2]


def test_early_stopping_patience_and_smallest_gain():
    d = _data()
    # only the first epoch can beat infinity by more than min_delta
    for patience in (3, 6):
        fit = _fit(d, epochs=30, patience=patience, min_delta=1e9)
        assert len(fit.model_info["loss_history"]) == patience + 1
        # and it is the epoch the network goes back to
        first = _fit(d, epochs=1)
        np.testing.assert_array_equal(fit.model_info["cate"], first.model_info["cate"])
    free = _fit(d, epochs=30, patience=3, min_delta=1e9, early_stopping=False)
    assert len(free.model_info["loss_history"]) == 30
    easy = _fit(d, epochs=30, patience=3, min_delta=0.0)
    assert len(easy.model_info["loss_history"]) > 4


def test_validation_share_and_dropout():
    d = _data()
    none = _fit(d, epochs=3, validation_fraction=0.0)
    assert all(row["val_loss"] is None for row in none.model_info["loss_history"])
    some = _fit(d, epochs=3, validation_fraction=0.3)
    assert all(row["val_loss"] is not None for row in some.model_info["loss_history"])
    for rate in (0.0, 0.35):
        found = {
            m.p for m in _net(_fit(d, epochs=1, dropout=rate)).modules()
            if isinstance(m, torch.nn.Dropout)
        }  # fmt: skip
        assert found == ({rate} if rate else set())


def test_the_two_bootstraps():
    d = _data(200)
    fit = _fit(d, epochs=5, n_bootstrap=4000)
    cate = fit.model_info["cate"]
    # resampling a fixed vector: sd / sqrt(n), four Monte Carlo errors
    want = cate.std() / np.sqrt(len(cate))
    assert fit.se == pytest.approx(want, rel=4 / np.sqrt(2 * 4000))
    assert not fit.model_info["se_valid_for_ate"]
    again = _fit(d, epochs=5, refit_bootstrap=6)
    assert again.estimate == fit.estimate
    assert again.model_info["se_valid_for_ate"]
    assert again.se > fit.se


def test_propensity_weight_scales_the_cross_entropy():
    """The propensity itself is compared with ``catenets``."""
    torch.manual_seed(1)
    net = _build(3, (6,), (4,), (5,), 0.0).double()
    d = _data()
    x, y, w = (
        torch.tensor(d[c].to_numpy(float), dtype=torch.float64) for c in (COV, "y", "d")
    )
    with torch.no_grad():
        p = torch.sigmoid(_forward(net, x)[2])
        entropy = -(w * torch.log(p) + (1 - w) * torch.log(1 - p)).mean()
        base = _loss(net, x, y, w, 0.0, 0.01)
        for k in (0.5, 3.0):
            for ours, zero in zip(_loss(net, x, y, w, k, 0.01), base):
                assert float(ours - zero) == pytest.approx(float(k * entropy), rel=1e-9)
