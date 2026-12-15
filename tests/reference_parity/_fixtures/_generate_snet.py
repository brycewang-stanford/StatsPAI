"""catenets SNet at fixed weights, run as a black box, for
tests/reference_parity/test_snet_parity.py.

Needs torch and catenets (its data downloader is stubbed: not used).
Writes snet_catenets.json beside this file.
"""

import json
import sys
import types
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

sys.modules["gdown"] = types.ModuleType("gdown")
from catenets.models.torch import SNet  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)
n, k = 40, 4
X = rng.normal(size=(n, k)).round(4)
w = rng.integers(0, 2, n)
y = rng.normal(size=n).round(4)
m = SNet(
    k,
    n_layers_r=2,
    n_units_r=5,
    n_units_r_small=3,
    n_layers_out=1,
    n_units_out=4,
    n_layers_out_prop=1,
    n_units_out_prop=4,
    batch_norm=False,
    penalty_orthogonal=0.01,
    prop_loss_multiplier=0.0,
)
m.eval()
Xt, yt, wt = torch.tensor(X).float(), torch.tensor(y).float(), torch.tensor(w)
with torch.no_grad():
    y0, y1, p, _ = m._forward(Xt)
    loss = m.loss(y0, y1, p, torch.zeros(()), yt, wt)


def dump(module):
    return {a: v.numpy().astype(float).tolist() for a, v in module.state_dict().items()}


out = {
    "versions": {a: version(a) for a in ("catenets", "torch")},
    "X": X.tolist(),
    "y": y.tolist(),
    "w": w.tolist(),
    "weights": {
        "repr_c": dump(m._reps_c.model),
        "repr_o": dump(m._reps_o.model),
        "repr_mu0": dump(m._reps_mu0.model),
        "repr_mu1": dump(m._reps_mu1.model),
        "repr_w": dump(m._reps_prop.model),
        "head_0": dump(m._po_estimators[0].model),
        "head_1": dump(m._po_estimators[1].model),
        "head_w": dump(m._propensity_estimator.model),
    },
    "mu0": y0.numpy().astype(float).tolist(),
    "mu1": y1.numpy().astype(float).tolist(),
    "propensity": p[:, 1].numpy().astype(float).tolist(),
    "penalty": float(m._ortho_reg().detach()),
    "loss_without_propensity": float(loss),
}
Path(__file__).with_name("snet_catenets.json").write_text(
    json.dumps(out), encoding="utf-8"
)
