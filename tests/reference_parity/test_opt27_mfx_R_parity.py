"""The marginaleffects-style functions after weighted fits, against R.

``wts=True`` (average with the weights of the fit) and ``wts=False`` in
``predictions``, ``avg_predictions``, ``comparisons``, ``avg_comparisons``,
``slopes`` and ``avg_slopes``, with each named change of ``variables=``,
counterfactual predictions and groups. R marginaleffects 0.32.0 on ``lm`` and
``glm`` fits with ``weights =``; the same variance matrix on both sides (HC1,
clustered, maximum likelihood, robust). Reference values:
``_fixtures/_generate_opt27_mfx.R``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "opt27_mfx_R.json").read_text(encoding="utf-8"))
CASES = [(k, t) for k in sorted(R) if k != "marginaleffects" for t in R[k]]


@pytest.fixture(scope="module")
def fits():
    d = pd.read_csv(HERE / "opt27_np.csv")
    d["up"] = (d["y"] > 1).astype(int)
    d["cnt"] = np.maximum(np.floor(2 * d["m"]), 0)
    d["dd"] = (d["o"] > 0).astype(int)
    d = d.dropna(subset=["y", "a", "w", "u", "z", "wt", "g"])
    # labels that are not 0..n-1
    d.index = np.arange(len(d))[::-1] * 3 + 5
    ols, logit = "y ~ a*w + I(w**2) + C(u) + dd", "up ~ a*w + C(u) + dd"
    tight = dict(weights="wt", tol=1e-13)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield {  # a fit does not keep its data alive; this frame does
            "lm": sp.regress(ols, d, weights="wt", vce="robust"),
            "lmcl": sp.regress(ols, d, weights="wt", cluster="g"),
            "logit": sp.logit(logit, d, **tight),
            "logit_robust": sp.logit(logit, d, vce="robust", **tight),
            "poisson": sp.poisson("cnt ~ a + z*w + C(u)", d, **tight),
        }


def run(fit, table, wts):
    kw = dict(wts=wts)
    fun, _, how = table.partition("_")
    if table in ("avg_predictions", "avg_slopes", "slopes", "predictions"):
        return getattr(sp, table)(fit, *(["w"] if "slopes" in table else []), **kw)
    if table in ("predictions_by", "slopes_by"):
        return getattr(sp, fun)(
            fit, **({"variables": "w"} if fun == "slopes" else {}), by="u", **kw
        )
    if table == "counterfactual":
        return sp.avg_predictions(fit, variables={"dd": [0, 1]}, **kw)
    if table == "counterfactual_u":
        return sp.avg_predictions(fit, variables="u", **kw)
    var = "u" if how in ("reference", "sequential", "pairwise") else "w"
    if fun == "avg":
        return sp.avg_comparisons(fit, {var: how}, **kw)
    return sp.comparisons(fit, {var: how}, **({"by": "u"} if fun == "by" else {}), **kw)


@pytest.mark.parametrize("key,table", CASES)
def test_weighted_fit(fits, key, table):
    model, _, weights = key.rpartition("_")
    want = pd.DataFrame(R[key][table])
    got = run(fits[model], table, weights == "weighted")
    if "u" in want and "u" in got and len(got) == len(want):
        want = want.astype({"u": float}).sort_values("u")
        got = got.astype({"u": float}).sort_values("u")
        assert got["u"].tolist() == want["u"].tolist()
    elif "contrast" in want and len(got) == len(want) and len(want) > 1:
        clean = lambda s: s.str.replace(r"\.0|\s|[()]", "", regex=True)  # noqa: E731
        want = want.assign(contrast=clean(want["contrast"])).sort_values("contrast")
        got = got.assign(contrast=clean(got["contrast"])).sort_values("contrast")
        assert got["contrast"].tolist() == want["contrast"].tolist()
    got = got.iloc[: len(want)]
    for ours, theirs in (
        ("estimate", "estimate"),
        ("std_error", "std.error"),
        ("conf_low", "conf.low"),
        ("conf_high", "conf.high"),
    ):
        if theirs in want:
            np.testing.assert_allclose(
                got[ours].to_numpy(float),
                want[theirs].to_numpy(float),
                1e-7,
                1e-9,
                err_msg=ours,
            )


def test_wts_none_is_unweighted_and_true_needs_weights(fits):
    d = pd.read_csv(HERE / "opt27_np.csv").dropna()
    plain = sp.regress("y ~ w", d)
    for fun, args in (
        (sp.avg_predictions, ()),
        (sp.avg_comparisons, ("w",)),
        (sp.avg_slopes, ("w",)),
    ):
        none, no = (fun(fits["lm"], *args, wts=k) for k in (None, False))
        pd.testing.assert_frame_equal(none, no)
        with pytest.raises(MethodIncompatibility, match="wts=True"):
            fun(plain, *args, wts=True)
