"""sp.xtabond: _cons of difference GMM, small=, artests=, sigma2_divisor=.

References: Stata 18 ``xtabond`` (its default model has a constant) and SSC
``xtabond2``, both run as black boxes on ``dynpanel_abdata.csv`` by
``_fixtures/_generate_xtabond_options_stata.do``.
"""

import pathlib
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(xtabond=lambda fit, *a, **k: fit.model_info.get("df_inference"))

FIX = pathlib.Path(__file__).parent / "_fixtures"
DUMMIES = [f"d{j}" for j in range(1978, 1985)]


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIX / "dynpanel_abdata.csv")
    for j in range(1978, 1985):
        d[f"d{j}"] = (d["year"] == j).astype(float)
    return d


@pytest.fixture(scope="module")
def stata():
    out = defaultdict(dict)
    text = (FIX / "xtabond_options_stata.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        spec, key, value = line.split()
        out[spec][key] = float(value)
    return out


BASE = dict(y="n", x=["w", "k"], id="id", time="year", artests=3)
SPECS = {
    "cons_onestep": dict(constant=True, robust=False),
    "cons_robust": dict(constant=True),
    "cons_twostep": dict(constant=True, lags=2, twostep=True),
    "cons_dummies": dict(constant=True, x=["w", "k", *DUMMIES]),
    "cons_pre": dict(constant=True, x=["w"], predetermined=["k"]),
    "x2": dict(robust=False, sigma2_divisor="n"),
    "x2_small": dict(robust=False, small=True, sigma2_divisor="n"),
    "x2_robust_small": dict(small=True, sigma2_divisor="n"),
    "x2_twostep_small": dict(small=True, twostep=True, sigma2_divisor="n"),
    "x2_cluster_small": dict(small=True, cluster="ind", sigma2_divisor="n"),
    "x2_fod": dict(robust=False, orthogonal=True, sigma2_divisor="n"),
    "x2_sys": dict(robust=False, method="system", sigma2_divisor="n"),
    "x2_sys_small": dict(robust=False, method="system", small=True, sigma2_divisor="n"),
    "x2_sys_robust_small": dict(method="system", small=True, sigma2_divisor="n"),
}


@pytest.mark.parametrize("name", list(SPECS))
def test_against_stata(data, stata, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.xtabond(data, **{**BASE, **SPECS[name]})
    ref, mi = stata[name], fit.model_info
    table = fit.detail.set_index("variable")
    for key, value in ref.items():
        kind, term = key.split(":")
        if kind not in ("b", "se"):
            continue
        ours = table.loc[
            term.replace("L.n", "L1.n"), {"b": "coefficient", "se": "se"}[kind]
        ]
        assert ours == pytest.approx(value, rel=1e-8), (name, key)
    # the transformed equation's error variance; xtabond2 reports the
    # two-step residuals' one after twostep
    if "e:sargan" in ref:
        assert mi["sargan_stat"] == pytest.approx(ref["e:sargan"], rel=1e-9)
    if "e:hansen" in ref and "cluster" not in SPECS[name]:
        assert mi["hansen_stat"] == pytest.approx(ref["e:hansen"], rel=1e-8)
    if "e:sig2" in ref and "twostep" not in SPECS[name]:
        assert mi["sigma2"] == pytest.approx(ref["e:sig2"], rel=1e-9)
    if "e:df_r" in ref:
        assert mi["df_inference"] == ref["e:df_r"]
    else:
        assert "df_inference" not in mi
    if "e:zrank" in ref:
        assert mi["n_instruments"] == ref["e:zrank"]
    if name in ("x2_cluster_small", "x2_small", "x2_sys_small"):
        # xtabond2's small rescales some terms of the tests' variance and not
        # others: between its result without small and Stata's xtabond
        if name == "x2_small":
            assert mi["ar1_z"] == pytest.approx(stata["x2"]["e:ar1"], rel=3e-3)
        return
    for j in (1, 2, 3):
        value = ref.get(f"ar:{j}", ref.get(f"e:ar{j}", ref.get(f"e:arm{j}")))
        if value is not None:
            assert mi[f"ar{j}_z"] == pytest.approx(value, rel=1e-7), (name, j)


def test_stata_default_xtabond_sargan(data, stata):
    """One-step, Stata's own scale: e(sargan) of the model with _cons."""
    fit = sp.xtabond(data, **BASE, constant=True, robust=False)
    plain = sp.xtabond(data, **BASE, robust=False)
    assert fit.model_info["sargan_df"] == plain.model_info["sargan_df"] == 27
    np.testing.assert_allclose(
        fit.detail["coefficient"][:3], plain.detail["coefficient"], rtol=1e-10
    )
    # one more estimated parameter in N - k, nothing else
    ratio = plain.model_info["sargan_stat"] / fit.model_info["sargan_stat"]
    assert ratio == pytest.approx((751 - 3) / (751 - 4), rel=1e-10)
