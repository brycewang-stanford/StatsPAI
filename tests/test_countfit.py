"""``sp.countfit``: it reports the fits it compares, on one sample.

The comparison with SPost is in ``reference_parity/test_spost_parity.py``.
"""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 900
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    zero = rng.uniform(size=n) < 1 / (1 + np.exp(0.6 - 0.9 * d.z))
    d["y"] = np.where(zero, 0, rng.poisson(np.exp(0.8 + 0.4 * d.x)))
    d.index = np.arange(n)[::-1]
    return d


@pytest.fixture(scope="module")
def out(d):
    return sp.countfit("y ~ x", data=d, inflate=["z"], vuong=True)


def test_it_reports_the_separate_fits(d, out) -> None:
    fits = {
        "poisson": sp.poisson("y ~ x", data=d),
        "nbreg": sp.nbreg("y ~ x", data=d),
        "zip": sp.zip_model("y ~ x", data=d, inflate=["z"]),
        "zinb": sp.zinb("y ~ x", data=d, inflate=["z"]),
    }
    for name, fit in fits.items():
        fs = sp.fitstat(fit)
        for ours, ref in (("ll", "ll"), ("aic", "aic"), ("bic", "bic")):
            assert out.fit.loc[name, ours] == pytest.approx(fs[ref], rel=1e-12)
        assert out.fit.loc[name, "n_params"] == fs["K"]
    assert out.fit["bic"].idxmin() == "zip"  # the model that made the data


def test_average_probabilities(d, out) -> None:
    """The Poisson column by hand; every model's shares sum to one."""
    mu = np.exp(sp.poisson("y ~ x", data=d).params.to_numpy() @ [np.ones(len(d)), d.x])
    block = out.probabilities.query("model == 'poisson'").set_index("count")
    for k in (0, 3, 9):
        assert block.loc[k, "predicted"] == pytest.approx(
            stats.poisson.pmf(k, mu).mean(), rel=1e-10
        )
        assert block.loc[k, "observed"] == np.mean(d.y == k)
    wide = sp.countfit("y ~ x", data=d, inflate=["z"], max_count=60)
    total = wide.probabilities.groupby("model")["predicted"].sum()
    np.testing.assert_allclose(total, 1.0, atol=1e-6)


def test_dispersion_tests_use_the_boundary_mixture(out) -> None:
    lr = out.tests[out.tests.criterion == "LR"]
    assert len(lr) == 2
    for _, row in lr.iterrows():
        ref = 0.5 * stats.chi2.sf(row.statistic, 1) if row.statistic > 0 else 1.0
        assert row.p_value == pytest.approx(ref, rel=1e-12)


def test_differences_summarise_the_probabilities(out) -> None:
    for name, block in out.probabilities.groupby("model"):
        row = out.differences.loc[name]
        worst = block.loc[block.difference.abs().idxmax()]
        assert row.max_difference == worst.difference
        assert row.at_count == worst["count"]
        assert row.mean_abs_difference == pytest.approx(block.difference.abs().mean())


def test_all_models_share_the_rows_complete_in_both_equations(d) -> None:
    """Poisson does not use z, but a row without z may not enter it."""
    holes = d.copy()
    holes.loc[holes.index[:100], "z"] = np.nan
    holes.loc[holes.index[100:130], "x"] = np.nan
    ours = sp.countfit("y ~ x", data=holes, inflate=["z"])
    ref = sp.countfit("y ~ x", data=holes.dropna(), inflate=["z"])
    assert ours.nobs == ref.nobs == 770
    assert {len(f.data_info["y"]) for f in ours.models.values() if "y" in f.data_info}
    pd.testing.assert_frame_equal(ours.fit, ref.fit)


def test_columns_instead_of_a_formula(d, out) -> None:
    ours = sp.countfit(data=d, y="y", x=["x"], inflate=["z"], vuong=True)
    pd.testing.assert_frame_equal(ours.fit, out.fit)


def test_a_subset_of_models(d) -> None:
    ours = sp.countfit("y ~ x", data=d, models=["nbreg", "poisson"], max_count=3)
    assert list(ours.models) == ["nbreg", "poisson"]
    assert ours.probabilities["count"].max() == 3
    bic = ours.tests.query("criterion == 'BIC'").iloc[0]
    # positive: the second model is preferred
    assert bic.statistic == pytest.approx(
        ours.fit.loc["nbreg", "bic"] - ours.fit.loc["poisson", "bic"]
    )
    assert bic.prefer == "nbreg" and bic.statistic < 0


def test_refusals_are_typed(d) -> None:
    for kwargs in (
        {"models": ["gamma"]},
        {"models": ["zip", "zip"]},
        {"models": []},
        {"max_count": -1},
        {"max_count": 2.5},
    ):
        with pytest.raises(MethodIncompatibility) as err:
            sp.countfit("y ~ x", data=d, **kwargs)
        assert err.value.recovery_hint
    with pytest.raises(MethodIncompatibility):
        sp.countfit(data=d, y="y")
    with pytest.raises(MethodIncompatibility):
        sp.countfit("y ~ x")
    with pytest.raises(DataInsufficient):
        sp.countfit("y ~ x", data=d.assign(x=np.nan))


def test_result_object(out) -> None:
    text = out.summary()
    assert "alpha" in text and "Vuong" in text
    ax = out.plot()
    assert len(ax.get_legend().get_texts()) == 4
    assert len(out.tidy()) == len(out.estimates)


def test_exports_and_agent_contract(out, tmp_path) -> None:
    payload = json.loads(json.dumps(out.to_dict(), allow_nan=False))
    # the model names survive although they are the index of the frames
    for name in ("fit", "differences"):
        assert [row["model"] for row in payload[name]] == list(out.models)
    assert out.to_dict(detail="minimal")["n_obs"] == out.nobs
    assert out.cite() == "long2014regression"
    path = tmp_path / "a.xlsx"
    out.to_excel(str(path))
    sheets = pd.read_excel(path, sheet_name=None)
    assert set(sheets) == set(out._tables())
    np.testing.assert_allclose(sheets["fit"]["bic"], out.fit["bic"])
    assert "zinb" in out.to_latex()
