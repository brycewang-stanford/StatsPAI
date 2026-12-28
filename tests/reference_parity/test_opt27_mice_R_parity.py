"""Options of ``sp.mice`` that are not random, against R.

An imputation is a random draw, so two programs agree on the distribution
only. For a binary and for an unordered variable that distribution is fixed
by the fitted model: a normal draw of the coefficients at the
maximum-likelihood fit, then a category with the probabilities at the draw.
Its centre, its covariance and the probabilities are compared with ``glm``
and ``VGAM::vglm`` (``_generate_opt27_mice.R``), as in Stata's ``mi impute
logit`` and ``mlogit``. (R ``mice`` adds pseudo-observations to both fits and
does not draw the coefficients of ``polyreg``.)
"""

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_mice_R.json").read_text(encoding="utf-8"))
MODULE = importlib.import_module("statspai.imputation.mice")


def _data():
    return pd.read_csv(FX / "opt27_mice.csv", encoding="utf-8")


@pytest.mark.parametrize("method, column", [("logreg", "b"), ("polyreg", "g")])
def test_model_of_the_draw(monkeypatch, method, column):
    d = _data()[["x", "h", column]]
    seen = []

    def at_the_centre(rng, mean, cov, size=None):
        seen.append((np.asarray(mean), np.asarray(cov)))
        return np.asarray(mean)

    monkeypatch.setattr(MODULE, "draw_mvn", at_the_centre)
    fit = sp.mice(d, m=1, max_iter=1, method={column: method}, seed=0)
    assert fit.methods[column] == method
    mean, cov = seen[0]
    # vglm stops where its last halved step cannot improve the likelihood
    se = np.sqrt(np.diag(np.array(R[method]["V"])))
    np.testing.assert_allclose(mean / se, np.divide(R[method]["b"], se), atol=1e-7)
    corr = cov / np.outer(se, se)
    np.testing.assert_allclose(corr, R[method]["V"] / np.outer(se, se), atol=1e-7)


def test_separated_data_keep_a_finite_draw(recwarn):
    """No maximum exists: the ridge fit is used, as before."""
    x = np.linspace(-1, 1, 60)
    d = pd.DataFrame({"x": x, "b": np.where(x > 0, 1.0, 0.0)})
    d.loc[[3, 50], "b"] = np.nan
    out = sp.mice(d, m=2, max_iter=1, seed=1)
    for one in out.imputed_datasets:
        assert one.loc[[3, 50], "b"].tolist() == [0.0, 1.0]


def test_collinear_predictors_keep_the_ridge():
    """The information matrix is singular up to rounding; its inverse used to
    be taken in about one data set of thirty (variances of 1e14 and more,
    coefficients of 1e12). The redundant column changes no probability."""
    for s in range(120, 170):
        rng = np.random.default_rng(s)
        n = int(rng.integers(30, 300))
        x, z = rng.normal(size=(2, n))
        y = (rng.random(n) < 1 / (1 + np.exp(-x + 0.5 * z))).astype(float)
        X = np.column_stack([np.ones(n), x, z])
        full, _ = MODULE._logit_newton(y, X)
        codes = (y + (z > 0)).astype(int)
        beta, cov = MODULE._logit_newton(y, np.column_stack([X, x]))
        assert np.max(np.abs(beta)) < 10 * np.max(np.abs(full))
        assert np.max(np.abs(cov)) < 2e6  # one over the ridge
        np.testing.assert_allclose(np.column_stack([X, x]) @ beta, X @ full, atol=1e-2)
        _, cov = MODULE._mlogit_fit(codes, np.column_stack([X, x]), 3)
        assert np.max(np.abs(cov)) < 2e6


@pytest.mark.parametrize("method, column", [("logreg", "b"), ("polyreg", "g")])
def test_categories_follow_the_probabilities(monkeypatch, method, column):
    """With the coefficients at their centre, the category of a row changes
    exactly where the uniform draw crosses R's cumulative probability."""
    d = _data()[["x", "h", column]]
    monkeypatch.setattr(MODULE, "draw_mvn", lambda rng, mean, cov: np.asarray(mean))
    levels = sorted(d[column].dropna().unique())
    p = np.array(R[method]["p"], dtype=float)
    # the binary draw is the second level below its probability
    draw = np.random.default_rng(0)
    cuts = p[:, None] if method == "logreg" else np.cumsum(p, axis=1)[:, :-1]

    class Uniform:
        def __init__(self, u):
            self.u = u

        def random(self, n):
            return self.u

        def choice(self, values, size):
            return draw.choice(values, size=size)

    for j in range(cuts.shape[1]):
        for side in (-1e-7, 1e-7):
            rng = Uniform(cuts[:, j] + side)
            with monkeypatch.context() as patch:
                patch.setattr(MODULE.np.random, "default_rng", lambda seed: rng)
                out = sp.mice(d, m=1, max_iter=1, method={column: method})
            got = out.imputed_datasets[0].loc[d[column].isna(), column]
            if method == "logreg":
                want = levels[1] if side < 0 else levels[0]
            else:
                want = levels[j] if side < 0 else levels[j + 1]
            assert (got == want).all()


def test_predictors_are_the_only_columns_read():
    """With one incomplete column, naming its predictors gives the draws of
    the same call on a frame that holds nothing else."""
    d = _data()
    d = d.drop(columns="b").assign(noise=np.sin(np.arange(len(d))))
    a = sp.mice(d, m=3, max_iter=2, predictors={"g": ["x"]}, seed=4)
    b = sp.mice(d[["x", "g"]], m=3, max_iter=2, seed=4)
    for left, right in zip(a.imputed_datasets, b.imputed_datasets):
        pd.testing.assert_frame_equal(left[["x", "g"]], right)
    c = sp.mice(d, m=1, predictors={"g": ["x", "h", "noise"]}, seed=4)
    default = sp.mice(d, m=1, seed=4)
    pd.testing.assert_frame_equal(c.imputed_datasets[0], default.imputed_datasets[0])


def test_sample_draws_observed_values_and_reads_no_other_column():
    d = _data()
    a = sp.mice(d[["x", "g"]], m=2, method={"g": "sample"}, seed=9)
    b = sp.mice(d[["g"]], m=2, method={"g": "sample"}, seed=9)
    for left, right in zip(a.imputed_datasets, b.imputed_datasets):
        pd.testing.assert_series_equal(left["g"], right["g"])
        assert set(left["g"]) <= set(d["g"].dropna())
