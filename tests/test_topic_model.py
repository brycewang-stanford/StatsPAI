"""sp.topic_model: the conditions of a mode, simulated topics, refusals."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.special import gammaln

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore:topic_model. .* never occur")


def _corpus(n, p, K, length, seed, concentration=0.1):
    rng = np.random.default_rng(seed)
    T = rng.dirichlet(np.full(p, concentration), K)
    W = rng.dirichlet(np.full(K, 1 / K), n)
    C = np.array([rng.multinomial(length, w @ T) for w in W])
    return C, T, W


def test_solution_is_a_fixed_point_and_a_local_maximum():
    C, _, _ = _corpus(40, 20, 3, 80, 0)
    fit = sp.topic_model(C, 3, tol=1e-10)
    T, W = fit.topics.to_numpy(), fit.weights.to_numpy()
    X = C[:, fit.words]
    a = 1 / (3 * len(T))

    def value(T, W):
        return (X * np.log(W @ T.T)).sum() + a * np.log(T).sum() + np.log(W).sum() / 3

    assert value(T, W) == pytest.approx(fit.log_posterior, rel=1e-12)
    R = X / (W @ T.T)
    t = T * (R.T @ W) + a
    w = W * (R @ T) + 1 / 3
    np.testing.assert_allclose(t / t.sum(axis=0), T, atol=1e-8)
    np.testing.assert_allclose(w / w.sum(axis=1, keepdims=True), W, atol=1e-8)
    rng = np.random.default_rng(1)
    for _ in range(50):
        T2 = T * np.exp(0.01 * rng.normal(size=T.shape))
        W2 = W * np.exp(0.01 * rng.normal(size=W.shape))
        T2, W2 = T2 / T2.sum(axis=0), W2 / W2.sum(axis=1, keepdims=True)
        assert value(T2, W2) < fit.log_posterior


def test_simulated_topics_are_recovered():
    C, T, W = _corpus(200, 60, 4, 200, 1)
    fit = sp.topic_model(C, 4)
    got = fit.topics.reindex(range(60), fill_value=0.0).to_numpy()
    distance = np.abs(got[:, :, None] - T.T[:, None, :]).sum(axis=0) / 2
    match = distance.argmin(axis=0)
    assert sorted(match) == [0, 1, 2, 3]
    assert distance.min(axis=0).max() < 0.08  # total variation
    assert np.abs(fit.weights.to_numpy()[:, match] - W).mean() < 0.04


def test_one_topic_is_the_corpus_share_and_its_evidence():
    C, _, _ = _corpus(30, 8, 2, 50, 2, concentration=1.0)
    fit = sp.topic_model(C, 1)
    n, p = C.shape
    a = 1 / p
    share = (C.sum(axis=0) + a) / (C.sum() + 1)
    np.testing.assert_allclose(fit.topics.iloc[:, 0], share, rtol=1e-10)
    assert fit.selection.log_bayes_factor.iloc[0] == 0.0


def test_log_evidence_uses_the_hessian_of_the_posterior():
    from statspai.ml.topics import _Counts, _log_evidence, _posterior

    rng = np.random.default_rng(0)
    K, p, n = 3, 6, 2
    X = rng.poisson(5, (n, p)).astype(float)
    T = rng.dirichlet(np.ones(p), K).T
    W = rng.dirichlet(np.ones(K), n)
    a = 1 / (K * p)
    c = _Counts(X)
    v = _posterior(c, T, W, a)

    def weight_part(phi, i):
        w = np.exp(np.r_[0.0, phi])
        w = w / w.sum()
        return X[i] @ np.log(T @ w) + np.log(w).sum() / K

    def topic_part(row, j):
        return X[:, j] @ np.log(W @ row) + a * np.log(row).sum()

    def logdet(f, at, h):
        E = np.eye(len(at)) * h
        H = [
            [f(at + r + s) - f(at + r - s) - f(at - r + s) + f(at - r - s) for s in E]
            for r in E
        ]
        return np.linalg.slogdet(-np.array(H) / (4 * h * h))[1]

    half = sum(
        logdet(lambda r: topic_part(r, j), T[j], 1e-3 * T[j].min()) for j in range(p)
    )
    half += sum(
        logdet(lambda f: weight_part(f, i), np.log(W[i, 1:] / W[i, 0]), 1e-3)
        for i in range(n)
    )
    size = K * p + (W > 1e-3).sum() - n
    expected = (
        v
        + n * (gammaln(K + 1) - K * gammaln(1 / K + 1))
        + K * (gammaln(p * (a + 1)) - p * gammaln(a + 1))
        + gammaln(K + 1)
        - half / 2
        + size / 2 * np.log(2 * np.pi)
    )
    # finite differences of second order
    assert _log_evidence(c, T, W, a, v) == pytest.approx(expected, rel=1e-4)


def test_number_of_topics():
    C, _, _ = _corpus(150, 80, 4, 100, 3)
    fit = sp.topic_model(C, [2, 3, 4, 5], select="dispersion", n_init=3)
    assert fit.n_topics == 4
    table = fit.selection.set_index("n_topics")
    assert table.dispersion[3] > 1.1 > 1.0 > table.dispersion[4]
    gain = table.log_bayes_factor.diff()
    assert gain[4] > 5 * gain[5]  # stops rising fast at the true number


def test_matrix_frame_sparse_and_prediction_agree():
    C, _, _ = _corpus(40, 15, 2, 60, 4, concentration=0.5)
    names = [f"w{j}" for j in range(15)]
    d = pd.DataFrame(C, columns=names, index=[f"doc{i}" for i in range(40)])
    a = sp.topic_model(d.assign(other="text"), 2, words=names, tol=1e-9)
    b = sp.topic_model(sparse.csr_matrix(C), 2, words=names, tol=1e-9)
    np.testing.assert_allclose(a.topics, b.topics, atol=1e-12)
    assert a.weights.index[0] == "doc0"
    # rows of the sample get the weights of the fit back
    np.testing.assert_allclose(a.predict(d), a.weights, atol=1e-6)
    tidy = a.tidy()
    assert len(tidy) == 30
    np.testing.assert_allclose(tidy.groupby("topic").probability.sum(), 1.0)
    with pytest.raises(ColumnNotFound):
        a.predict(d[names[:5]])


def test_words_that_never_occur_are_dropped():
    C, _, _ = _corpus(30, 10, 2, 60, 5, concentration=1.0)
    d = pd.DataFrame(C).rename(columns=str).assign(never=0)
    with pytest.warns(UserWarning, match="never"):
        fit = sp.topic_model(d, 2)
    assert "never" not in fit.words


@pytest.mark.parametrize(
    "change, message",
    [
        ({"n_topics": 0}, "at least 1"),
        ({"n_topics": 40}, "40 topics"),
        ({"select": "bic"}, "select"),
        ({"prior": -1.0}, "prior"),
        ({"start": np.ones((3, 3))}, "start"),
    ],
)
def test_refusals(change, message):
    C, _, _ = _corpus(30, 10, 2, 60, 5, concentration=1.0)
    with pytest.raises(MethodIncompatibility, match=message):
        sp.topic_model(C, **{"n_topics": 2, **change})


def test_negative_counts_are_refused():
    with pytest.raises(MethodIncompatibility, match="not negative"):
        sp.topic_model(np.array([[1.0, -1.0], [2.0, 3.0]]), 1)
