"""Estimators on PyTorch against known truths: sp.snet, sp.causal_bert,
sp.deci, sp.cevae and the representation networks (needs torch)."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility

torch = pytest.importorskip("torch")

COV = ["x0", "x1", "x2"]


def observed_confounding(n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    d = rng.binomial(1, 1 / (1 + np.exp(-X[:, 0])))
    tau = 1 + X[:, 0]
    y = np.sin(X[:, 0]) + X[:, 1] + tau * d + 0.5 * rng.normal(size=n)
    return pd.DataFrame(X, columns=COV).assign(d=d, y=y), tau


@pytest.mark.parametrize("name", ["tarnet", "cfrnet", "dragonnet", "snet"])
def test_networks_find_the_effect_function(name):
    df, tau = observed_confounding()
    kw = dict(epochs=60, n_bootstrap=10)
    res = getattr(sp, name)(df, y="y", treat="d", covariates=COV, **kw)
    raw = df.loc[df["d"] == 1, "y"].mean() - df.loc[df["d"] == 0, "y"].mean()
    assert raw - tau.mean() > 0.8
    # the AIPW bound on the error at this n is 0.04; bias allowed on top
    assert res.estimate == pytest.approx(tau.mean(), abs=0.2)
    assert np.corrcoef(res.model_info["cate"], tau)[0, 1] > 0.9
    new, tau_new = observed_confounding(300, seed=9)
    assert np.corrcoef(res.effect(new[COV]), tau_new)[0, 1] > 0.9


def test_snet_is_reproducible_and_leaves_the_random_state():
    df, _ = observed_confounding(200)
    kw = dict(epochs=3, repr_layers=(8,), private_layers=(4,), n_bootstrap=5)
    torch.manual_seed(7)
    state = torch.get_rng_state()
    one, two = (sp.snet(df, "y", "d", COV, **kw).estimate for _ in "ab")
    assert one == two
    assert torch.equal(state, torch.get_rng_state())
    res = sp.snet(df, "y", "d", COV, refit_bootstrap=5, **kw)
    assert res.model_info["se_valid_for_ate"] and res.se > 0


def test_cevae_adjusts_for_a_hidden_confounder_through_its_proxies():
    rng = np.random.default_rng(0)
    n = 1500
    z = rng.binomial(1, 0.5, n)
    X = z[:, None] + 1.5 * rng.normal(size=(n, 8))
    t = rng.binomial(1, 0.25 + 0.5 * z)
    y = 2.0 * t + 3.0 * z + rng.normal(size=n)
    design = np.column_stack([np.ones(n), t, X])
    ols = np.linalg.lstsq(design, y, rcond=None)[0][1]
    assert ols > 2.7  # adjusting for noisy proxies is not enough
    res = sp.cevae(X, t, y, n_epochs=300)
    # ten runs at n = 3000 gave 1.96 to 2.15
    assert res.ate == pytest.approx(2.0, abs=0.35)


def test_cevae_does_not_depend_on_units():
    df, _ = observed_confounding(300)
    X, t, y = df[COV].to_numpy(), df["d"].to_numpy(), df["y"].to_numpy()
    one = sp.cevae(X, t, y, n_epochs=40)
    two = sp.cevae(X * [1.0, 30.0, 0.1] + 5, t, 100 * y + 50, n_epochs=40)
    # single precision inside
    np.testing.assert_allclose(two.ite, 100 * one.ite, rtol=1e-2, atol=0.5)
    assert two.ate == pytest.approx(100 * one.ate, rel=1e-2)


WORDS = [f"w{i}" for i in range(20)]


def documents(n, seed=0, length=10):
    """Words 0-4 raise the treatment odds and the outcome, 5-9 lower them."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 20, (n, length))
    g = np.tanh(((ids < 5).sum(1) - ((ids >= 5) & (ids < 10)).sum(1)) / 2)
    t = rng.binomial(1, 1 / (1 + np.exp(-1.2 * g)))
    y = 1.0 * t + 2 * g + 0.5 * rng.normal(size=n)
    text = [" ".join(WORDS[j] for j in row) for row in ids]
    return pd.DataFrame({"text": text, "t": t, "y": y})


def word_ids(texts):
    return np.array([[1] + [2 + int(w[1:]) for w in s.split()] for s in texts])


def counts(texts):
    return np.array([np.bincount(row[1:] - 2, minlength=20) for row in word_ids(texts)])


class TinyEncoder(torch.nn.Module):
    """One transformer layer; token 22 is the mask, 0 the padding."""

    def __init__(self, width=24):
        super().__init__()
        self.embed = torch.nn.Embedding(23, width, padding_idx=0)
        self.layer = torch.nn.TransformerEncoderLayer(
            width, 2, 48, dropout=0.0, batch_first=True
        )

    def forward(self, input_ids, attention_mask=None):
        hidden = None if attention_mask is None else attention_mask == 0
        return self.layer(self.embed(input_ids), src_key_padding_mask=hidden)


def raw_contrast(df):
    return df.loc[df["t"] == 1, "y"].mean() - df.loc[df["t"] == 0, "y"].mean()


def test_causal_bert_on_fixed_embeddings():
    df = documents(1500)
    assert raw_contrast(df) > 1.7
    res = sp.causal_bert(df, "y", "t", "text", embeddings=counts, n_folds=2)
    assert res.estimate == pytest.approx(1.0, abs=0.2)
    assert 0.02 < res.se < 0.1
    # the same vectors as an array give the same numbers
    again = sp.causal_bert(df, "y", "t", embeddings=counts(df["text"]), n_folds=2)
    assert again.estimate == res.estimate


def test_causal_bert_fine_tunes_a_copy_of_the_encoder():
    df = documents(1200, seed=1)
    torch.manual_seed(0)
    encoder = TinyEncoder()
    before = encoder.embed.weight.detach().clone()

    def tokenizer(texts):
        ids = word_ids(texts)
        return {"input_ids": ids, "attention_mask": (ids != 0).astype(int)}

    res = sp.causal_bert(
        df,
        "y",
        "t",
        "text",
        encoder=encoder,
        tokenizer=tokenizer,
        mlm={"mask_id": 22, "vocab_size": 23},
        encoder_learning_rate=2e-3,
        epochs=40,
        n_folds=2,
    )
    assert raw_contrast(df) > 1.7
    # se 0.034; what the encoder has not learned stays as bias
    assert res.estimate == pytest.approx(1.0, abs=0.15)
    assert torch.equal(before, encoder.embed.weight)
    assert res.model_info["representation"] == "TinyEncoder"


def test_causal_bert_says_when_training_was_cut_short():
    df = documents(600)
    with pytest.warns(ConvergenceWarning, match="still falling after 3 epochs"):
        res = sp.causal_bert(df, "y", "t", embeddings=counts(df["text"]), epochs=3)
    losses = [
        [c["outcome"] for c in fold] for fold in res.model_info["validation_history"]
    ]
    assert [len(fold) for fold in losses] == [3] * 5
    assert any(fold[-1] < 0.99 * min(fold[:-1]) for fold in losses)


def test_causal_bert_refusals():
    df = documents(60)
    with pytest.raises(MethodIncompatibility, match="either embeddings= or encoder="):
        sp.causal_bert(df, "y", "t", "text")
    with pytest.raises(MethodIncompatibility, match="tokenizer"):
        sp.causal_bert(df, "y", "t", "text", encoder=TinyEncoder())
    with pytest.raises(MethodIncompatibility, match="one row of token ids"):
        sp.causal_bert(
            df, "y", "t", "text", encoder=TinyEncoder(), tokenizer=lambda t: [1, 2]
        )
    with pytest.raises(MethodIncompatibility, match="shape"):
        sp.causal_bert(df, "y", "t", embeddings=np.zeros((3, 2)))


@pytest.fixture(scope="module")
def graph():
    """Columns not in causal order; the noise of b is wide enough for every
    value of b to occur with every value of a."""
    rng = np.random.default_rng(3)
    a = rng.uniform(-2, 2, 700)
    b = np.sin(1.5 * a) + 0.7 * rng.normal(size=700)
    c = b**2 + 0.6 * a + 0.4 * rng.normal(size=700)
    return sp.deci(pd.DataFrame({"c": c, "b": b, "a": a}), steps=200, n_starts=1)


def test_deci_recovers_a_nonlinear_graph(graph):
    assert {e[:2] for e in graph.edges} == {("a", "b"), ("a", "c"), ("b", "c")}
    assert graph.model_info["h_value"] <= 1e-3
    P = graph.edge_probability.to_numpy()
    assert np.all(P + P.T <= 1 + 1e-6)  # one choice per pair
    # standard deviations of the equations' noise
    assert graph.noise_sd["b"] == pytest.approx(0.7, abs=0.07)
    assert graph.noise_sd["c"] == pytest.approx(0.4, abs=0.04)


def test_deci_effects_follow_the_graph(graph):
    # E[c | do(b = 1)] - E[c | do(b = 0)] = 1
    assert graph.average_effect("c", "b") == pytest.approx(1.0, abs=0.25)
    assert graph.average_effect("a", "b") == pytest.approx(0.0, abs=1e-6)
    one = graph.interventional({"b": 0.5}, n=50, seed=1)
    assert one["b"].to_numpy() == pytest.approx(0.5, abs=1e-6)
    pd.testing.assert_frame_equal(one, graph.interventional({"b": 0.5}, 50, seed=1))


def test_deci_refusals():
    df = pd.DataFrame({"a": np.arange(60.0), "s": ["u", "v"] * 30})
    with pytest.raises(MethodIncompatibility, match="numeric"):
        sp.deci(df, ["a", "s"])
    with pytest.raises(MethodIncompatibility, match="at least two"):
        sp.deci(df, ["a"])
