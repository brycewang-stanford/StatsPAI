"""``sp.cluster_cate(covariates=)`` with formula terms."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame(
        {
            "sex": rng.integers(0, 2, n),
            "age": rng.normal(45, 10, n),
            "ed": rng.integers(1, 4, n),
            "d": rng.integers(0, 2, n),
        }
    )
    df["y"] = 0.02 * df.age + df.d * (df.ed == 3) + rng.normal(size=n)
    return df


def test_formula_terms_equal_hand_built_columns(frame):
    by_hand = frame.assign(
        age2=frame.age**2,
        ed2=(frame.ed == 2).astype(float),
        ed3=(frame.ed == 3).astype(float),
    )
    terms = sp.cluster_cate(
        frame, "y", "d", ["sex", "age", "I(age**2)", "C(ed)"], n_clusters=3, seed=1
    )
    columns = sp.cluster_cate(
        by_hand, "y", "d", ["sex", "age", "age2", "ed2", "ed3"], n_clusters=3, seed=1
    )
    pd.testing.assert_frame_equal(terms.cluster_table, columns.cluster_table)


def test_text_factor_equals_numeric_factor(frame):
    text = frame.assign(ed=frame.ed.map({1: "a", 2: "b", 3: "c"}))
    one = sp.cluster_cate(text, "y", "d", ["sex", "ed"], n_clusters=3, seed=1)
    two = sp.cluster_cate(frame, "y", "d", ["sex", "C(ed)"], n_clusters=3, seed=1)
    pd.testing.assert_frame_equal(one.cluster_table, two.cluster_table)
