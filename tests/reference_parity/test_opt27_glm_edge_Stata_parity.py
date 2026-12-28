"""``sp.glm`` with a maximum close to the edge of the family's range, against
Stata ``glm``.

Five samples of 60 rows (``_generate_opt27_glm_edge_data.py``) on which Fisher
scoring gains a few per cent a step: it used to run out of 100 iterations and
return the last point with a warning (inverse Gaussian, identity link: x1
1.1399 where the maximum has 1.1457). ``irls`` now goes on with Newton's
method. Reference: ``_generate_opt27_glm_edge_Stata.do``, Stata 18, whose
``glm`` is Newton's method too.
"""

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
D = pd.read_csv(FIX / "opt27_glm_edge.csv")
REF = pd.read_csv(FIX / "opt27_glm_edge_Stata.csv", skipinitialspace=True)
SPEC = {
    "poisson_identity": ("poisson", "identity"),
    "binomial_log": ("binomial", "log"),
    "gamma_power2": ("gamma", "power(2)"),
    "binomial_identity": ("binomial", "identity"),
    "igaussian_identity": ("inverse_gaussian", "identity"),
}


@pytest.mark.parametrize("case", list(SPEC))
def test_slow_scoring_ends_at_the_maximum(case):
    family, link = SPEC[case]
    ref = REF[REF["case"] == case]
    assert list(ref["term"]) == ["_cons", "x1", "x2"]
    assert (ref["converged"] == 1).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # it converges, and says nothing
        fit = sp.glm("y ~ x1 + x2", D[D["case"] == case], family=family, link=link)
    # both sides solve the score equations; the observed information of sp is
    # a central difference with a relative step of 1e-6
    np.testing.assert_allclose(fit.params, ref["b"], rtol=1e-7)
    np.testing.assert_allclose(fit.std_errors, ref["se"], rtol=1e-6)


def test_a_diverging_fit_is_not_called_converged():
    """A gamma mean has no maximum under a logit link: the coefficients grow
    without end, and Newton's step would look like convergence there."""
    d = D[D["case"] == "gamma_power2"]
    with pytest.warns(Warning, match="did not converge|has no maximum"):
        sp.glm("y ~ x1 + x2", d, family="gamma", link="logit")
