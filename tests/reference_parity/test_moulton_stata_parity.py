"""``sp.moulton`` against Stata 18 ``loneway`` on a fixed grouped frame.

Stata on the frame below: ``reg y x w``; ``loneway`` of the residuals on
``g`` gives rho_e = 0.39045818891011; of ``x`` partialled out on ``w``,
0.70225684671985; of ``w`` partialled out on ``x``, 0 (truncated at zero).
With ``1 + (V(n_g) / mean(n_g) + mean(n_g) - 1) * rho_e * rho_x`` the
standard errors are x 0.16066569053954, w 0.06030775660510 and _cons
0.17243759659520. Both sides are closed-form, hence the 1e-12 tolerance.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _grouped_frame():
    rng = np.random.default_rng(11)
    sizes = rng.integers(5, 25, 30)
    g = np.repeat(np.arange(30), sizes)
    n = len(g)
    x = (rng.normal(size=30)[g] + 0.5 * rng.normal(size=n)).round(4)
    w = rng.normal(size=n).round(4)
    y = (
        1 + 0.5 * x - 0.3 * w + 0.8 * rng.normal(size=30)[g] + rng.normal(size=n)
    ).round(4)
    rng.uniform(0.5, 3, n)  # keeps the stream of the frame Stata was run on
    return pd.DataFrame(dict(y=y, x=x, w=w, g=g))


def test_moulton_anova_matches_stata_loneway():
    d = _grouped_frame()
    m = sp.moulton(sp.regress("y ~ x + w", data=d), data=d, cluster="g", icc="anova")
    info = m.diagnostics["moulton"]
    assert info["rho_e"] == pytest.approx(0.39045818891011, rel=1e-12)
    assert info["rho_x"]["x"] == pytest.approx(0.70225684671985, rel=1e-12)
    assert m.std_errors["x"] == pytest.approx(0.16066569053954, rel=1e-12)
    assert m.std_errors["w"] == pytest.approx(0.06030775660510, rel=1e-12)
    assert m.std_errors["Intercept"] == pytest.approx(0.17243759659520, rel=1e-12)


def test_moulton_refuses_a_clustered_fit():
    d = _grouped_frame()
    fit = sp.regress("y ~ x + w", data=d, cluster="g")
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.moulton(fit, data=d, cluster="g")
