"""sp.gqtest against R ``lmtest::gqtest``.

T2 evidence: the 45-row data below were written to CSV and read by R
(lmtest 0.9-40): ``m <- lm(y ~ x + z, d); gqtest(m, ...)``, printed with
``sprintf("%.12g", c(statistic, df1, df2, p.value))``.
"""

import pandas as pd
import pytest

import statspai as sp

# fmt: off
DATA = pd.DataFrame(
    {
        "x": [
            8.245, 8.271, 5.638, 3.572, 1.485, 4.45, 4.676, 1.407, 1.439, 9.993, 6.871,
            3.111, 4.915, 9.768, 9.079, 8.598, 4.532, 5.437, 7.09, 1.547, 6.0, 3.443,
            8.917, 1.578, 7.113, 8.831, 3.046, 9.059, 8.85, 1.167, 7.367, 1.011, 5.53,
            4.93, 2.829, 3.924, 8.256, 3.848, 2.341, 7.287, 5.037, 8.19, 3.12, 3.878,
            8.199
        ],
        "z": [
            0.033, 0.044, -1.988, -0.233, -0.256, 0.962, -1.181, 0.738, -1.099, -0.331,
            -0.84, 1.449, 0.568, 2.432, 0.642, 0.845, 0.841, -0.607, -0.07, 1.35,
            -0.397, 0.189, -0.021, 0.609, -0.365, -0.152, 0.242, 0.103, -0.865, 0.896,
            -1.298, -1.201, -1.282, 0.967, -0.361, -0.971, -1.136, 0.421, -1.055,
            -1.272, 0.614, -1.197, -0.322, -0.007, -0.445
        ],
        "y": [
            17.279, 21.927, 13.098, 6.578, 3.135, 8.574, 10.874, 3.225, 4.71, 19.404,
            13.6, 5.126, 10.577, 16.618, 18.881, 23.89, 10.092, 9.053, 20.166, 2.959,
            11.138, 8.946, 18.918, 3.159, 13.789, 15.305, 6.909, 22.888, 18.414, 2.634,
            22.559, 3.732, 13.912, 9.289, 5.82, 8.209, 18.598, 8.943, 6.239, 17.005,
            11.915, 19.549, 8.646, 9.479, 19.443
        ],
    }
)
# fmt: on


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        # gqtest(m)
        ({}, (0.611603015177754, 20, 19, 0.85819702278406)),
        # gqtest(m, order.by = ~x, data = d)
        ({"order_by": "x"}, (12.9510873533181, 20, 19, 3.23098961826711e-07)),
        # gqtest(m, order.by = ~x, data = d, fraction = 0.2,
        #        alternative = "two.sided")
        (
            {"order_by": "x", "fraction": 0.2, "alternative": "two-sided"},
            (11.817358442601, 15, 15, 2.05534812363413e-05),
        ),
        # gqtest(m, order.by = d$z, point = 20, fraction = 5,
        #        alternative = "less")
        (
            {
                "order_by": DATA["z"].to_numpy(),
                "point": 20,
                "fraction": 5,
                "alternative": "less",
            },
            (1.33340534244966, 20, 14, 0.705505745598721),
        ),
    ],
)
def test_matches_lmtest(kwargs, expected):
    fit = sp.regress("y ~ x + z", data=DATA)
    out = sp.gqtest(fit, **kwargs)
    # R prints 12 significant digits
    assert out["statistic"] == pytest.approx(expected[0], rel=1e-10)
    assert (out["df1"], out["df2"]) == expected[1:3]
    assert out["pvalue"] == pytest.approx(expected[3], rel=1e-9)
