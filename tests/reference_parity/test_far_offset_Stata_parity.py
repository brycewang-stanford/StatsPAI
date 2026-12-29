"""A constraint on a calendar year, or an offset far from zero, against Stata.

``year = 0.02`` puts 40 into the linear predictor of every row, and so does an
offset of that size. The search used to begin as if the constant were the one
of a model without it: ``sp.glm`` stopped short of the maximum (Poisson, no
warning) or ran away (logit), and ``sp.xtnbreg`` missed it beside the log of a
population of 65 million. The system estimators tie the coefficients of the
year in two equations together, which used to take the digits of the normal
equations. Reference: Stata 18, ``far_offset_Stata.do``.
"""

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIXTURES / "far_offset_data.csv")
    d["l2"] = 0.015 * (d.year - 2010) + 0.1 * d.nb + 0.5 * d.l + 0.4 * d.c - 0.6 * d.o3
    return d


@pytest.fixture(scope="module")
def stata():
    table = pd.read_csv(FIXTURES / "far_offset_Stata.csv", skipinitialspace=True)
    return table.set_index(["case", "term"])


TWO = {"l": ("l", ["year", "w"]), "l2": ("l2", ["year", "nb"])}
SAME = ["[l]year = [l2]year"]
FITS = {
    "sureg": lambda d: sp.sureg(TWO, d, constraints=SAME),
    "isure": lambda d: sp.sureg(
        TWO, d, constraints=SAME, method="iterative", tol=1e-12
    ),
    "reg3": lambda d: sp.three_sls(
        {"l": ("l", ["year", "w"], ["nb"]), "l2": ("l2", ["year"], ["nb"])},
        d,
        instruments=["year", "w", "lpop", "c"],
        constraints=SAME,
    ),
    "gmm": lambda d: sp.gmm_system(
        {
            "l": ("l", ["year", "w"], [], ["c"]),
            "l2": ("l2", ["year", "nb"], [], ["w"]),
        },
        d,
        constraints=SAME,
    ),
    "glm_logit_fixed": lambda d: sp.glm(
        "b ~ year + w", d, family="binomial", constraints="year = 0.02"
    ),
    "glm_poisson_fixed": lambda d: sp.glm(
        "c ~ year + w", d, family="poisson", constraints="year = 0.02"
    ),
    "glm_poisson_ratio": lambda d: sp.glm(
        "c ~ year + w", d, family="poisson", constraints="year = 0.1*w"
    ),
    "glm_logit_offset": lambda d: sp.glm("b ~ w", d, family="binomial", offset="o40"),
    "glm_probit_offset": lambda d: sp.glm(
        "b ~ w", d, family="binomial", link="probit", offset="o40"
    ),
    "glm_poisson_offset": lambda d: sp.glm("c ~ w", d, family="poisson", offset="o40"),
    "cnsreg_robust": lambda d: sp.cnsreg(
        "l ~ year + w", d, "year = 0.1*w", vce="robust"
    ),
    "mlogit_fixed": lambda d: sp.mlogit(
        "m ~ year + w", d, constraints="[1]year = 0.02"
    ),
    "mlogit_ratio": lambda d: sp.mlogit(
        "m ~ year + w", d, constraints="[1]year = 0.1*[1]w"
    ),
    "xtnbreg_fe": lambda d: sp.xtnbreg(
        "nb ~ w", d, entity="id", time="t", model="fe", offset="lpop"
    ),
    "xtnbreg_re": lambda d: sp.xtnbreg(
        "nb ~ w", d, entity="id", time="t", model="re", offset="lpop"
    ),
    "melogit": lambda d: sp.melogit(d, "b", ["w"], "id", offset="o40", nAGQ=12),
    "meologit": lambda d: sp.meologit(d, "o3", ["w"], "id", offset="o40", nAGQ=12),
}
# the mixed models end on a quasi-Newton search; Stata's gmm on Gauss-Newton
# steps with numerical derivatives (measured 9e-8)
TOLERANCE = {"melogit": 1e-6, "meologit": 1e-6, "gmm": 1e-6}


def _pick(result, term):
    """Position of a Stata term (``b:w``, ``1:w``, ``_cons``) in the result."""
    # Stata's names in gmm: {d} is the common slope of year, {a:} and {b:} the
    # other parameters of the two equations
    term = {"d:_cons": "l:year", "a:w": "l:w", "b:nb": "l2:nb"}.get(term, term)
    equation, _, name = term.rpartition(":")
    name = "Intercept" if name == "_cons" else name
    names = [str(v) for v in result.params.index]
    for wanted in (f"{equation}:{name}", name, f"[{equation}]{name}", "_cons"):
        if wanted in names:
            return names.index(wanted)
    raise KeyError((term, names))


@pytest.mark.parametrize("case", list(FITS))
def test_far_offset_gives_what_stata_gives(case, data, stata):
    result = FITS[case](data)
    for term, row in stata.loc[case].iterrows():
        at = _pick(result, term)
        rel = TOLERANCE.get(case, 1e-7)
        assert result.params.iloc[at] == pytest.approx(row["b"], rel=rel), term
        assert result.std_errors.iloc[at] == pytest.approx(row["se"], rel=rel), term
