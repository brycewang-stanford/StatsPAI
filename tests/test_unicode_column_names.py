"""Column names in any script: the same fit as with ASCII names.

Formulas were read with patterns such as ``[A-Za-z_]\\w*`` in about forty
places, so a data set with Chinese column names was refused by some
estimators and accepted by others, and ``sp.feols`` / ``sp.fepois`` /
``sp.feglm`` needed pyfixest for it. Every test here fits the same rows
twice, once under each set of names, and compares every coefficient and
standard error.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

ZH = {
    "y": "就业",
    "x1": "教育年限",
    "x2": "收入",
    "z1": "工具一",
    "z2": "工具二",
    "d": "内生变量",
    "g": "地区",
    "firm": "企业",
    "year": "年份",
    "tr": "处理",
    "w": "权重",
    "b": "参与",
    "cnt": "专利数",
    "dur": "持续时间",
    "ev": "事件",
}
_TOKEN = re.compile(
    r"(?:(?<![\w.])|(?<=\bi\.)|(?<=\bc\.)|(?<=\bib2\.))("
    + "|".join(sorted(ZH, key=len, reverse=True))
    + r")(?![\w(])"
)


def zh(value):
    """``value`` with every column name replaced by its Chinese one."""
    if isinstance(value, str):
        return _TOKEN.sub(lambda m: ZH[m.group(1)], value)
    if isinstance(value, dict):
        return {k: zh(v) for k, v in value.items()}
    if isinstance(value, list):
        return [zh(v) for v in value]
    return value


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(0)
    n = 900
    firm = rng.integers(0, 45, n)
    year = rng.integers(2001, 2008, n)
    x1, z1, z2, v = (rng.normal(size=n) for _ in range(4))
    x2 = rng.exponential(size=n) + 0.1
    fe = rng.normal(size=45)[firm]
    d = 0.7 * z1 + 0.4 * z2 + 0.3 * x1 + v
    y = 1 + 0.5 * x1 - 0.2 * x2 + 0.8 * d + fe + 0.5 * v + rng.normal(size=n)
    data = pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "z1": z1,
            "z2": z2,
            "d": d,
            "g": rng.integers(0, 4, n),
            "firm": firm,
            "year": year,
            "tr": (firm < 22).astype(int),
            "w": rng.uniform(0.5, 2, n),
            "b": (y - y.mean() + rng.logistic(size=n) > 0).astype(int),
            "cnt": rng.poisson(np.exp(0.2 * x1 + 0.1 * fe)),
            "dur": rng.exponential(np.exp(0.3 * x1)) + 0.01,
            "ev": rng.integers(0, 2, n),
        }
    )
    return data, data.rename(columns=ZH)


def _same_fit(a, c):
    np.testing.assert_allclose(
        np.asarray(c.params, float), np.asarray(a.params, float), rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(c.std_errors, float),
        np.asarray(a.std_errors, float),
        rtol=1e-9,
        atol=1e-12,
    )
    assert list(c.params.index) == [zh(str(name)) for name in a.params.index]


FIXEST = [
    ("feols", "y ~ x1 + x2", {}),
    ("feols", "y ~ x1 | firm", {}),
    ("feols", "y ~ x1 + x2 | firm + year", {"vcov": {"CRV1": "firm"}}),
    ("feols", "y ~ x1 | firm + year", {"vcov": {"CRV1": "firm+year"}}),
    ("feols", "y ~ x1 | firm", {"cluster": "firm", "weights": "w"}),
    ("feols", "y ~ x1 | firm", {"vcov": "CR2", "cluster": "firm"}),
    ("feols", "y ~ x1:x2 + x1 | firm", {}),
    ("feols", "y ~ x1*x2 | firm", {"vcov": "hetero"}),
    ("feols", "y ~ i(year, ref=2001) | firm", {}),
    ("feols", "y ~ i(year, tr, ref=2004) | firm + year", {}),
    ("feols", "y ~ x1 + C(g) | firm", {}),
    ("feols", "y ~ x1 + C(g, Treatment(2)) | firm", {}),
    ("feols", "y ~ x1 + C(g):x1 | firm", {}),
    ("feols", "y ~ x1:C(g) | firm", {}),
    ("feols", "y ~ x1 + i.g | firm", {}),
    ("feols", "y ~ x1 + np.log(x2) + I(x1**2) | firm", {}),
    ("feols", "np.log(x2) ~ x1 | firm", {}),
    ("feols", "y ~ x1 | firm | d ~ z1 + z2", {"vcov": {"CRV1": "firm"}}),
    ("feols", "y ~ x1 | firm[x2]", {}),
    ("feols", "y ~ x1 | firm + i.g#c.x2", {}),
    ("fepois", "cnt ~ x1 | firm", {}),
    ("fepois", "cnt ~ x1 + C(g) | firm + year", {"vcov": {"CRV1": "firm"}}),
    ("feglm", "b ~ x1 + x2 | firm", {"family": "logit"}),
    ("feglm", "b ~ x1 | firm", {"family": "probit"}),
]


@pytest.mark.parametrize("name, formula, options", FIXEST)
def test_fixest_family_without_pyfixest(frames, monkeypatch, name, formula, options):
    """The default backend of an install without the ``fixest`` extra."""
    monkeypatch.setitem(sys.modules, "pyfixest", None)
    ascii_data, zh_data = frames
    fit = getattr(sp, name)
    _same_fit(
        fit(formula, data=ascii_data, **options),
        fit(zh(formula), data=zh_data, **zh(options)),
    )


FORMULAS = [
    ("regress", "y ~ x1*x2 + i.g", {}),
    ("regress", "y ~ c.x1##i.g", {"cluster": "firm"}),
    ("regress", "y ~ x1 + C(g) + I(x1**2) + np.log(x2)", {}),
    ("ivreg", "y ~ x1 + (d ~ z1 + z2)", {}),
    ("hdfe_ols", "y ~ x1 | firm + i.g#c.x2", {}),
    ("logit", "b ~ x1 + C(g)", {}),
    ("poisson", "cnt ~ x1 + x2", {}),
    ("cox", "dur + ev ~ x1 + x2", {}),
    ("cox", "Surv(dur, ev) ~ x1 + x2", {}),
    ("gam", "y ~ s(x1) + x2", {}),
    ("mixed", "y ~ x1 + x2 + (1 | firm)", {}),
    ("ologit", "factor(g) ~ x1", {}),
    ("nls", "y ~ {a} + {k}*x1", {}),
]


@pytest.mark.parametrize("name, formula, options", FORMULAS)
def test_formula_estimators(frames, name, formula, options):
    ascii_data, zh_data = frames
    fit = getattr(sp, name)
    a = fit(formula, data=ascii_data, **options)
    c = fit(zh(formula), data=zh_data, **zh(options))
    np.testing.assert_allclose(
        np.asarray(c.params, float), np.asarray(a.params, float), rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(c.std_errors, float), np.asarray(a.std_errors, float), rtol=1e-9
    )


@pytest.mark.parametrize("expression", ["_b[x1]/_b[x2]", "x1/x2"])
def test_nlcom(frames, expression):
    ascii_data, zh_data = frames
    a = sp.nlcom(sp.regress("y ~ x1 + x2", data=ascii_data), expression)
    c = sp.nlcom(sp.regress(zh("y ~ x1 + x2"), data=zh_data), zh(expression))
    for key in ("estimate", "se", "ci"):
        assert c[key] == pytest.approx(a[key], rel=1e-9)


@pytest.mark.parametrize(
    "do",
    [
        "reg y c.x1##i.g, vce(cluster firm)",
        "tab g\nreg y ib2.g x1",
        "gen lx = ln(x2)\nreg y lx",
        "bysort firm: egen mm = mean(x2)\nreg y mm",
        "global ctrl x1 x2\nreg y $ctrl if year > 2003",
        "foreach v of varlist x1 x2 {\n reg y `v'\n}",
        "stset dur, failure(ev)\nstcox x1 x2",
    ],
)
def test_stata_script(frames, do):
    ascii_data, zh_data = frames

    def last(data, text):
        out = sp.stata(text, data=data)
        out = out if hasattr(out, "params") else out.result
        return out[-1] if isinstance(out, list) else out

    a, c = last(ascii_data, do), last(zh_data, zh(do))
    np.testing.assert_allclose(
        np.asarray(c.params, float), np.asarray(a.params, float), rtol=1e-9, atol=1e-12
    )


def test_translators_keep_the_names():
    out = sp.from_stata("reg 就业 c.教育年限##i.地区, vce(cluster 企业)")
    assert (
        out["python_code"] == "sp.regress('就业 ~ 教育年限 + C(地区) + "
        "教育年限:C(地区)', cluster='企业', data=df)"
    )


def test_a_name_that_starts_with_another_column(frames):
    """``GDP增长`` is one name, not the column ``GDP`` and a rest."""
    data = frames[0].rename(columns={"x1": "GDP增长"})
    data["GDP"] = np.where(np.arange(len(data)) % 2, np.nan, data["x2"])
    a = sp.feols("y ~ x1 + I(x1**2) | firm", data=frames[0])
    c = sp.feols("y ~ GDP增长 + I(GDP增长**2) | firm", data=data)
    assert c.data_info["nobs"] == a.data_info["nobs"] == len(data)
    np.testing.assert_allclose(c.params.to_numpy(), a.params.to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("name", ["économie", "Größe", "зарплата", "雇用", "고용"])
def test_other_scripts(frames, monkeypatch, name):
    monkeypatch.setitem(sys.modules, "pyfixest", None)
    data = frames[0]
    a = sp.feols("y ~ x1 | firm", data=data)
    c = sp.feols(f"y ~ {name} | firm", data=data.rename(columns={"x1": name}))
    np.testing.assert_allclose(c.params.to_numpy(), a.params.to_numpy(), rtol=1e-12)
    assert list(c.params.index) == [name]


#: Patterns for names that are ASCII by definition, not columns of the data.
_ASCII_BY_DEFINITION = {
    "registry.py",  # docstring and ``sp.<function>`` parsing
    "_schema_enrich.py",
    "_result_contract.py",
    "_replay.py",  # ``=<placeholder>``
    "_stata_run.py",  # ``<placeholder>``
    "_prompts.py",
    "remediation.py",  # ``sp.<function>``
    "validate_api_claims.py",
    "_formula_calls.py",  # ``np.<function>``
}


def test_no_new_ascii_only_column_pattern():
    """A column name in a regex is ``[^\\W\\d]\\w*``, not ``[A-Za-z_]\\w*``."""
    root = Path(sp.__file__).resolve().parent
    ascii_name = re.compile(r"\[A-Za-z_\.?\]\[?(?:\\w|A-Za-z)")
    found = []
    for path in sorted(root.rglob("*.py")):
        if path.name in _ASCII_BY_DEFINITION:
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if ascii_name.search(line):
                found.append(f"{path.relative_to(root)}:{i}: {line.strip()}")
    assert not found, "\n".join(found)
