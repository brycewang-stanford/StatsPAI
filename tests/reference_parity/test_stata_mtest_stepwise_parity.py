"""``sp.test(mtest=)`` and ``sp.stepwise(family=)`` against Stata 18.

``_fixtures/_generate_mtest_stepwise_stata.do`` runs ``test, mtest()`` and 125
``stepwise, pr() pe() [forward] [lr]: command`` searches; its text fixture
has every step Stata printed (to four digits) and the final estimates.
"""

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
NUMBERS, STEPS = defaultdict(list), {}
_run = None
for _line in (FIX / "mtest_stepwise_stata.txt").read_text(encoding="utf-8").split("\n"):
    if _line.startswith("RUN"):
        _run = _line.split()[1]
        STEPS[_run] = []
    elif _line.startswith("p = "):
        _m = re.match(r"p = ([\d.]+) (?:>=|< ) +[\d.]+, (adding|removing) (.*)", _line)
        STEPS[_run].append(
            ("add" if _m[2] == "adding" else "remove", _m[3].strip(), float(_m[1]))
        )
    elif _line.startswith("DATA"):
        _tag, *_rest = _line.split()[1:]
        NUMBERS[_tag].append(_rest)


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIX / "marginaleffects_data.csv")
    d = d.assign(x2=d.x**2, z2=d.z**2, xz=d.x * d.z, wx=d.w * d.x, wb=d.w * d.b)
    d = d.assign(g1=(d.g == 1).astype(int), g2=(d.g == 2).astype(int))
    d["nb"] = np.where(np.arange(1, 401) % 3 == 0, 3 * d.cnt, d.cnt)
    d["s"] = 0.9 * d.x - 0.5 * d.z + 0.4 * d.w
    d["r"] = d.x + 0.6 * d.s - d.wx
    return d


# -- test, mtest() ----------------------------------------------------------


@pytest.mark.parametrize("command", ["regress", "logit"])
@pytest.mark.parametrize("adjust", ["bonferroni", "holm", "sidak", "noadjust"])
def test_mtest(data, command, adjust):
    fit = (
        sp.regress("yc ~ x + z + b + wx", data)
        if command == "regress"
        else sp.logit("y ~ x + z + b + wx", data, tol=1e-12)
    )
    out = sp.test(fit, "(x = 1) (z = 0) (b = 0.9) (wx = 0)", mtest=adjust)
    rows = NUMBERS[f"{command}_{adjust}"]
    assert out["pvalue"] == pytest.approx(float(rows[0][1]), rel=1e-8)
    table = out["mtest"]
    assert list(table["hypothesis"]) == ["x = 1", "z = 0", "b = 0.9", "wx = 0"]
    ref = np.array(
        [[float(v) if v != "." else np.nan for v in r[2:]] for r in rows[2:]]
    )
    np.testing.assert_allclose(table["statistic"], ref[:, 0], rtol=1e-8)
    np.testing.assert_allclose(table["p_value"], ref[:, 2], rtol=1e-8)
    if adjust == "noadjust":
        np.testing.assert_allclose(table["p_adjusted"], table["p_value"])
        return
    expected = ref[:, 3]
    if adjust == "holm":
        # Stata prints (m - j + 1) p_(j); Holm's adjusted p-value is the
        # largest such product up to j (R p.adjust). In the linear model the
        # third product is 1 and the fourth 0.94; in the logit 0.49 and 0.35.
        order = np.argsort(ref[:, 2])
        expected = np.empty(4)
        expected[order] = np.maximum.accumulate(ref[order, 3])
        assert not np.allclose(expected, ref[:, 3])
    np.testing.assert_allclose(table["p_adjusted"], expected, rtol=1e-8)


def test_mtest_of_equalities_and_lists(data):
    fit = sp.regress("yc ~ x + z + b + wx", data)
    for tag, hypothesis, adjust, names in (
        ("regress_list_holm", "x z b", "holm", ["x = 0", "z = 0", "b = 0"]),
        (
            "regress_equal_sidak",
            "(x = z) (b = 2*wx)",
            "sidak",
            ["x - z = 0", "b - 2*wx = 0"],
        ),
    ):
        table = sp.test(fit, hypothesis, mtest=adjust)["mtest"]
        assert list(table["hypothesis"]) == names
        ref = np.array([[float(v) for v in r[2:]] for r in NUMBERS[tag][2:]])
        np.testing.assert_allclose(table["statistic"], ref[:, 0], rtol=1e-8)
        np.testing.assert_allclose(table["p_adjusted"], ref[:, 3], rtol=1e-8)
    with pytest.raises(sp.MethodIncompatibility, match="mtest"):
        sp.test(fit, "x z", mtest="fdr")


# -- stepwise ---------------------------------------------------------------

CANDIDATES = ["x", "x2", "z", "z2", "b", "xz", "w", "wx", "wb"]
GROUPS = [["x", "x2"], ["z", "z2"], "b", ["g1", "g2"], ["wx", "wb"], "w"]
OUTCOME = {"poisson": "cnt", "nbreg": "nb"}
PR = dict(method="backward", alpha_out=0.2)
MODES = {
    "pr": (CANDIDATES, PR),
    "pe": (CANDIDATES, dict(method="forward", alpha_in=0.1)),
    "prpe": (
        CANDIDATES,
        dict(method="both", start="full", alpha_in=0.1, alpha_out=0.2),
    ),
    "forward": (CANDIDATES, dict(method="both", alpha_in=0.1, alpha_out=0.2)),
    "prpe_lr": (
        CANDIDATES,
        dict(method="both", start="full", alpha_in=0.1, alpha_out=0.2, test="lr"),
    ),
    "forward_groups_lr": (
        GROUPS,
        dict(method="both", alpha_in=0.1, alpha_out=0.2, test="lr"),
    ),
    "groups": (GROUPS, PR),
    "robust": (CANDIDATES, dict(PR, fit_options={"vce": "robust"})),
    "tight": (CANDIDATES, dict(method="both", alpha_in=0.5, alpha_out=0.6)),
}


def request_of(run):
    """The sp.stepwise arguments of a Stata run, from its name."""
    kind, _, rest = run.partition("_")
    if kind not in ("path", "mix"):
        return (kind, *MODES[rest])
    parts = rest.split("_")
    family, pe = parts[0], int(parts[1])
    gap = int(parts[2]) if kind == "mix" else 1
    start = "empty" if parts[-1] == "forward" else "full"
    x = (
        ["s", "r", "x", "z", "wx", "b", "xz", "w"]
        if kind == "mix"
        else CANDIDATES + ["g1", "g2"]
    )
    kw = dict(method="both", start=start, alpha_in=pe / 100, alpha_out=(pe + gap) / 100)
    return family, x, kw


def run_stepwise(data, family, x, kw):
    return sp.stepwise(
        data,
        OUTCOME.get(family, "y"),
        x,
        family=family,
        criterion="pvalue",
        verbose=False,
        **kw,
    )


GLM_RUNS = [r for r in STEPS if not r.startswith("regress")]


def test_the_fixture_has_runs_that_add_and_drop():
    both = [r for r in GLM_RUNS if {s[0] for s in STEPS[r]} == {"add", "remove"}]
    assert len(GLM_RUNS) == 125 and len(both) >= 5


@pytest.mark.parametrize("run", GLM_RUNS)
def test_stepwise_steps_and_estimates(data, run):
    family, x, kw = request_of(run)
    if run.startswith("mix"):
        # s and r make two others redundant; Stata: "wx omitted because of
        # estimability"
        with pytest.warns(UserWarning, match=r"\['wx', 'w'\] left out"):
            out = run_stepwise(data, family, x, kw)
    else:
        out = run_stepwise(data, family, x, kw)
    steps = STEPS[run]
    moved = (
        [] if out.history.empty else list(zip(out.history.action, out.history.variable))
    )
    assert moved == [(a, v) for a, v, _ in steps]
    if steps:
        # Stata prints four digits
        np.testing.assert_allclose(
            out.history["p_value"], [p for *_, p in steps], atol=0.50001e-4 + 1e-6
        )
    ref = {v: (float(b), float(s)) for v, b, s in NUMBERS[run] if v != "lnalpha"}
    assert set(out.selected) | {"_cons"} == set(ref)
    b = out.fit.params.rename({"Intercept": "_cons"})
    se = out.fit.std_errors.rename({"Intercept": "_cons"})
    # both stop their Newton steps on their own rule; nbreg profiles alpha
    rtol = 1e-5 if family == "nbreg" else 1e-6
    for v, (coef, error) in ref.items():
        assert b[v] == pytest.approx(coef, rel=rtol, abs=1e-8)
        assert se[v] == pytest.approx(error, rel=rtol)
