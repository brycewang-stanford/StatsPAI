"""sp.guard: preflight before each guarded estimator call, audit after it.

What must hold:

* Off unless asked for: without ``STATSPAI_GUARD`` nothing is wrapped.
* The guard never changes an estimate (same numbers, bit for bit).
* ``strict`` refuses a call whose preflight fails, before the estimator
  runs; ``warn`` fits it and reports.
* The preflight reads the call the way the estimator does (aliases, a
  formula passed first, polars input), so a valid call does not FAIL.
* A preflight or audit that breaks never fails the user's call.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility, PreflightFailed

G = importlib.import_module("statspai.smart.guard")
P = importlib.import_module("statspai.smart.preflight")


@pytest.fixture(autouse=True)
def _guard_off():
    yield
    sp.guard("off")


@pytest.fixture(autouse=True, scope="module")
def _unwrap_after_module():
    """Put the unwrapped estimators back when this module is done.

    Switching the guard on replaces ``sp.dml`` and the rest with wrappers that
    stay for the life of the process. Other test modules hold the originals
    from collection time (``parametrize([sp.dml, ...])``) and compare them by
    identity, so they failed whenever they ran after this module in the same
    worker (a KeyError on Windows in the full run of 2026-12-18).
    """
    import statspai

    names = [n for n in G.GUARDED if n in statspai.__dict__]
    saved = {n: statspai.__dict__[n] for n in names}
    dispatchers = {}
    for module_name, attr in G._DISPATCHERS:
        module = importlib.import_module(module_name)
        if attr in module.__dict__:
            dispatchers[(module_name, attr)] = module.__dict__[attr]
    state = dict(G._STATE)
    yield
    statspai.__dict__.update(saved)
    for (module_name, attr), fn in dispatchers.items():
        importlib.import_module(module_name).__dict__[attr] = fn
    G._STATE.clear()
    G._STATE.update(state)


def _ols_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x": rng.normal(size=n), "w": rng.normal(size=n)})
    df["y"] = 1.0 + 0.5 * df["x"] + 0.2 * df["w"] + rng.normal(size=n)
    return df


def _staggered(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(60):
        first = [4, 6, 0][unit % 3]
        for year in range(1, 9):
            te = 1.5 if first and year >= first else 0.0
            rows.append(
                {
                    "unit": unit,
                    "year": year,
                    "first_treat": first,
                    "y": 0.1 * unit + 0.3 * year + te + rng.normal(),
                }
            )
    return pd.DataFrame(rows)


def _weak_iv(seed=1, n=300):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"z": rng.normal(size=n), "x": rng.normal(size=n)})
    df["d"] = 0.05 * df["z"] + rng.normal(size=n)
    df["y"] = 1.0 + 0.5 * df["d"] + 0.3 * df["x"] + rng.normal(size=n)
    return df


def _run(code, env_value):
    env = dict(os.environ)
    env.pop("STATSPAI_GUARD", None)
    if env_value is not None:
        env["STATSPAI_GUARD"] = env_value
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


# ---------------------------------------------------------------- switching


def test_nothing_is_wrapped_without_the_environment_variable():
    out = _run(
        "import statspai as sp, importlib;"
        "g = importlib.import_module('statspai.smart.guard');"
        "print(g._STATE['installed'], hasattr(sp.feols, '_statspai_guard_wrapper'))",
        None,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False", "False"]


@pytest.mark.parametrize(
    "value, mode", [("warn", "warn"), ("1", "warn"), ("strict", "strict")]
)
def test_environment_variable_switches_the_guard_on(value, mode):
    out = _run(
        "import statspai as sp, importlib;"
        "g = importlib.import_module('statspai.smart.guard');"
        "print(g._STATE['mode'], getattr(sp.feols, '_statspai_guard_wrapper', False))",
        value,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [mode, "True"]


def test_unknown_environment_value_warns_and_stays_off():
    out = _run(
        "import warnings; warnings.simplefilter('always');"
        "import statspai as sp, importlib;"
        "g = importlib.import_module('statspai.smart.guard');"
        "print(g._STATE['mode'])",
        "loud",
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "off"
    assert "STATSPAI_GUARD='loud'" in out.stderr


def test_context_manager_restores_previous_mode():
    sp.guard("warn", quiet=True)
    with sp.guard("strict", quiet=True) as switch:
        assert switch.previous == "warn"
        assert G._STATE["mode"] == "strict"
    assert G._STATE["mode"] == "warn"
    with sp.guard("off"):
        assert G._STATE["mode"] == "off"
    assert G._STATE["mode"] == "warn"


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="mode must be one of"):
        sp.guard("loud")


# ------------------------------------------------------- estimates unchanged


def _numbers(result):
    out = {}
    for attr in ("params", "std_errors", "bse"):
        value = getattr(result, attr, None)
        if isinstance(value, pd.Series):
            out[attr] = value.to_numpy(dtype=float)
    for attr in ("estimate", "se"):
        value = getattr(result, attr, None)
        if isinstance(value, (int, float, np.floating)):
            out[attr] = np.array([float(value)])
    assert out, f"no numbers read from {type(result).__name__}"
    return out


CALLS = {
    "regress": lambda: sp.regress("y ~ x + w", data=_ols_frame(), robust="hc1"),
    "feols": lambda: sp.feols(
        "y ~ x | g", data=_ols_frame().assign(g=np.arange(200) % 7)
    ),
    "ivreg": lambda: sp.ivreg("y ~ x + (d ~ z)", data=_weak_iv(seed=3)),
    "did_2x2": lambda: sp.did(
        _staggered().assign(
            treated=lambda d: (d["first_treat"] > 0).astype(int),
            post=lambda d: (d["year"] >= 4).astype(int),
        ),
        y="y",
        treat="treated",
        time="post",
    ),
    "callaway_santanna": lambda: sp.callaway_santanna(
        _staggered(), y="y", g="first_treat", t="year", i="unit"
    ),
    "did_imputation_aliases": lambda: sp.did_imputation(
        data=_staggered(), y="y", id="unit", time="year", cohort="first_treat"
    ),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_guard_leaves_estimates_bit_identical(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = _numbers(CALLS[name]())
        with sp.guard(quiet=True):
            guarded = CALLS[name]()
    on = _numbers(guarded)
    assert off.keys() == on.keys()
    for key in off:
        np.testing.assert_array_equal(off[key], on[key])
    report = guarded.guard
    assert report["outcome"] == "fitted"
    # Each of these calls is one preflight knows: a valid call never FAILs.
    assert report["preflight"] is not None
    assert report["preflight"]["verdict"] in ("PASS", "WARN")
    assert report["audit"] is not None


# ------------------------------------------------------------------- strict


def test_strict_refuses_before_the_estimator_runs():
    df = _ols_frame()
    # Without the guard the estimator itself rejects the call ...
    with pytest.raises(ColumnNotFound):
        sp.regress("y ~ x + nope", data=df)
    # ... under strict the guard does, before the estimator is reached.
    with sp.guard("strict", quiet=True):
        with pytest.raises(PreflightFailed) as info:
            sp.regress("y ~ x + nope", data=df)
    err = info.value
    assert isinstance(err, MethodIncompatibility) and isinstance(err, ValueError)
    assert err.diagnostics["preflight"]["verdict"] == "FAIL"
    assert err.recovery_hint
    assert "nope" in str(err)


def test_warn_fits_and_reports_a_failed_preflight_when_the_call_raises(capsys):
    with sp.guard("warn"):
        with pytest.raises(ColumnNotFound):
            sp.regress("y ~ x + nope", data=_ols_frame())
    err = capsys.readouterr().err
    assert "[statspai guard] sp.regress | preflight FAIL | raised ColumnNotFound" in err
    assert "nope" in err


# ---------------------------------------------------------------- reporting


def test_weak_instrument_is_flagged_do_not_report(capsys):
    with sp.guard("warn"):
        fit = sp.ivreg("y ~ x + (d ~ z)", data=_weak_iv())
    report = fit.guard
    assert report["action"] == "do_not_report"
    assert not report.clean
    first_stage = {c["name"]: c for c in report["preflight"]["checks"]}
    assert first_stage["first_stage_strength"]["status"] == "warning"
    err = capsys.readouterr().err.splitlines()
    assert err[0].startswith(
        "[statspai guard] sp.ivreg | preflight WARN | audit do_not_report"
    )
    assert any("first_stage_strength" in line for line in err)


def test_one_header_per_outer_call(capsys):
    with sp.guard("warn"):
        sp.did(_staggered(), y="y", treat="first_treat", time="year", id="unit")
    headers = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("[statspai guard] sp.") and " | " in line
    ]
    assert len(headers) == 1 and headers[0].startswith("[statspai guard] sp.did |")


def test_staggered_did_uses_the_staggered_checks():
    with sp.guard(quiet=True):
        fit = sp.did(_staggered(), y="y", treat="first_treat", time="year", id="unit")
    names = {c["name"] for c in fit.guard["preflight"]["checks"]}
    assert "cohort_coding" in names
    assert fit.guard["preflight"]["verdict"] != "FAIL"


def test_quiet_prints_nothing(capsys):
    with sp.guard(quiet=True):
        fit = sp.regress("y ~ x", data=_ols_frame())
    assert capsys.readouterr().err == ""
    assert fit.guard["preflight"]["verdict"] == "PASS"


def test_sp_iv_dispatcher_is_guarded_and_module_stays_a_module():
    with sp.guard(quiet=True):
        fit = sp.iv("y ~ x + (d ~ z)", data=_weak_iv(seed=3))
        assert hasattr(sp.iv, "iv_diag")  # sp.iv is still the module
    assert fit.guard["call"] == "sp.iv"
    assert fit.guard["preflight"]["method"] == "iv"


def test_polars_input_is_checked_as_a_frame():
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    with sp.guard(quiet=True):
        fit = sp.regress("y ~ x + w", data=pl.from_pandas(_ols_frame()))
    assert fit.guard["preflight"]["verdict"] == "PASS"


# -------------------------------------------------------------- degradation


def test_a_broken_preflight_never_fails_the_call(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(P, "preflight", broken)
    with sp.guard(quiet=True):
        with pytest.warns(Warning, match="guard preflight"):
            fit = sp.regress("y ~ x", data=_ols_frame())
    assert fit.guard["preflight"] is None
    assert fit.guard["outcome"] == "fitted"


# ---------------------------------------------------- preflight formula parse


@pytest.mark.parametrize(
    "formula, missing",
    [
        ("y ~ x + w", []),
        ("np.log(y) ~ x", []),
        ("y ~ log1p(x) + bs(w, df=3)", []),
        ("y ~ C(x, Treatment(reference='a'))", []),
        ("y ~ C(x, Treatment(reference=True))", []),
        ("y ~ x | fe1^fe2", []),
        ("y ~ i(year, ref=2000) | fe1", []),
        ("y ~ first.treat + x", []),
        ("y ~ Q('my col')", []),
        ("y ~ Q('nope')", ["nope"]),
        ("y ~ x + q", ["q"]),
        ("y ~ x + np.nan_to_num(zz)", ["zz"]),
        ("y ~ I(x**2) + x:w", []),
    ],
)
def test_formula_column_names(formula, missing):
    cols = ["y", "x", "w", "fe1", "fe2", "year", "first.treat", "my col"]
    names = P._formula_column_names(formula, cols)
    assert [n for n in names if n not in cols] == missing


def test_preflight_passes_transformed_formulas():
    df = _ols_frame().assign(g=lambda d: np.where(d["w"] > 0, "a", "b"))
    for formula in (
        "y ~ np.log1p(x ** 2) + C(g, Treatment(reference='b'))",
        "y ~ x + w",
    ):
        out = sp.preflight(df, "regress", formula=formula)
        assert out["verdict"] == "PASS", out
