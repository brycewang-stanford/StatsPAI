"""Cross-language parity: panel FGLS and random-effects binary models vs Stata.

Fixture: ``_fixtures/_generate_panel_stata.do`` (Stata 18, all commands
official). Balanced N=60, T=12, with ``x1`` correlated with the unit effect.

Two defects this file was written to close, and they are different in kind:

* **A default that did not match the command it claimed to be.**
  ``sp.panel_fgls`` iterated its variance estimates to convergence, which
  is Stata's ``igls`` option, while its docstring said "Equivalent to
  Stata's ``xtgls y x, panels(het)``" — the two-step estimator. 2.8% apart
  on the slope. Both are now reachable and the default is Stata's.
  The old behaviour is pinned too, against ``xtgls, igls``, so the change
  is a relabelling and not a loss.

* **A missing intercept.** ``sp.panel_logit(method='re')`` and
  ``sp.panel_probit(method='re')`` built their design from the regressor
  list alone. That is right for conditional FE logit, where the constant is
  differenced out, and wrong for a random-effects model, where it is a
  parameter. Every slope was biased.

  What identified it was not the size of the gap but its *stubbornness*:
  0.39%, unchanged from 12 to 30 quadrature points. A non-adaptive
  Gauss-Hermite rule that is merely coarse converges as points are added.
  One that is integrating the wrong likelihood does not.

Both sides now integrate with the same mean-variance adaptive rule, so the RE
fits are compared node for node: 1e-8 at Stata's default of 12 points and at
60, estimates and standard errors.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def sjson():
    path = _FIX / "panel_stata.json"
    if not path.exists():  # pragma: no cover
        pytest.skip("run _generate_panel_stata.do first")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    path = _FIX / "panel_stata_data.csv"
    if not path.exists():  # pragma: no cover
        pytest.skip("run _generate_panel_stata.do first")
    return pd.read_csv(path)


def _fgls(data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.panel_fgls(data, y="y", x=["x1", "x2"], id="id", time="t", **kw)


def _binary(fn, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(data, y="ybin", x=["x1", "x2"], id="id", time="t", **kw)


# ── panel FGLS ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name,key", [("x1", "x1"), ("x2", "x2"), ("_cons", "cons")])
def test_panel_fgls_two_step_matches_xtgls(sjson, data, name, key):
    res = _fgls(data)
    got = res.params.get(name, res.params.get("const"))
    assert float(got) == pytest.approx(sjson["xtgls"][key], rel=1e-10)


@pytest.mark.parametrize("name,key", [("x1", "se_x1"), ("x2", "se_x2")])
def test_panel_fgls_standard_errors_match_xtgls(sjson, data, name, key):
    res = _fgls(data)
    assert float(res.std_errors[name]) == pytest.approx(sjson["xtgls"][key], rel=1e-10)


def test_panel_fgls_igls_matches_xtgls_igls(sjson, data):
    """The old default, under the name Stata gives it."""
    res = _fgls(data, igls=True)
    assert float(res.params["x1"]) == pytest.approx(sjson["xtgls_igls"]["x1"], rel=1e-6)


def test_two_step_and_igls_are_different_estimators(data):
    """Regression guard, no reference needed.

    If ``igls`` ever becomes the default again the two collapse onto each
    other and this fails.
    """
    two_step = float(_fgls(data).params["x1"])
    iterated = float(_fgls(data, igls=True).params["x1"])
    assert two_step != pytest.approx(iterated, rel=1e-4)


# ── random-effects binary models ─────────────────────────────────────────


@pytest.mark.parametrize("nodes", [12, 60])
@pytest.mark.parametrize(
    "fn,key",
    [(sp.panel_logit, "xtlogit_re"), (sp.panel_probit, "xtprobit_re")],
)
def test_re_binary_matches_stata_node_for_node(fn, key, nodes, sjson, data):
    """Both sides use mean-variance adaptive Gauss-Hermite quadrature, so the
    fits agree at any number of nodes, Stata's default of 12 included, the
    constant and every standard error too."""
    ref = sjson[key if nodes == 12 else f"{key}_q{nodes}"]
    res = _binary(fn, data, method="re", n_quadrature=nodes)
    for ours, theirs in (("x1", "x1"), ("x2", "x2"), ("_cons", "cons")):
        assert float(res.params[ours]) == pytest.approx(ref[theirs], rel=1e-8)
        assert float(res.std_errors[ours]) == pytest.approx(
            ref[f"se_{theirs}"], rel=1e-8
        )
    info = res.model_info
    assert info["log_likelihood"] == pytest.approx(ref["ll"], rel=1e-11)
    for name in ("sigma_u", "rho", "lnsig2u", "se_lnsig2u"):
        assert info[name] == pytest.approx(ref[name], rel=1e-8), name


def test_conditional_fe_logit_has_no_intercept(data):
    """Deliberately unchanged: the constant is differenced out there.

    The RE fix must not leak into the FE path, which shares the grouping
    helper.
    """
    res = _binary(sp.panel_logit, data, method="fe")
    assert "_cons" not in res.params.index
