"""``sp.ssc``: Stata / fixest small-sample presets for ``sp.feols``."""

import sys
from unittest import mock

import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility, MissingDependencyError


def test_presets_resolve_to_pyfixest_switches():
    pytest.importorskip("pyfixest")
    assert sp.ssc("areg")["k_fixef"] == "full"
    assert sp.ssc("ivregress")["k_adj"] is False
    # the stata_ prefix and an override are both accepted
    assert sp.ssc("stata_areg", k_adj=False)["k_adj"] is False


def test_unknown_preset_names_the_valid_ones():
    with pytest.raises(MethodIncompatibility, match="Unknown ssc preset"):
        sp.ssc("no_such_command")


def test_missing_pyfixest_says_which_extra_to_install():
    # pyfixest is an optional extra; its absence used to surface as a bare
    # ModuleNotFoundError from inside the function.
    # Since 2026-12 sp.ssc itself works without pyfixest (it returns the
    # plain switch dict that the native sp.fepois engine reads); the install
    # hint now comes from sp.feols when ssc= meets what only pyfixest
    # applies (two-way clustering, the IV form).
    df = sp.dgp_panel(n_units=10, n_periods=5, seed=0)
    with mock.patch.dict(sys.modules, {"pyfixest": None}):
        switches = sp.ssc("areg")
        assert switches == {
            "k_adj": True,
            "k_fixef": "full",
            "G_adj": True,
            "G_df": "min",
        }
        with pytest.raises(MissingDependencyError) as err:
            sp.feols(
                "y ~ x | unit", data=df, vcov={"CRV1": "unit + time"}, ssc=switches
            )
    assert isinstance(err.value, ImportError)
    assert "fixest" in str(err.value)


@pytest.mark.parametrize("vcov", ["iid", {"CRV1": "g"}])
def test_a_partial_ssc_dict_is_the_preset_with_that_switch(vcov):
    # pyfixest 0.60 raised KeyError('k_fixef' / 'G_df') on a partial dict;
    # the docs accept any subset of the four switches.
    pytest.importorskip("pyfixest")
    import numpy as np
    import pandas as pd

    r = np.random.default_rng(0)
    g = r.integers(0, 20, 400)
    x = r.normal(size=400)
    d = pd.DataFrame({"y": x + r.normal(size=400) + 0.1 * g, "x": x, "g": g})
    part = sp.feols("y ~ x | g", d, vcov=vcov, ssc={"k_adj": False})
    full = sp.feols("y ~ x | g", d, vcov=vcov, ssc=sp.ssc("fixest", k_adj=False))
    assert part.std_errors["x"] == full.std_errors["x"]


def test_complete_for_pyfixest_leaves_other_values_alone():
    from statspai.core.ssc_presets import complete_for_pyfixest

    full = {"k_adj": True, "k_fixef": "full", "G_adj": True, "G_df": "min"}
    assert complete_for_pyfixest(full) is full
    assert complete_for_pyfixest(None) is None
    odd = {"adj": False}  # not a switch name: pyfixest reports it itself
    assert complete_for_pyfixest(odd) is odd
