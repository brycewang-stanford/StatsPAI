"""``statspai.forest`` holds the forest estimators; ``sp.causal`` is a function.

The package was called ``statspai.causal`` until 1.10. The old import path
warned from then on and was removed in 2.0. While it existed, importing it
rebound ``sp.causal`` (the workflow function) to a module.
"""

from __future__ import annotations

import importlib
import inspect

import pytest

import statspai as sp


@pytest.mark.parametrize(
    ("module", "names"),
    [
        ("causal_forest", ["CausalForest", "causal_forest"]),
        ("forest_inference", ["calibration_test", "rate", "test_calibration"]),
        ("iv_forest", ["IVForestResult", "iv_forest"]),
        ("multi_arm_forest", ["MultiArmForestResult", "multi_arm_forest"]),
    ],
)
def test_forest_names_are_one_object_everywhere(module, names):
    package = importlib.import_module("statspai.forest")
    home = importlib.import_module(f"statspai.forest.{module}")
    for name in names:
        assert getattr(package, name) is getattr(home, name)
        assert getattr(sp, name) is getattr(home, name)


def test_the_old_path_is_gone_and_sp_causal_is_the_workflow():
    for path in ("statspai.causal", "statspai.causal.causal_forest"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(path)
    from statspai.workflow import causal as workflow_causal

    assert sp.causal is workflow_causal
    assert "treatment" in inspect.signature(sp.causal).parameters
