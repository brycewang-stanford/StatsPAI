"""NumPy scalars in recorded arguments, and ``sp.geolift`` next to its module."""

import json
import subprocess
import sys

import numpy as np
import pytest

from statspai.output._lineage import _summarise_value


@pytest.mark.parametrize(
    "value,plain",
    [
        (np.int64(2), 2),
        (np.int32(2), 2),
        (np.float32(0.5), 0.5),
        (np.bool_(True), True),
        (np.str_("hc1"), "hc1"),
    ],
)
def test_numpy_scalars_are_recorded_as_python_values(value, plain):
    """They were stored as text such as ``"np.int64(2)"``, and a follow-up
    call built from the record failed."""
    got = _summarise_value({"p": value, "q": [value]})
    assert got == {"p": plain, "q": [plain]}
    assert type(got["p"]) is type(plain)
    assert json.loads(json.dumps(got)) == got


def test_geolift_is_callable_after_its_module_was_imported():
    code = (
        "import statspai.geolift.core\n"
        "import statspai as sp\n"
        "try:\n"
        "    sp.geolift()\n"
        "except TypeError as exc:\n"
        "    print(exc)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "geolift() missing" in out.stdout
