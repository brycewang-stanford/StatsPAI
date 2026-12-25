"""The package compiles without a warning on every supported Python.

An invalid escape such as ``\\(`` in a plain string is a ``DeprecationWarning``
up to Python 3.11 and a ``SyntaxWarning`` from 3.12, shown to the user on the
first import.
"""

import warnings
from pathlib import Path

import statspai


def test_source_compiles_without_warnings():
    package = Path(statspai.__file__).resolve().parent
    found = []
    for path in sorted(package.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compile(source, str(path), "exec")
        found += [
            f"{path.relative_to(package)}:{w.lineno}: {w.message}" for w in caught
        ]
    assert not found, "\n".join(found)
