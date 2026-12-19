"""The graphs ``sp.mmhc`` ends at, for bnlearn to score.

Input of ``_generate_mmhc_endpoints_bnlearn.R``. For each of the 24 data
sets of ``_generate_mmhc_data.py`` and both restriction steps, the arcs of
the DAG ``sp.mmhc`` returns are written to ``mmhc_endpoints.json``. The R
side scores those very graphs with ``bnlearn::score``, so the comparison in
``test_mmhc_endpoint_bnlearn_parity.py`` does not rest on StatsPAI's own
BIC where the two searches end at different graphs. The test fails if
``sp.mmhc`` no longer returns these arcs (regenerate both files then).

    python tests/reference_parity/_fixtures/_generate_mmhc_endpoints.py
"""

import importlib.util
import json
from pathlib import Path

import statspai as sp

HERE = Path(__file__).parent


def main() -> None:
    spec = importlib.util.spec_from_file_location(
        "_generate_mmhc_data", HERE / "_generate_mmhc_data.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    out = {}
    for name, frame in sorted(gen.datasets().items()):
        out[name] = {
            restrict: sorted(
                [list(e) for e in sp.mmhc(frame, restrict=restrict)["edges"]]
            )
            for restrict in ("mmpc", "hiton")
        }
    (HERE / "mmhc_endpoints.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
