"""Write pls_plsr.csv and cv_error_cvglm.csv for test_pls_cv_error_R_parity.py.

The rows are the frozen ``PLS`` and ``CV`` blocks of
``tests/_book_dec05r2_learn_data.py`` (simulated once with numpy, rounded to
four decimals), written unchanged so that R and Python read the same bytes.
Run once from the repository root:
``python tests/reference_parity/_fixtures/_generate_pls_cv_error_data.py``.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from _book_dec05r2_learn_data import CV_CSV, PLS_CSV  # noqa: E402

if __name__ == "__main__":
    (HERE / "pls_plsr.csv").write_text(PLS_CSV, encoding="utf-8", newline="\n")
    (HERE / "cv_error_cvglm.csv").write_text(CV_CSV, encoding="utf-8", newline="\n")
