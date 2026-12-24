"""Write garch_variants.csv: the series of the GARCH tests in tests/ whose
Stata and rugarch numbers are typed into those tests, in one file, so that
_generate_garch_variants_Stata.do and _generate_garch_variants_R.R read the
same doubles. Run from the repository root:

    python tests/reference_parity/_fixtures/_generate_garch_variants_data.py
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tests import test_b6_garch_fixes as b6  # noqa: E402
from tests import test_book_dec05_garch as dec05  # noqa: E402
from tests import test_book_dec05r2_ts_garch as dec05r2  # noqa: E402
from tests import test_book_dec08_garch as dec08  # noqa: E402

a, b = dec08._sim_negative_arch()
y, x1, x2 = dec08._sim_regression()
fed = dec08._fedfunds()
series = {
    "arma": dec05r2.sim(),
    "power": dec05r2.sim3(),
    "skewt": dec05r2.sim4(),
    "tiny_t": dec05._sim(1500, 5e-4, 2e-6, 0.08, 0.9, ar=0.05, nu=6, seed=11),
    "tiny_n": dec05._sim(1500, 3e-4, 2e-6, 0.06, 0.92, seed=12),
    "igarch": dec05._sim(400, 0.5, 0.05, 0.25, 0.78, ar=0.5, seed=2, burn=0),
    "neg_arch": a,
    "neg_gjr": b,
    "reg_y": y,
    "x1": x1,
    "x2": x2,
    "fed": fed["y"],
    "fed_lag": fed["Ly"],
    "eg": dec08._sim_egarch(),
    "cryer": b6._cryer_garch11(),
}
frame = pd.DataFrame(
    {k: pd.Series(v).reset_index(drop=True) for k, v in series.items()}
)
frame.to_csv(HERE / "garch_variants.csv", index=False, float_format="%.17g")
