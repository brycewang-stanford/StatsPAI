"""Bootstrap rows of ``sp.llm_annotator_correct(bootstrap_seed=7)`` for R.

Run from the repository root before ``_generate_opt27_ml_misc_R.R``. Sixty
samples of the 200 rows the test uses, one per line, counted from zero.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
draws = [rng.integers(0, 200, size=200) for _ in range(60)]
pd.DataFrame(draws).to_csv(
    Path(__file__).with_name("opt27_ml_misc_resample.csv"), index=False
)
