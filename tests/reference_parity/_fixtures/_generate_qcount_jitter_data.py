"""The uniform noise that ``sp.qcount(reps=1, seed=s)`` adds to
``b7_count_data.csv`` for s = 1..20, one column per seed, for
``_generate_qcount_jitter_R.R``.

    python tests/reference_parity/_fixtures/_generate_qcount_jitter_data.py
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
U = np.column_stack([np.random.default_rng(s).random(600) for s in range(1, 21)])
np.savetxt(HERE / "qcount_jitter_draws.csv", U, delimiter=",", fmt="%.17g")
