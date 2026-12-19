"""Write notch_kw.csv: earnings with a notch and optimisation frictions.

Counterfactual earnings have a density on [8000, 12000] that falls by a third
from one end to the other. The average tax rate goes from 10% to 14% at 10,000.
People up to 10,750 respond, except for a quarter who cannot: the responders
move to the notch point itself (60%) or at most 100 below it. Rounded to cents.

    python tests/reference_parity/_fixtures/_generate_notch_kw_data.py
"""

from pathlib import Path

import numpy as np

rng = np.random.default_rng(20261220)
n = 30000
u = rng.uniform(size=n)
# density proportional to 1 - s / 3 on s in [0, 1]: solve s - s^2 / 6 = u * 5 / 6
s = 3.0 - np.sqrt(9.0 - 5.0 * u)
z = 8000.0 + 4000.0 * s
moves = (z > 10000) & (z <= 10750) & (rng.uniform(size=n) < 0.75)
at_notch = rng.uniform(size=n) < 0.6
z = np.where(moves, np.where(at_notch, 10000.0, 10000 - rng.uniform(0, 100, n)), z)
out = Path(__file__).resolve().parent / "notch_kw.csv"
out.write_text("z\n" + "\n".join(f"{v:.2f}" for v in z) + "\n", encoding="utf-8")
