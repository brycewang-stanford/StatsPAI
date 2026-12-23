import numpy as np, pandas as pd, sys

rng = np.random.default_rng(20261223)
T = 150
u = np.zeros(T)
for t in range(1, T):
    u[t] = 0.6 * u[t - 1] + rng.normal()
y = u + 0.7 * rng.standard_t(5, size=T)
pd.DataFrame(dict(t=np.arange(1, T + 1), y=y)).to_csv(
    sys.argv[1], index=False, float_format="%.17g"
)
