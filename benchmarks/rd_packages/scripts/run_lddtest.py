"""McCrary-type density test in lddtest on Senate. Needs plotly installed, otherwise 0.1.2 stops at import."""
import sys
import lddtest, pandas as pd
x = pd.read_csv(sys.argv[1] + "/senate.csv")["x"]
print(lddtest.dcdensity(x, 0)[0])
