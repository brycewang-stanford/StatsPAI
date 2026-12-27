"""Write the CSV files that every package and R read."""
import hashlib, os, sys
import causaldata, numpy as np, pandas as pd, rdhonest, rdrobust, statspai as sp

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

def save(df, name):
    p = os.path.join(out, name)
    df.to_csv(p, index=False, float_format="%.17g")
    print(name, df.shape, hashlib.sha256(open(p, "rb").read()).hexdigest())

# 1. U.S. Senate elections (sharp), as StatsPAI ships it.
save(sp.datasets.lee_2008_senate()[["x", "y"]], "senate.csv")
# 2. The same elections with covariates and state, from the rdrobust package's bundled file.
d = rdrobust.rdrobust_RDsenate().rename(columns={"margin": "x", "vote": "y"})
d["state_id"] = d["state"].astype("category").cat.codes + 1
save(d[["x", "y", "class", "termshouse", "termssenate", "state_id"]], "senate_covs.csv")
# 3. Retirement and consumption in Italy (fuzzy, integer running variable), from the rdhonest package's bundled file.
r = rdhonest.load_rcp()
save(pd.DataFrame({"x": r["elig_year"].astype(float), "y": np.log(r["cn"].astype(float)),
                   "d": r["retired"].astype(float), "family_size": r["family_size"].astype(float)}), "rcp.csv")
# 4. Korean War GI Bill mortgages (fuzzy, discrete running variable), causaldata "mortgages".
m = causaldata.mortgages.load_pandas().data
save(m[["qob_minus_kw", "home_ownership", "vet_wwko", "nonwhite"]].rename(
    columns={"qob_minus_kw": "x", "home_ownership": "y", "vet_wwko": "d"}).astype(float), "mortgages.csv")
# 5. Simulated, continuous running variable, for timing at n = 100,000 only.
rng = np.random.default_rng(20261227)
x = rng.uniform(-1, 1, 100_000)
y = 0.5 * x + 0.8 * x**2 + 2.0 * (x >= 0) + rng.standard_normal(x.size)
save(pd.DataFrame({"x": x, "y": y}), "sim100k.csv")
