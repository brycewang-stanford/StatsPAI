"""Export the two real datasets with the StatsPAI under test. Usage: prep_data.py DATA_DIR"""
import sys
import numpy as np
import statspai as sp

out = sys.argv[1]
card = sp.datasets.card_1995()                 # NLSYM extract, 3,010 men
card.to_csv(f"{out}/card.csv", index=False, float_format="%.17g")

d = sp.datasets.china_shock()                  # Autor-Dorn-Hanson commuting-zone file (fetched)
regs = ["reg_midatl", "reg_encen", "reg_wncen", "reg_satl", "reg_escen", "reg_wscen", "reg_mount", "reg_pacif"]
m = d[regs].to_numpy()
assert set(np.unique(m.sum(axis=1))) <= {0, 1}
d["division"] = np.where(m.any(axis=1), m.argmax(axis=1) + 1, 0)   # 0 = New England (omitted dummy)
keep = ["czone", "statefip", "yr", "division", "timepwt48", "l_shind_manuf_cbp",
        "d_sh_empl_mfg", "d_tradeusch_pw", "d_tradeotch_pw_lag"]
adh = d[keep].copy()
assert not adh.isna().any().any()
adh.to_csv(f"{out}/adh.csv", index=False, float_format="%.17g")
print("card", card.shape, "adh", adh.shape, "divisions", adh.division.nunique(), "states", adh.statefip.nunique())
