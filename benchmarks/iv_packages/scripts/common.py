# exec-ed by each runner, because `python -I` drops the script folder from sys.path.
import sys, warnings, traceback
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
DATA = sys.argv[1]
XS = ["exper", "expersq", "black", "south", "smsa"]
X = " + ".join(XS)
CASES = {"just": ["nearc4"], "over": ["nearc2", "nearc4"]}
CARD = pd.read_csv(f"{DATA}/card.csv", float_precision="round_trip")
ADH = pd.read_csv(f"{DATA}/adh.csv", float_precision="round_trip")
Y2, D2, Z2, X2, W2 = "d_sh_empl_mfg", "d_tradeusch_pw", "d_tradeotch_pw_lag", "l_shind_manuf_cbp", "timepwt48"

def out(case, key, value):
    v = np.atleast_1d(np.asarray(value)).ravel()
    for i, x in enumerate(v):
        if np.iscomplexobj(x):
            assert abs(x.imag) < 1e-12; x = x.real
        print(f"RESULT {case} {key}{'.' + str(i + 1) if len(v) > 1 else ''} {float(x):.12g}")

def attempt(case, key, f):
    """Record a number, or the exact error the package raised."""
    try:
        out(case, key, f())
    except Exception as e:
        print(f"ERROR {case} {key} {type(e).__name__}: {str(e)[:300]!r}")

def version(*names):
    from importlib.metadata import version as v
    for n in names:
        print("VERSION", n, v(n))
