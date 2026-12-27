"""Are mlsynth's SDID placebos fitted with the placebo state in its own donor pool? Its placebo effects are compared
with both versions computed here. Usage: mlsynth_placebo.py <data>"""
import os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sdid_optimum.py"), encoding="utf-8").read()
import contextlib, io, warnings
warnings.simplefilter("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
import mlsynth
from importlib.metadata import version
d["treated"] = d["treated"].astype(int)
r = mlsynth.SDID(dict(df=d, outcome="cigsale", treat="treated", unitid="state", time="year", display_graphs=False, B=200)).fit()
def find(o, depth=0):
    if depth > 6: return None
    for k in dir(o):
        if k.startswith("_"): continue
        try: v = getattr(o, k)
        except Exception: continue
        if "placebo_att" in k or k == "placebo": return v
    for k in ("raw_results", "inference_detail", "inference", "additional_outputs", "details"):
        v = getattr(o, k, None)
        if v is not None:
            f = find(v, depth + 1) if not isinstance(v, dict) else next((x for n, x in v.items() if "placebo_att" in n), None)
            if f is not None: return f
P = np.unique(np.round(np.asarray(find(r), float), 6))
near = lambda S: sum(np.abs(S - p).min() < 1e-3 for p in P)
print("mlsynth", version("mlsynth"), "| distinct placebo effects in 200 draws:", len(P), "| equal (1e-3) to placebos without the state in its own donor pool:",
      near(out), "| equal to placebos with it left in:", near(inn))
