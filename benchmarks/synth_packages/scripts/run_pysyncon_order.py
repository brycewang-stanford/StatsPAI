"""One pysyncon fit starts one search. How far does the end point depend on harmless changes to the input?
The recipe of the package's Basque notebook, on the notebook's donor list and on small variations. Usage: run_pysyncon_order.py <data>"""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
from importlib.metadata import version
from pysyncon import Dataprep, Synth
import scipy
print("pysyncon", version("pysyncon"), "numpy", np.__version__, "scipy", scipy.__version__)
full = pd.read_csv(os.path.join(DATA, "basque_with_spain.csv"))
NB = ["Spain (Espana)", "Andalucia", "Aragon", "Principado De Asturias", "Baleares (Islas)", "Canarias", "Cantabria", "Castilla Y Leon",
      "Castilla-La Mancha", "Cataluna", "Comunidad Valenciana", "Extremadura", "Galicia", "Madrid (Comunidad De)", "Murcia (Region de)",
      "Navarra (Comunidad Foral De)", "Rioja (La)"]
rng = np.random.default_rng(0)
cases = {"notebook donor list": NB, "same donors, alphabetical": sorted(NB), "Spain dropped, notebook order": NB[1:],
         "Spain dropped, alphabetical": sorted(NB[1:])}
cases.update({f"same donors, shuffled {i}": list(rng.permutation(NB)) for i in range(1, 4)})
for name, don in cases.items():
    d = Dataprep(foo=full, predictors=[], predictors_op="mean", dependent="gdpcap", unit_variable="region", time_variable="year",
                 treatment_identifier="Basque Country (Pais Vasco)", controls_identifier=don, time_predictors_prior=R(1964, 1969),
                 time_optimize_ssr=R(1960, 1969), special_predictors=[(v, ys, "mean") for v, ys in BASQUE])
    m = Synth(); m.fit(d); w = dict(zip(don, m.W)); top = ", ".join(f"{k} {v:.3f}" for k, v in sorted(w.items(), key=lambda t: -t[1]) if v >= 0.005)
    print(f"{name:32s} RMSPE 1960-1969 {m.loss_V ** .5:.4f}  ATT 1970-1997 {m.att(time_period=R(1970, 1997))['att']:.4f}  {top}", flush=True)
