import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import formula, run_all, target  # noqa: E402

import polars as pl  # noqa: E402
from hdfe_stream import feols_stream, fepois_stream  # noqa: E402

warnings.simplefilter("ignore")
print("hdfe-stream", version("hdfe-stream"))


def vc(v):
    return {"iid": "iid", "hc1": "HC1"}[v] if isinstance(v, str) else {"CRV1": "+".join(v)}


def make(fe_dof):
    def fit(case, df, spec):
        f = fepois_stream if spec[7] == "poisson" else feols_stream
        kw = {"weights": spec[4]} if spec[4] else {}
        with tempfile.TemporaryDirectory() as wd:
            r = f(formula(case), pl.from_pandas(df), workdir=wd, vcov=vc(spec[5]),
                  fe_dof=fe_dof, verbose=False, **kw)
            t = target(case)
            tab = r.tidy()
            row = tab.filter(pl.col(tab.columns[0]) == t) if isinstance(tab, pl.DataFrame) else tab.loc[[t]]
            return float(row["Estimate"][0] if isinstance(tab, pl.DataFrame) else row["Estimate"].iloc[0]), float(
                row["Std. Error"][0] if isinstance(tab, pl.DataFrame) else row["Std. Error"].iloc[0]), r.n_obs

    return fit


run_all("hdfe_stream", sys.argv[1], make("exact"))
run_all("hdfe_stream_pf", sys.argv[1], make("pyfixest"))
