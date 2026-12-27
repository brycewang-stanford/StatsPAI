import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import run_all  # noqa: E402

import linearmodels  # noqa: E402
import pandas as pd  # noqa: E402
from linearmodels.iv import AbsorbingLS  # noqa: E402
from linearmodels.panel import PanelOLS  # noqa: E402

warnings.simplefilter("ignore")
print("linearmodels", linearmodels.__version__)


def fecols(df, fes):
    out = {}
    for f in fes:
        cols = f.split("^")
        out[f] = df[cols[0]] if len(cols) == 1 else df[cols[0]].astype(str) + "_" + df[cols[1]].astype(str)
    return pd.DataFrame(out)


def absorbing(debiased):
    def fit(case, df, spec):
        _, y, xs, fes, wt, v, iv, fam = spec
        if iv or fam != "ols":
            raise NotImplementedError("AbsorbingLS has no IV and no Poisson")
        m = AbsorbingLS(df[y], df[xs], absorb=fecols(df, fes).astype("category"),
                        weights=df[wt] if wt else None)
        kw = dict(cov_type={"iid": "unadjusted", "hc1": "robust"}[v]) if isinstance(v, str) else dict(
            cov_type="clustered", clusters=df[v])
        r = m.fit(debiased=debiased, **kw)
        return r.params[xs[0]], r.std_errors[xs[0]], r.nobs

    return fit


def panel(case, df, spec):
    _, y, xs, fes, wt, v, iv, fam = spec
    if iv or fam != "ols":
        raise NotImplementedError("PanelOLS has no IV and no Poisson")
    if len(fes) > 2:
        raise NotImplementedError("PanelOLS absorbs at most two effects")
    ent = fes[0]
    d = df.set_index([ent, "year"], drop=False)
    kw = dict(entity_effects=True)
    if len(fes) == 2:
        if fes[1] == "year":
            kw["time_effects"] = True
        else:
            oe = fecols(d, [fes[1]])
            kw["other_effects"] = oe.apply(lambda s: pd.Series(pd.factorize(s)[0], index=s.index))
    m = PanelOLS(d[y], d[xs], weights=d[wt] if wt else None, **kw)
    fkw = dict(cov_type={"iid": "unadjusted", "hc1": "robust"}[v]) if isinstance(v, str) else dict(
        cov_type="clustered", clusters=d[v])
    r = m.fit(**fkw)
    return r.params[xs[0]], r.std_errors[xs[0]], r.nobs


run_all("AbsorbingLS", sys.argv[1], absorbing(False))
run_all("AbsorbingLS_debiased", sys.argv[1], absorbing(True))
run_all("PanelOLS", sys.argv[1], panel)
