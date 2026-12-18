import json, sys, time, statistics, traceback, warnings, os
DATA = sys.argv[1]
SPECS = {
    "castle": dict(file="castle.csv", y="l_homicide", i="sid", t="year", g="gvar"),
    "mpdta": dict(file="mpdta.csv", y="lemp", i="countyreal", t="year", g="first_treat"),
}

def run_all(load, fit, pkg, version, extra=None):
    out = {"package": pkg, "version": version, "python": sys.version.split()[0], "results": {}}
    for nm, s in SPECS.items():
        rec = {}
        try:
            df = load(os.path.join(DATA, s["file"]), s)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                t0 = time.perf_counter(); att, se = fit(df, s); rec["cold_s"] = time.perf_counter() - t0
            rec["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:300]}" for x in w})
            ts = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(3):
                    t0 = time.perf_counter(); fit(df, s); ts.append(time.perf_counter() - t0)
            rec.update(att=float(att), se=float(se), median_s=statistics.median(ts), times_s=ts)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-3000:]
        out["results"][nm] = rec
    if extra is not None:
        try:
            out["extra"] = extra()
        except Exception as e:
            out["extra"] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
    print("JSON " + json.dumps(out, default=str))
