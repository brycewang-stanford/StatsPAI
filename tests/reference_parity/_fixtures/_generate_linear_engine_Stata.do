* Reference values for the linear engine: iterated GMM, weighted absorption
* in IV, weighted HC2 with Bell-McCaffrey df, Hansen J with few clusters,
* LIML, Driscoll-Kraay. Produced with Stata 18 and, from SSC, ivreghdfe
* 1.1.4, ivreg2 4.1.12, ranktest 2.0.04, reghdfe 6.13.1 and xtscc 1.4.
* Run inside this folder after _generate_linear_engine_data.py:
*   stata-mp -b do _generate_linear_engine_Stata.do
version 18
clear all
set processors 2
tempname fh
file open `fh' using linear_engine_Stata.csv, write replace text
file write `fh' "spec,stat,term,value" _n
capture program drop dump
program dump
    syntax anything(name=args), terms(string) [scalars(string)]
    gettoken fh spec : args
    local spec `spec'
    foreach nm of local terms {
        file write `fh' `"`spec',b,`nm',"' %24.17g (_b[`nm']) _n
        file write `fh' `"`spec',se,`nm',"' %24.17g (_se[`nm']) _n
    }
    foreach s of local scalars {
        file write `fh' `"`spec',e,`s',"' %24.17g (e(`s')) _n
    }
end
import delimited using linear_engine_data.csv, asdouble clear
* 1. iterated GMM, both iterations to 1e-13
foreach wt in none aw pw fw {
    local W = cond("`wt'"=="none", "", "[" + "`wt'" + "=" + cond("`wt'"=="fw","fw","w") + "]")
    foreach o in "robust" "cluster c" {
        local tag = word("`o'", 1)
        foreach s in "" "small" {
            quietly ivregress gmm y x1 (d d2 = z1 z2 z3) `W', igmm ///
                eps(1e-13) weps(1e-13) wmatrix(`o') `s'
            dump `fh' "igmm:`wt':`tag':`s'", terms(d d2 x1 _cons) scalars(J iterations)
        }
    }
}
* 2. absorbed effects with weights
foreach wt in aw fw {
    local W = "[" + "`wt'" + "=" + cond("`wt'"=="fw","fw","w") + "]"
    foreach o in "iid" "robust" "cluster" {
        local O = cond("`o'"=="iid", "", cond("`o'"=="cluster", "cluster(c)", "robust"))
        quietly ivreghdfe y x1 (d d2 = z1 z2 z3) `W', absorb(f t) `O'
        dump `fh' "absorb:`wt':`o'", terms(d d2 x1) scalars(N widstat j)
    }
}
quietly ivreghdfe y x1 (d = z1 z2 z3) [aw=w], absorb(f t) liml
dump `fh' "absorb:aw:liml", terms(d x1) scalars(kclass)
quietly ivreghdfe y x1 (d = z1 z2 z3) [aw=w], absorb(f t) gmm2s robust
dump `fh' "absorb:aw:gmm2s", terms(d x1) scalars(j)
* 3. Hansen J with fewer clusters than moments: exogenous regressors
*    partialled out, the only case in which ivreg2 reports it
quietly tabulate t, generate(tt)
drop tt1
quietly ivreg2 y x1 tt* (d = z1 z2 z3), cluster(g) small partial(x1 tt*)
dump `fh' "fewclusters", terms(d) scalars(j jdf)
capture ivregress gmm y x1 i.t (d = z1 z2 z3), wmatrix(cluster g)
file write `fh' "fewclusters_gmm,rc,rc," (_rc) _n
* 4. LIML
foreach v in unadjusted robust "cluster c" {
    local tag = word("`v'", 1)
    quietly ivregress liml y x1 (d = z1 z2 z3), vce(`v') small
    dump `fh' "liml:`tag'", terms(d x1 _cons) scalars(kappa)
}
* 5. HC2 with Bell-McCaffrey degrees of freedom, weighted
import delimited using linear_engine_hc2_data.csv, asdouble clear
foreach wt in none aw pw pw10 fw {
    local W = cond("`wt'"=="none", "", cond("`wt'"=="pw10", "[pw=w10]", ///
        "[" + "`wt'" + "=" + cond("`wt'"=="fw","fw","w") + "]"))
    quietly regress y x z `W', vce(hc2, dfadjust)
    matrix T = r(table)
    local j = 0
    foreach nm in x z _cons {
        local ++j
        file write `fh' "hc2:`wt',b,`nm'," %24.17g (T[1,`j']) _n
        file write `fh' "hc2:`wt',se,`nm'," %24.17g (T[2,`j']) _n
        file write `fh' "hc2:`wt',p,`nm'," %24.17g (T[4,`j']) _n
        file write `fh' "hc2:`wt',df,`nm'," %24.17g (T[7,`j']) _n
    }
}
* 6. Driscoll-Kraay, pooled
import delimited using panel_hac_data.csv, asdouble clear
xtset id t
foreach L in 1 3 {
    quietly xtscc y x x2, lag(`L')
    dump `fh' "xtscc:`L'", terms(x x2 _cons) scalars(df_r)
}
file close `fh'
foreach cmd in ivreghdfe ivreg2 xtscc reghdfe ranktest {
    which `cmd'
}
