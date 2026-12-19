* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_ts3_closure_parity.py
*
* Reads ts3_closure_ts.csv and ts3_closure_coint.csv (written by
* _generate_ts3_closure_data.py) and writes ts3_closure_Stata.csv: one
* "key,value" row per number, %23.16e.
*
* Run (from this directory, Stata 18):
*   stata-mp -b do _generate_ts3_closure_Stata.do
* Community command: kpss (SSC), installed into a private ado directory
* outside the repository (~/.statspai-ado-pc-ts3).
*
* ucm is iterated to tight tolerances so that the reference is the optimum
* and not where Stata's default convergence rule stops.
* ---------------------------------------------------------------------------
clear all
set more off
set type double
capture mkdir "~/.statspai-ado-pc-ts3"
adopath ++ "~/.statspai-ado-pc-ts3"
net set ado "~/.statspai-ado-pc-ts3"
capture which kpss
if _rc ssc install kpss

capture program drop emit
program emit
    args key value
    file write fh "`key'," %23.16e (`value') _n
end
* every coefficient and standard error of the model in memory
capture program drop emitb
program emitb
    args tag
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local j = 0
    foreach nm of local names {
        local ++j
        emit `tag'.b.`nm' `b'[1,`j']
        emit `tag'.se.`nm' sqrt(`V'[`j',`j'])
    }
    emit `tag'.ll e(ll)
    emit `tag'.converged e(converged)
end
capture file close fh
file open fh using "ts3_closure_Stata.csv", write replace
file write fh "key,value" _n
emit version.stata c(stata_version)

import delimited using "ts3_closure_ts.csv", clear asdouble
tsset t

* ================================================================ runs test
runtest y
foreach s in N n_runs N_below N_above z p {
    emit run.y.`s' r(`s')
}
runtest y, mean continuity
foreach s in N n_runs N_below N_above z p {
    emit run.y_mean_cc.`s' r(`s')
}
runtest k
foreach s in N n_runs N_below N_above z p {
    emit run.k.`s' r(`s')
}
runtest k, threshold(2)
foreach s in N n_runs N_below N_above z p {
    emit run.k_thr2.`s' r(`s')
}
runtest k, drop
foreach s in N n_runs N_below N_above z p {
    emit run.k_drop.`s' r(`s')
}
runtest walk, mean
foreach s in N n_runs N_below N_above z p {
    emit run.walk_mean.`s' r(`s')
}
runtest stat, threshold(6) continuity
foreach s in N n_runs N_below N_above z p {
    emit run.stat_thr6_cc.`s' r(`s')
}

* ======================================================== portmanteau test
wntestq stat, lags(12)
emit q.stat.12.stat r(stat)
emit q.stat.12.df r(df)
emit q.stat.12.p r(p)
wntestq y, lags(5)
emit q.y.5.stat r(stat)
emit q.y.5.df r(df)
emit q.y.5.p r(p)
wntestq u
emit q.u.default.stat r(stat)
emit q.u.default.df r(df)
emit q.u.default.p r(p)

* ============================================================ unit-root tests
foreach v in walk stat {
    foreach k in 0 2 {
        dfuller `v', lags(`k')
        emit adf.`v'.c.`k'.stat r(Zt)
        emit adf.`v'.c.`k'.p r(p)
        dfuller `v', lags(`k') trend
        emit adf.`v'.ct.`k'.stat r(Zt)
        emit adf.`v'.ct.`k'.p r(p)
        dfuller `v', lags(`k') noconstant
        emit adf.`v'.n.`k'.stat r(Zt)
        dfuller `v', lags(`k') drift
        emit adf.`v'.drift.`k'.stat r(Zt)
        emit adf.`v'.drift.`k'.p r(p)
    }
    * dfgls prints one row per lag order, all on the sample of maxlag()
    dfgls `v', maxlag(4)
    matrix R = r(results)
    forvalues i = 1/4 {
        local kk = R[`i',1]
        emit dfgls.`v'.ct.`kk'.stat R[`i',5]
    }
    emit dfgls.`v'.ct.maiclag r(maiclag)
    emit dfgls.`v'.ct.siclag r(siclag)
    emit dfgls.`v'.ct.optlag r(optlag)
    dfgls `v', maxlag(4) notrend
    matrix R = r(results)
    forvalues i = 1/4 {
        local kk = R[`i',1]
        emit dfgls.`v'.c.`kk'.stat R[`i',5]
    }
    emit dfgls.`v'.c.maiclag r(maiclag)
    emit dfgls.`v'.c.siclag r(siclag)
    emit dfgls.`v'.c.optlag r(optlag)
    foreach k in 0 4 {
        pperron `v', lags(`k')
        emit pp.`v'.c.`k'.Zt r(Zt)
        emit pp.`v'.c.`k'.Zrho r(Zrho)
        emit pp.`v'.c.`k'.p r(pval)
        pperron `v', lags(`k') trend
        emit pp.`v'.ct.`k'.Zt r(Zt)
        emit pp.`v'.ct.`k'.Zrho r(Zrho)
        emit pp.`v'.ct.`k'.p r(pval)
        pperron `v', lags(`k') noconstant
        emit pp.`v'.n.`k'.Zt r(Zt)
        emit pp.`v'.n.`k'.Zrho r(Zrho)
    }
    pperron `v'
    emit pp.`v'.c.default.Zt r(Zt)
    emit pp.`v'.c.default.lags r(lags)
    kpss `v', maxlag(4)
    emit kpss.`v'.ct.0 r(kpss0)
    emit kpss.`v'.ct.4 r(kpss4)
    kpss `v', maxlag(4) notrend
    emit kpss.`v'.c.0 r(kpss0)
    emit kpss.`v'.c.4 r(kpss4)
}

* ====================================================== unobserved components
local tight "nrtolerance(1e-11) tolerance(1e-13) ltolerance(1e-13) iterate(500)"
ucm u, model(strend) seasonal(4) `tight'
emitb ucm.strend_s4
* the irregular variance of this model is at zero and Stata's iterations
* back up 500 times without converging: e(converged) = 0, kept on purpose
ucm u2 x, model(llevel) seasonal(4) `tight'
emitb ucm.llevel_s4_x
ucm u2 x, model(strend) seasonal(4) `tight'
emitb ucm.strend_s4_x
ucm walk x, model(llevel) `tight'
emitb ucm.llevel_walk_x
ucm u, model(rwdrift) seasonal(4) `tight'
emitb ucm.rwdrift_s4
ucm walk, model(llevel) `tight'
emitb ucm.llevel_walk
ucm stat, model(lldtrend) `tight'
emitb ucm.lldtrend_stat

* ========================= Phillips-Ouliaris Z statistics from the residuals
import delimited using "ts3_closure_coint.csv", clear asdouble
gen t = _n
tsset t
regress y x1 x2
predict double uc, resid
regress y x1 x2 t
predict double uct, resid
regress y x1 x2, noconstant
predict double un, resid
foreach s in c ct n {
    foreach k in 2 8 {
        pperron u`s', noconstant lags(`k')
        emit po.`s'.`k'.Zt r(Zt)
        emit po.`s'.`k'.Zrho r(Zrho)
    }
}

file close fh
