* Stata 18 reference numbers for time-series functions whose other reference
* is R: closed-form statistics and small regressions.
* SSC / Stata Journal commands: dmariano, giacross, fcstats, wntstmvq, avar,
* kpss, ocsb, hegy (st0453).
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s4_ts_Stata.do
version 18
set processors 1
clear all
set type double
set linesize 200
local fx "tests/reference_parity/_fixtures"
do "`fx'/_side_s4_put.do"
global S4H s4h
file open $S4H using "`fx'/side_s4_ts_Stata.csv", write replace text
file write $S4H "key,value" _n
capture program drop loadser
program define loadser    // one series of forecasting_series.csv
    args name
    import delimited "tests/reference_parity/_fixtures/forecasting_series.csv", clear asdouble
    quietly keep if series == "`name'"
    tsset t
end

* ----------------------------------------- forecast comparison and accuracy
import delimited "`fx'/probe_ts_dm_errors.csv", clear asdouble
keep e1 e2
generate t = _n
tsset t
generate a = 0
generate p1 = -e1
generate p2 = -e2
foreach k in uniform bartlett {
    foreach c in MSE MAE {
        dmariano a p1 p2, maxlag(3) kernel(`k') crit(`c')
        put dm.`k'.`c'.s1 r(s1)
        put dm.`k'.`c'.p r(p)
        put dm.`k'.`c'.dbar r(dbar)
    }
}
dmariano a p1 p2, maxlag(0)
put dm.h1.s1 r(s1)
put dm.h1.p r(p)
giacross a p1 p2, window(30) alpha(0.05) nw(3)
putm fluct r(RollStat)
put fluct.sup r(tstat_sup)
generate act = 200 + e1
generate f1 = act - e1
generate f2 = act - e2
foreach f in f1 f2 {
    fcstats act `f'
    foreach s in rmse mae mape theilu {
        put acc.`f'.`s' r(`s')
    }
}
* -------------------------------------------------- multivariate portmanteau
import delimited "`fx'/dec20_ts2_multi.csv", clear asdouble
tsset t
forvalues l = 1/4 {
    wntstmvq r1 r2 r3, lags(`l')
    put mq.Q`l' r(stat)
    put mq.p`l' r(p)
}
wntstmvq r1 r2 r3, lags(4) varlags(1)
put mq.var.Q r(stat)
put mq.var.p r(p)
put mq.var.df r(df)
* -------------------------------------------------------- long-run variance
generate one = 1
foreach v in r1 r2 {
    summarize `v', meanonly
    generate c`v' = `v' - r(mean)
}
generate c12 = cr1 + cr2
* ivreg2 on a constant: N * Var(mean) is the long-run variance. The off-diagonal
* comes from the sum of the two series. (avar, by the same authors, multiplies
* the lag-j autocovariance once more by (T - j)/T and is not used here.)
foreach s in "bartlett 4" "bartlett 9" "parzen 5" "tukey-hanning 6" "qs 3.2" "truncated 3" {
    tokenize `s'
    local k = substr("`1'", 1, 3)
    foreach v in cr1 cr2 c12 {
        quietly ivreg2 `v' one, noconstant bw(`2') kernel(`1') robust
        matrix V = e(V)
        put lr.`k'`2'.`v' V[1,1] * e(N)
    }
}
avar (cr1 cr2) (one), noconstant
matrix A0 = r(S)
avar (cr1 cr2) (one), bw(1) kernel(truncated) noconstant
matrix A1 = r(S)
put lr.avar.g0 A0[1,1]
put lr.avar.s1 A1[1,1]
* ----------------------------------------------- seasonal unit roots (HEGY)
capture program drop heg
program define heg
    args key
    foreach s in t1 t2 F1 F2 F3 F4 F5 F15 F25 N F234 F1234 F34 F24 F14 {
        capture put `key'.`s' r(`s')
    }
end
import delimited "`fx'/probe_ts_airpassengers.csv", clear asdouble
generate ly = ln(y)
generate t = ym(1949, 1) + _n - 1
format t %tm
tsset t
hegy ly, maxlag(2) det(seas) mode(fix)
heg hegy.m.cs
hegy ly, maxlag(2) det(strend) mode(fix)
heg hegy.m.cts
hegy ly, maxlag(1) det(trend) mode(fix)
heg hegy.m.ct
* ------------------------------------------------- Yule-Walker, last terms
pac y, yw lags(6) generate(pp) nograph
forvalues i = 1/6 {
    put yw[`i'] pp[`i']
}
loadser quarterly
generate q = yq(1990, 1) + _n - 1
format q %tq
tsset q
hegy y, maxlag(1) det(seas) mode(fix)
heg hegy.q.cs
* ----------------------------------------- number of differences (KPSS loop)
foreach s in level trend arma walk monthly {
    loadser `s'
    if "`s'" == "monthly" {
        generate z = S12.y
        keep if !missing(z)
        drop y
        rename z y
        replace t = _n
        tsset t
    }
    local d = 0
    while `d' < 2 {
        quietly count if !missing(y)
        local l = int(4 * (r(N) / 100)^0.25)
        quietly kpss y, maxlag(`l') notrend
        put ndiffs.`s'.stat`d' r(kpss`l')
        if r(kpss`l') <= 0.463 {
            continue, break
        }
        local ++d
        generate z = D.y
        drop y
        rename z y
    }
    put ndiffs.`s' `d'
}
* seasonal differences by the OCSB test (another criterion)
foreach s in quarterly monthly walk {
    loadser `s'
    local m = cond("`s'" == "monthly", 12, 4)
    ocsb_ndiff y, seasonal(`m') maxdiffs(1)
    put ocsb.`s' r(D)
}
* -------------------------------------------------- benchmark forecasts
loadser quarterly
local n = _N
regress y
scalar s_se = e(rmse) * sqrt(1 + 1 / `n')
foreach lv in 80 95 {
    put sf.mean.lo`lv' _b[_cons] - invttail(`n' - 1, (1 - `lv'/100)/2) * s_se
    put sf.mean.hi`lv' _b[_cons] + invttail(`n' - 1, (1 - `lv'/100)/2) * s_se
}
put sf.mean.f _b[_cons]
regress D.y
scalar s_b = _b[_cons]
scalar s_s = e(rmse)
generate d2 = D.y^2
quietly summarize d2
scalar s_rw = sqrt(r(mean))
generate d4 = S4.y^2
quietly summarize d4
scalar s_sn = sqrt(r(mean))
forvalues h = 1/6 {
    put sf.drift.f`h' y[`n'] + `h' * s_b
    put sf.drift.lo`h' y[`n'] + `h' * s_b - invnormal(.975) * s_s * sqrt(`h' * (1 + `h' / (`n' - 1)))
    put sf.naive.f`h' y[`n']
    put sf.naive.lo`h' y[`n'] - invnormal(.975) * s_rw * sqrt(`h')
    local k = ceil(`h' / 4)
    put sf.snaive.f`h' y[`n' - 4 * `k' + `h']
    put sf.snaive.hi`h' y[`n' - 4 * `k' + `h'] + invnormal(.975) * s_sn * sqrt(`k')
}
* rolling-origin errors, horizons 1 and 2
forvalues o = 20/`=`n' - 1' {
    quietly summarize y in 1/`o', meanonly
    put cv.mean.h1[`o'] y[`o' + 1] - r(mean)
    put cv.drift.h1[`o'] y[`o' + 1] - y[`o'] - (y[`o'] - y[1]) / (`o' - 1)
    if `o' < `n' - 1 {
        put cv.drift.h2[`o'] y[`o' + 2] - y[`o'] - 2 * (y[`o'] - y[1]) / (`o' - 1)
    }
    quietly summarize y in `=`o' - 11'/`o', meanonly
    put cv.mean12.h1[`o'] y[`o' + 1] - r(mean)
}
* -------------------------------------------- Fourier terms, season dummies
clear
set obs 30
generate t = _n
forvalues k = 1/3 {
    generate s`k' = sin(2 * _pi * `k' * t / 7)
    generate c`k' = cos(2 * _pi * `k' * t / 7)
}
generate season = mod(t - 1, 4) + 1
quietly tabulate season, generate(sd)
mkmat s1 c1 s2 c2 s3 c3 sd2 sd3 sd4, matrix(X)
putm det X
* --------------------------------------------- ARMA polynomials, theory
import delimited "`fx'/probe_ts_airpassengers.csv", clear asdouble
generate t = _n
tsset t
tempfile base
save `base'
capture program drop theory
program define theory     // key  arimaopts  parameter vector
    args key opts from
    use $BASE, clear
    capture arima y, `opts' nolog from(`from', copy) iterate(0)
    if _rc & _rc != 430 error _rc
    estat aroots, nograph
    foreach q in ar ma {
        capture confirm matrix r(Re_`q')
        if !_rc {
            matrix A = r(Re_`q')
            matrix B = r(Im_`q')
            matrix C = r(Modulus_`q')
            putm `key'.re_`q' A
            putm `key'.im_`q' B
            putm `key'.mod_`q' C
        }
    }
    psdensity sd om
    forvalues i = 1(12)140 {
        put `key'.om[`i'] om[`i']
        put `key'.sd[`i'] sd[`i']
    }
    tempfile ac ir
    estat acplot, saving("`ac'", replace) lags(8)
    irf set "`ir'", replace
    irf create m1, step(8)
    use "`ac'", clear
    forvalues i = 1/8 {
        put `key'.acf[`i'] ac[`i']
    }
    use "`ir'.irf", clear
    sort step
    forvalues i = 2/9 {
        put `key'.psi[`=step[`i']'] irf[`i']
    }
end
global BASE `base'
theory a21 "ar(1 2) ma(1)" "0 .5 .3 .4 1.4142135623730951"
theory a10 "ar(1)" "0 -.6 1"
theory a02 "ma(1 2)" "0 .5 .25 1"
theory a21x "ar(1) ma(1 2)" "0 -.4 -.5 -.3 1"
* -------------------------------------------------- two-regime SETAR
import delimited "`fx'/probe_ts_lynx.csv", clear asdouble
generate ly = log10(y)
generate t = _n
tsset t
threshold ly, regionvars(L.ly L2.ly) threshvar(L2.ly) trim(10)
matrix b = e(b)
matrix V = vecdiag(e(V))
putm tar.b b
putm tar.V V
ereturn list
matrix T = e(thresholds)
matrix list T
putm tar.r T
put tar.ssr e(ssr)
threshold ly, regionvars(L.ly L2.ly) threshvar(L2.ly) trim(10) vce(oim)
* ------------------------------------------- asymptotic principal components
import delimited "`fx'/mts_varma_data.csv", clear asdouble
pca y1-u3, covariance components(2)
matrix L = e(L)
matrix E = e(Ev)
putm apca.L L
putm apca.ev E
predict f1 f2, score center
mkmat f1 f2 in 1/20, matrix(F)
putm apca.F F
* ------------------------------------------------- rolling value at risk
import delimited "`fx'/risk_tail_returns.csv", clear asdouble
forvalues o = 250(13)899 {
    quietly _pctile r in `=`o' - 249'/`o', p(5)
    scalar s_q = r(r1)
    put var.hist[`o'] s_q
    quietly summarize r if r < s_q in `=`o' - 249'/`o'
    put es.hist[`o'] r(mean)
    quietly summarize r in `=`o' - 249'/`o'
    put var.gauss[`o'] r(mean) + r(sd) * invnormal(.05)
    put es.gauss[`o'] r(mean) - r(sd) * normalden(invnormal(.05)) / .05
}
file close $S4H
