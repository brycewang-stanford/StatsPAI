* ---------------------------------------------------------------------------
* Stata side of eacf, tvar, gvar, silverman_test, midas and midas_lags.
* From the repository root:
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_dayone_ts.do
*
* SSC: eacf, gvar, silvermtest (critiband1). GitHub: umidas and mfcollapse
* (bumidas-stata 1.0.0). tvar uses official regress.
* DAYONE_PLUS: a PLUS folder with the SSC packages; DAYONE_GH: the folder that
* holds the clones (both unset if everything is installed).
* ---------------------------------------------------------------------------
clear all
local plus : env DAYONE_PLUS
if "`plus'" != "" sysdir set PLUS "`plus'"
local gh : env DAYONE_GH
if "`gh'" != "" {
    adopath ++ "`gh'/bumidas-stata/stata"
}
mata: mata mlib index
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
set linesize 250
putopen dayone_ts_Stata.csv

* ---- eacf
import delimited using "$SIDE_FIX/dayone_eacf.csv", clear asdouble
tsset t
eacf y, ar(5) ma(8)
matrix E = r(seacf)
putmat eacf E

* ---- midas: the calendar block and the unrestricted regression
import delimited using "$SIDE_FIX/dayone_midas_m.csv", clear asdouble
generate long date = ym(1990, 1) + m
format date %tm
mfcollapse x, date(date) frequency(quarterly) lags(5)
sort date
generate q = _n - 1
forvalues k = 0/5 {
    putvar lag`k' x_ld`k'
}
tempfile hf
save `hf'
import delimited using "$SIDE_FIX/dayone_midas_q.csv", clear asdouble
merge 1:1 q using `hf', nogenerate
tsset q
umidas y, hf(x_ld=4) lf(y=1) regression
ereturn list
matrix list e(b), format(%21.17g)
putbse umidas
put umidas.N e(N)
put umidas.rss e(rss)
put umidas.ll e(ll)

* ---- tvar: two regimes, each a least-squares VAR(2), at the threshold with
* the smallest total sum of squares, with official regress. The command TVAR_2r
* on GitHub is no reference: it stacks the observations of a regime and lags
* the stack, so its lag is the previous member of the regime, not the previous
* period
import delimited using "$SIDE_FIX/dayone_tvar.csv", clear asdouble
tsset t
generate double q = L.y1 if t >= 2
preserve
keep if !missing(q)
sort q
local n = _N
local lo = ceil(0.15 * `n')
local hi = floor(0.85 * `n')
mata: cand = st_data((`lo', `hi'), "q")
restore
scalar best = .
forvalues j = 1/`=`hi' - `lo' + 1' {
    mata: st_numscalar("c", cand[`j'])
    scalar ssr = 0
    foreach v in y1 y2 {
        quietly regress `v' L(1/2).(y1 y2) if q <= c & !missing(q)
        scalar ssr = ssr + e(rss)
        quietly regress `v' L(1/2).(y1 y2) if q > c & !missing(q)
        scalar ssr = ssr + e(rss)
    }
    if ssr < best {
        scalar best = ssr
        scalar cbest = c
    }
}
put tvar.threshold cbest
put tvar.ssr best
foreach v in y1 y2 {
    regress `v' L(1/2).(y1 y2) if q <= cbest & !missing(q)
    put tvar.n_low e(N)
    putbse tvar.low.`v'
    regress `v' L(1/2).(y1 y2) if q > cbest & !missing(q)
    put tvar.n_high e(N)
    putbse tvar.high.`v'
}

* ---- critical bandwidth. critiband1 (SSC) prints the number of modes of a
* binned (WARPing) density on a grid of bandwidths. Bisection on
* the exact density gives the bandwidth itself
import delimited using "$SIDE_FIX/dayone_modes.csv", clear asdouble
capture program drop crit
program define crit
    args key k lo hi step mval
    tempfile lg
    quietly log using `lg', text replace name(cb)
    critiband1 x, bwhigh(`hi') bwlow(`lo') stsize(`step') mval(`mval') nograph
    quietly log close cb
    scalar above = .
    file open rd using `lg', read text
    file read rd line
    while r(eof) == 0 {
        if regexm(`"`line'"', "Bandwidth = ([0-9.]+) +Number of modes = ([0-9]+)") {
            if real(regexs(2)) > `k' & above == . scalar above = real(regexs(1))
        }
        file read rd line
    }
    file close rd
    put `key'.warp above
end
crit modes1 1 0.90 0.96 0.001 200
crit modes2 2 0.30 0.35 0.001 200
mata:
real scalar nmodes(real colvector f)
{
    real colvector d
    d = sign(f[2::rows(f)] - f[1::rows(f) - 1])
    d = select(d, d :!= 0)
    return(sum((d[1::rows(d) - 1] :> 0) :& (d[2::rows(d)] :< 0)))
}
real scalar hcrit(real colvector x, real scalar k)
{
    real scalar lo, hi, h
    real matrix D
    D = J(1, rows(x), rangen(-5, 8, 26001)) - J(26001, 1, x')
    lo = 0.05
    hi = 3
    while (hi - lo > 1e-9) {
        h = (lo + hi) / 2
        if (nmodes(rowsum(normalden(D / h))) <= k) hi = h
        else lo = h
    }
    return(hi)
}
end
forvalues k = 1/3 {
    mata: st_numscalar("h", hcrit(st_data(., "x"), `k'))
    put modes`k'.exact h
}
* official kdensity on both sides of the bandwidth that bisection found
quietly count
local n = r(N)
set obs 6501
generate double at = -5 + (_n - 1) / 500
forvalues k = 1/3 {
    mata: st_numscalar("h", hcrit(st_data((1, `n'), "x"), `k'))
    foreach side in 0.999 1.001 {
        capture drop g f
        quietly kdensity x in 1/`n', kernel(gaussian) bwidth(`=h * `side'') at(at) generate(g f) nograph
        mata: st_numscalar("m", nmodes(st_data(., "f")))
        put modes`k'.kd`=1000 * `side'' m
    }
}

* ---- gvar: full rank and case 3 is least squares in levels. gvar reads the
* weights of country j from column j
import delimited using "$SIDE_FIX/dayone_gvar.csv", clear asdouble
matrix W = (0, .5, .3, .2 \ .4, 0, .4, .2 \ .25, .25, 0, .5 \ .6, .2, .2, 0)
matrix W = W'
gvar setup y p, unit(unit) time(t) case(3)
gvar weights, matrix(W)
gvar foreign
foreach q in 1 2 {
    gvar lags, fixed(`q' 1) set
    gvar coint, rank(2)
    gvar estimate
    matrix F = r(fit)
    putmat gvar`q'.fit F
    gvar contemp
    matrix C = r(contemp)
    matrix list C, format(%21.17g)
    putmat gvar`q'.contemp C
    gvar solve
    matrix E = r(eigen)
    putmat gvar`q'.eigen E
    foreach t in girf {
        gvar irf, shock(u1:y) response(*:y *:p) step(8) type(`t')
        matrix I = r(irf)
        matrix list I, format(%12.8g)
        putmat gvar`q'.`t' I
    }
}
file close fh
