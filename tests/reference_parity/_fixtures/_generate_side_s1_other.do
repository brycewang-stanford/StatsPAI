* Second-side references in Stata for
*   sp.power_cluster_rct, sp.power_logrank   power twomeans, power logrank
*   sp.power_logistic       logit on expected cell frequencies; powerlog (UCLA)
*   sp.retrodesign          retrodesign (SSC)
*   sp.mice                 mi impute chained, mi estimate (150 seeds)
*   sp.spillover, sp.surrogate_index, sp.long_term_from_short,
*   sp.proximal_surrogate_index   egen, regress, predict, ivregress
*   sp.fv pv pmt nper interest_rate ipmt ppmt irr npv   a payment ledger and
*                           polyroots() in Mata; irr (SSC)
* Run from the repository root after _generate_side_s1_other_R.R, which writes
* the two finance inputs (see _side_s1_common.do).
run "tests/reference_parity/_fixtures/_side_s1_common.do"
foreach c in retrodesign irr {
    capture which `c'
    if _rc ssc install `c'
}
jopen "$SIDE_FIX/side_s1_other_Stata.json"
local tight "tolerance(1e-14) ltolerance(1e-14) nrtolerance(1e-14)"

* ---- power -------------------------------------------------------------------
matrix C = (20, 20, .3, .05, .05, 1 \ 40, 15, .25, .1, .01, 1.3 \ 12, 50, .5, .02, .05, 2)
matrix P = J(3, 1, .)
forvalues i = 1/3 {
    local k = C[`i', 1]/2
    quietly power twomeans 0 `=C[`i', 3]', k1(`k') k2(`k') m1(`=C[`i', 2]') ///
        m2(`=C[`i', 2]') sd(`=C[`i', 6]') rho(`=C[`i', 4]') alpha(`=C[`i', 5]') knownsds
    matrix P[`i', 1] = r(power)
}
matrix CP = C, P
jmat cluster CP

quietly power logrank .4, hratio(.6) n(200) schoenfeld
jnum lr_p1 r(power)
jnum lr_e1 r(Pr_E)
quietly power logrank .3, hratio(.7) n(300) schoenfeld nratio(2) onesided alpha(.025)
jnum lr_p2 r(power)
jnum lr_e2 r(Pr_E)
quietly power logrank .4, hratio(.6) power(.8) schoenfeld nratio(2) onesided nfractional
jnum lr_n3 r(N)
jnum lr_ev3 r(E)
jnum lr_e3 r(Pr_E)

* logistic: at the expected frequencies the ML fit returns the design's slope,
* and its variance times the total weight is the variance of one observation
capture program drop lpow
program lpow   // key: n p0 p1 alpha, data in memory hold x and its weight w
    args key n p0 p1 alpha
    tempvar q fw y
    quietly {
        preserve
        expand 2
        bysort x: gen byte `y' = _n - 1
        gen double `q' = invlogit(logit(`p0') + (logit(`p1') - logit(`p0'))*x)
        gen double `fw' = w*cond(`y', `q', 1 - `q')
        summarize `fw'
        replace `fw' = `fw'/r(sum)*1000
        logit `y' x [iweight=`fw'], tolerance(1e-14) nrtolerance(1e-14)
        local z = abs(_b[x])/(_se[x]*sqrt(1000/`n'))
        restore
    }
    local c = invnormal(1 - `alpha'/2)
    jnum `key' normal(`z' - `c') + normal(-`z' - `c')
end
clear
set obs 2
gen double x = _n - 1
gen double w = .5
lpow logit_b1 200 .2 .35 .05
replace w = cond(x, .7, .3)
lpow logit_b2 300 .5 .65 .01
clear
set obs 1601
gen double x = -8 + (_n - 1)/100
gen double w = normalden(x)
lpow logit_n1 150 .25 .35 .05
lpow logit_n2 400 .1 .15 .05
powerlog, p1(.25) p2(.35) alpha(.05)

retrodesign .1 .5 2 5, se(3.3)
jmat retro r(table)
retrodesign .5 2, se(1.2) alpha(.1)
jmat retro_a r(table)
quietly retrodesign 2 5, se(3.3) df(20) seed(1) reps(2000000)
jmat retro_t r(table)

* ---- multiple imputation: 150 seeds, m = 5, ten iterations ----------------------
import delimited using "$SIDE_FIX/misc_sens_mi.csv", clear asdouble
quietly {
    mi set wide
    mi register imputed y x2
    mi register regular x1 x3
    matrix MB = J(150, 4, .)
    matrix MS = J(150, 4, .)
    forvalues k = 1/150 {
        mi impute chained (regress) y x2 = x1 x3, add(5) burnin(10) rseed(`=1000 + 13*`k'')
        mi estimate: regress y x1 x2 x3
        matrix b = e(b_mi)
        matrix V = e(V_mi)
        local j = 0
        foreach t in _cons x1 x2 x3 {
            local ++j
            matrix MB[`k', `j'] = b[1, colnumb(b, "`t'")]
            matrix MS[`k', `j'] = sqrt(V[colnumb(V, "`t'"), colnumb(V, "`t'")])
        }
        mi set M = 0
    }
}
jmat mice_b MB
jmat mice_se MS

* ---- spillover ---------------------------------------------------------------------
import delimited using "$SIDE_FIX/dec20_graph2_spill.csv", clear asdouble
egen double tot = total(d), by(cl)
egen size = count(d), by(cl)
gen double ex_count = tot - d
gen double ex_fraction = ex_count/(size - 1)
gen double ex_any = ex_count > 0
foreach e in fraction count any {
    quietly summarize ex_`e' if ex_`e' > 0, detail
    jnum sp_`e'_med r(p50)
    quietly gen hi = ex_`e' >= r(p50)
    quietly regress y d##hi
    jnum sp_`e'_direct _b[1.d] + _b[1.d#1.hi]
    jnum sp_`e'_spill _b[1.hi]
    jnum sp_`e'_total _b[1.d] + _b[1.hi] + _b[1.d#1.hi]
    drop hi
}

* ---- surrogate indices ---------------------------------------------------------------
import delimited using "$SIDE_FIX/dec20_graph2_surr_exp.csv", clear asdouble
gen byte e = 1
tempfile ex
quietly save `ex'
import delimited using "$SIDE_FIX/dec20_graph2_surr_obs.csv", clear asdouble
gen byte e = 0
quietly append using `ex'
quietly regress y s1 s2 x if !e, vce(robust)
matrix V = e(V)
quietly predict double h if e
matrix d = J(1, 4, 0)
local j = 0
foreach v in s1 s2 x {
    local ++j
    quietly regress `v' t if e
    matrix d[1, `j'] = _b[t]
}
quietly regress h t if e, vce(hc2)      // hc2: s1^2/n1 + s0^2/n0
matrix A = d*V*d'
jnum surr_b _b[t]
jnum surr_se sqrt(_se[t]^2 + A[1, 1])
quietly regress y s3 x if !e
quietly predict double f2 if !e
quietly regress f2 s1 s2 x if !e
quietly predict double f1 if e
quietly regress f1 t if e
jnum wave_b _b[t]
quietly ivregress 2sls y x (s1 s2 = w1 w2 w3) if !e
quietly predict double pr if e, xb
quietly regress pr t if e
jnum prox_b _b[t]

* ---- time value of money: a payment ledger ----------------------------------------------
mata:
real scalar ledger(real scalar r, n, pv, pmt, when)     // what is owed after n
{
    real scalar b, i
    b = pv
    for (i = 1; i <= n; i++) b = when ? (b + pmt)*(1 + r) : b*(1 + r) + pmt
    return(b)
}
real scalar rate(real rowvector a)     // bisection on [r/2, 3r/2]
{
    real scalar lo, hi, mid, i, flo, f
    lo = a[1]/2
    hi = 1.5*a[1]
    flo = ledger(lo, a[2], a[3], a[7], a[5]) + a[4]
    for (i = 1; i <= 200; i++) {
        mid = (lo + hi)/2
        f = ledger(mid, a[2], a[3], a[7], a[5]) + a[4]
        if (sign(f) == sign(flo)) lo = mid
        else hi = mid
    }
    return(mid)
}
real rowvector tvm(real rowvector a)      // rate n pv fv when per pmt
{
    real scalar r, n, pv, fv, w, per, p, b0, b1, i, best, k
    real rowvector out
    r = a[1]; n = a[2]; pv = a[3]; fv = a[4]; w = a[5]; per = a[6]; p = a[7]
    out = J(1, 7, .)
    b0 = ledger(r, n, pv, 0, w)
    b1 = ledger(r, n, 0, 1, w)
    out[1] = -(fv + b0)/b1                                    // pmt
    out[2] = -ledger(r, n, pv, .9*p, w)                       // fv
    out[3] = -(fv + ledger(r, n, 0, p, w))/ledger(r, n, 1, 0, w)  // pv
    best = .
    for (i = 1; i <= 400; i++) {                              // nper
        k = abs(ledger(r, i, pv, p, w) + fv)
        if (k < best) {
            best = k
            out[4] = i
        }
    }
    out[5] = rate(a)
    // interest in payment per, on what is owed before it
    if (w) out[6] = per == 1 ? 0 : -r*(ledger(r, per - 2, pv, p, w) + p)
    else out[6] = -r*ledger(r, per - 1, pv, p, w)
    out[7] = p - out[6]
    return(out)
}
end
import delimited using "$SIDE_FIX/side_s1_fin_ann.csv", clear asdouble
mata: A = st_data(., .); R = J(rows(A), 7, .)
mata: for (i = 1; i <= rows(A); i++) R[i, .] = tvm(A[i, .])
mata: st_matrix("ANN", R)
jmat ann ANN

import delimited using "$SIDE_FIX/side_s1_fin_flows.csv", clear asdouble
quietly summarize id
local K = r(max)
matrix IR = J(`K', 3, .)
forvalues i = 1/`K' {
    preserve
    quietly keep if id == `i'
    gen double disc = cf/1.06^t
    quietly summarize disc
    matrix IR[`i', 1] = r(sum)
    * real roots x = 1/(1 + r) > 0 of sum cf x^t; the rate nearest zero
    mata: c = polyroots(st_data(., "cf")'); x = select(Re(c), (abs(Im(c)) :< 1e-9) :& (Re(c) :> 0))
    mata: r = cols(x) ? 1 :/ x :- 1 : .; st_numscalar("rr", r[order(abs(r)', 1)[1]])
    matrix IR[`i', 2] = rr
    quietly count if cf < 0
    if r(N) == 1 {
        capture irr cf
        if !_rc matrix IR[`i', 3] = r(irr)
    }
    restore
}
jmat irr IR
jclose
