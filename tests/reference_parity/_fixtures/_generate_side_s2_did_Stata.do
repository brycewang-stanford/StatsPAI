* Stata numbers for difference-in-differences functions whose other reference
* is R. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s2_did_Stata.do
* Packages: honestdid 1.3.0, staggered, csdid / drdid, sdid, fect, cic (SSC /
* authors' sites). Writes side_s2_did_Stata.csv.
version 18
clear all
set processors 1
set linesize 255
local fx "tests/reference_parity/_fixtures"
do `fx'/_side_s2_put.do
global S2H "s2h"
file open s2h using "`fx'/side_s2_did_Stata.csv", write replace text
file write s2h "key,value" _n

* ---- honest_did_from_result: the example moments shipped with honestdid ----
mata: st_matrix("beta", _honestExampleBCBeta())
mata: st_matrix("sigma", _honestExampleBCSigma())
matrix one = J(4, 1, 1/4)
putm hd.b beta
putm hd.V sigma
foreach t in e0 avg {
    local lv = cond("`t'" == "avg", "l_vec(one)", "")
    foreach m in Conditional C-LF {
        quietly honestdid, numpre(4) b(beta) vcov(sigma) mvec(0.5(0.5)2) ///
            method(`m') `lv' grid_lb(-0.5) grid_ub(1) gridPoints(1001)
        mata: st_matrix("CI", `s(HonestEventStudy)'.CI)
        putm hd.`t'.`=subinstr("`m'", "-", "", .)' CI
    }
    quietly honestdid, numpre(4) b(beta) vcov(sigma) mvec(0(0.05)0.2) ///
        delta(sd) `lv'
    mata: st_matrix("CI", `s(HonestEventStudy)'.CI)
    putm hd.`t'.FLCI CI
}

* ---- staggered_cs --------------------------------------------------------
import delimited using "`fx'/staggered_rollout_panel.csv", clear asdouble
capture rename first_treat g
foreach e in simple cohort calendar {
    quietly staggered y, i(unit) t(time) g(g) estimand(`e') cs
    putm st.`e' e(results)
}

* ---- influence_functions -------------------------------------------------
local here = c(pwd)
import delimited using "src/statspai/datasets/data/castle_2013.csv", clear asdouble
replace effyear = 0 if missing(effyear)
quietly cd "`c(tmpdir)'"
quietly csdid l_homicide, ivar(sid) time(year) gvar(effyear) long2 ///
    method(dripw) saverif(s2rif) replace
use s2rif, clear
sort sid
foreach v of varlist _g* {
    local c = substr("`v'", 3, .)
    quietly summarize `v'
    put if.`c'.att r(mean)
    forvalues i = 1/`=_N' {
        put if.`c'[`=sid[`i']'] `v'[`i'] - r(mean)
    }
}
foreach a in simple group calendar event {
    quietly csdid_stats `a'
    matrix Eb = r(b)
    matrix EV = r(V)
    local n : colnames Eb
    local j = 0
    foreach k of local n {
        local ++j
        put ifa.`a'.`k'.b Eb[1,`j']
        put ifa.`a'.`k'.se sqrt(EV[`j',`j'])
    }
}
erase s2rif.dta
quietly cd "`here'"

* ---- spillover_did: rings (0, 2] and (2, 4] around the treated units ------
foreach f in single stag {
    import delimited using "`fx'/did_synth_misc_spill_`f'.csv", clear asdouble
    tempfile all tr
    save `all'
    bysort id (t): keep if _n == 1
    keep id g cx cy
    preserve
    keep if g != 0
    rename (id g cx cy) (idt gt cxt cyt)
    save `tr'
    restore
    keep if g == 0
    cross using `tr'
    gen double dist = sqrt((cx - cxt)^2 + (cy - cyt)^2)
    gen double on = gt if dist <= 4
    collapse (min) dist on, by(id)
    gen byte ring = cond(dist <= 2, 1, cond(dist <= 4, 2, -1))
    tempfile r
    save `r'
    use `all', clear
    merge m:1 id using `r', nogenerate
    replace ring = 0 if g != 0
    forvalues k = 0/2 {
        gen double g`k' = cond(ring == 0, g, cond(ring == -1, 0, on)) ///
            if inlist(ring, `k', -1)
        quietly csdid y if inlist(ring, `k', -1), ivar(id) time(t) gvar(g`k') ///
            long2 method(reg) agg(simple)
        matrix Eb = e(b)
        matrix EV = e(V)
        put sp.`f'.`k'.b Eb[1,1]
        put sp.`f'.`k'.se sqrt(EV[1,1])
    }
}

* ---- pretrends_equivalence: moments from fect, statistics from Stata ------
import delimited using "`fx'/fect_stata.csv", clear asdouble
quietly fect y, treat(d) unit(id) time(t) method("fe") se nboots(100) ///
    preperiod(-6) offperiod(3) equiTest seed(3) tol(1e-9) title("x")
matrix A = e(ATTs)
mata: st_matrix("D", delta_m)
mata: st_matrix("V", quadvariance(delta_m))
putm pe.D D
* rows s = -5 ... 0 (the first of the seven pre-periods is left out)
matrix b = A[11..16, 3]'
matrix S = V[2..7, 2..7]
matrix b7 = A[10..16, 3]
putm pe.b7 b7
local n = A[16, 2]
put pe.n `n'
matrix colnames b = p1 p2 p3 p4 p5 p6
matrix colnames S = p1 p2 p3 p4 p5 p6
matrix rownames S = p1 p2 p3 p4 p5 p6
ereturn post b S
quietly test p1 p2 p3 p4 p5 p6
local k = r(df)
scalar F = r(chi2) / `k' * (`n' - `k') / (`n' - 1)
put pe.F F
put pe.p Ftail(`k', `n' - `k', F)
put pe.equiv nF(`k', `n' - `k', `n' * 0.6, F)
forvalues j = 1/6 {
    quietly lincom p`j'
    put pe.t.`j' r(estimate) / r(se)
}

* ---- qdid: type-7 quantiles of the four cells; cic, did ------------------
mata:
real scalar q7(real colvector x, real scalar p)
{
    real scalar h, k
    h = (rows(x) - 1) * p + 1
    k = floor(h)
    return(x[k] + (h - k) * (x[min((k + 1, rows(x)))] - x[k]))
}
end
import delimited using "`fx'/qte_lalonde_panel.csv", clear asdouble
keep if inlist(year, 1975, 1978)
gen byte post = year == 1978
foreach q in 23 37 41 53 67 71 83 91 {
    foreach c in 11 10 01 00 {
        local g = substr("`c'", 1, 1)
        local p = substr("`c'", 2, 1)
        mata: x = select(st_data(., "re"), st_data(., "treat") :== `g' :& st_data(., "post") :== `p')
        mata: st_numscalar("Q`c'", q7(sort(x, 1), `q' / 100))
    }
    put qd.`q' Q11 - Q10 - Q01 + Q00
    quietly cic continuous re treat post, did at(`q') vce(none)
    put qd.cic.`q' _b[qdid:q`q']
}

* ---- did_estimate, sc_estimate --------------------------------------------
import delimited using "tests/r_parity/data/12_sdid.csv", clear asdouble
encode state, gen(uid)
rename cigsale yv
gen tt = year
tempfile p99
save `p99'
import delimited using "`fx'/did_synth_sdid_panel.csv", clear asdouble
capture confirm string variable unit
if _rc gen uid = unit
else encode unit, gen(uid)
rename y yv
gen tt = year
tempfile pan
save `pan'
foreach f in p99 pan {
    foreach m in did sc {
        use ``f'', clear
        quietly sdid yv uid tt treated, vce(noinference) method(`m')
        matrix T = e(tau)   // e(ATT) is rounded
        put sd.`f'.`m' T[1,1]
        capture {
            matrix W = e(omega)
        }
        if !_rc putm sd.`f'.`m'.omega W
    }
}
use `pan', clear
foreach m in did sc {
    quietly sdid yv uid tt treated, vce(jackknife) method(`m')
    matrix T = e(tau)
    put sd.pan.`m'.jack T[1,2]
}
file close s2h
capture erase .png
