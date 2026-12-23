* Stata references for test_scope_did2_options_parity.py:
*   lpdid 1.0.2: t(G-1) p-values and confidence limits, and time dummies kept
*   cic (Kranker): covariates, linear and as factor levels; bootstrap SEs
*   regress: triple interaction with vce(cluster), missing group and cluster
* Data: lp_did_nonabsorbing_panel.csv and scope_did2_two_period.csv.
* From the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_scope_did2_Stata.do
version 18
clear all
set type double
set linesize 200
local fix "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`fix'/scope_did2_Stata.csv", write replace
file write `fh' "block,spec,term,b,se,p,lo,hi,n" _n

capture program drop put
program define put
    args fh block spec term b se p lo hi n
    file write `fh' "`block',`spec',`term'," %24.16e (`b') "," %24.16e (`se') "," %24.16e (`p') ///
        "," %24.16e (`lo') "," %24.16e (`hi') "," %12.0f (`n') _n
end

* --- lpdid -------------------------------------------------------------------
import delimited using "`fix'/lp_did_nonabsorbing_panel.csv", clear asdouble
bysort unit (time): gen byte entered = sum(d) > 0
gen double w = 1 + mod(unit * 5 + time * 3, 7) / 2
gen double x = mod(unit * 7, 11) / 11 + time * mod(unit, 3) / 30
xtset unit time
local base "lpdid y, unit(unit) time(time) pre_window(4) post_window(6) nograph"
local o1 "treat(entered)"
local o2 "treat(entered) nevertreated"
local o3 "treat(entered) weights(w)"
local o4 "treat(entered) cluster(st)"
local o5 "treat(d) nonabsorbing(4) controls(x) cluster(st)"
local o6 "treat(d) nonabsorbing(, firsttreat notyet)"
local o7 "treat(entered) rw"
local o8 "treat(entered) rw controls(x)"
local o9 "treat(entered) rw controls(x) cluster(st)"
local n1 absorbing
local n2 never
local n3 weights
local n4 cluster
local n5 stab4_x_cluster
local n6 first
local n7 rw
local n8 rw_x
local n9 rw_x_cluster
forvalues s = 1/9 {
    quietly `base' `o`s''
    matrix R = e(results)
    matrix P = e(pooled_results)
    if `s' == 1 {
        matrix list R
        matrix list P
    }
    local names : rownames R
    forvalues i = 1/`=rowsof(R)' {
        local nm : word `i' of `names'
        if "`nm'" == "pre1" continue
        put `fh' lpdid `n`s'' `nm' R[`i',1] R[`i',2] R[`i',4] R[`i',5] R[`i',6] R[`i',7]
    }
    put `fh' lpdid `n`s'' pooled_pre P[1,1] P[1,2] P[1,4] P[1,5] P[1,6] P[1,7]
    put `fh' lpdid `n`s'' pooled_post P[2,1] P[2,2] P[2,4] P[2,5] P[2,6] P[2,7]
}

* --- triple difference with missing values ------------------------------------
import delimited using "`fix'/scope_did2_two_period.csv", clear asdouble
gen treatm = treat if mod(id, 17) != 0
gen clm = cl if mod(id, 13) != 0
gen x3 = 2 * x1
local r1 "y i.treat##i.post##i.sub, vce(cluster cl)"
local r2 "y i.treatm##i.post##i.sub, vce(robust)"
local r3 "y i.treat##i.post##i.sub, vce(cluster clm)"
local r4 "y i.treat##i.post##i.sub x1 x3 [aw=w], vce(robust)"
local m1 cluster
local m2 missing_treat
local m3 missing_cluster
local m4 collinear
forvalues s = 1/4 {
    quietly regress `r`s''
    matrix T = r(table)
    local j = colnumb(T, "1.treat#1.post#1.sub")
    if `s' == 2 local j = colnumb(T, "1.treatm#1.post#1.sub")
    put `fh' ddd `m`s'' ddd T[1,`j'] T[2,`j'] T[4,`j'] T[5,`j'] T[6,`j'] e(N)
}
quietly regress y i.treat##i.post, vce(cluster clm)
matrix T = r(table)
local j = colnumb(T, "1.treat#1.post")
put `fh' did2x2 missing_cluster did T[1,`j'] T[2,`j'] T[4,`j'] T[5,`j'] T[6,`j'] e(N)

* --- cic with covariates: the discrete_ci equation, as in cic_qte_panel_Stata ---
local c1 ""
local c2 "x1 x2"
local c3 "x1 i.cl"
local k1 none
local k2 linear
local k3 factor
forvalues s = 1/3 {
    quietly cic dci y treat post `c`s'', at(10 25 50 75 90) vce(none)
    matrix B = e(b)
    local nm : colfullnames B
    forvalues i = 1/`=colsof(B)' {
        local t : word `i' of `nm'
        put `fh' cic `k`s'' `t' B[1,`i'] . . . . e(N)
    }
}
* eight seeds, 1000 draws each, resampling within the four cells
forvalues s = 1/2 {
    forvalues q = 0/7 {
        set seed `=1000 + 100000 * `q''
        quietly cic dci y treat post `c`s'', at(10 25 50 75 90) vce(bootstrap, reps(1000) nodots)
        matrix V = e(V)
        matrix B = e(b)
        local nm : colfullnames B
        forvalues i = 1/`=colsof(B)' {
            local t : word `i' of `nm'
            put `fh' cicboot `k`s''_`q' `t' B[1,`i'] sqrt(V[`i',`i']) . . . e(N)
        }
    }
}
file close `fh'
