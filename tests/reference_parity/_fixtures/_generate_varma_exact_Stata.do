* Exact-likelihood VARMA(1,1) and VMA(1) by Stata's sspace (stationary start),
* on y1, y2 of mts_varma_data.csv. (sspace refuses gaps, so
* the missing-value fits are checked against statsmodels instead.)
* Run in this folder: stata-mp -b do _generate_varma_exact_Stata.do
version 18
set processors 2
clear all
tempname fh
file open `fh' using varma_exact_Stata.csv, write replace text
file write `fh' "model,name,value,se" _n
program define dump
    args fh model
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local j = 0
    foreach nm of local names {
        local ++j
        file write `fh' "`model',`nm'," %21.17g (`b'[1,`j']) "," %21.17g (sqrt(`V'[`j',`j'])) _n
    }
    file write `fh' "`model',ll," %21.17g (e(ll)) ",." _n
end
import delimited using mts_varma_data.csv, asdouble clear
gen t = _n
tsset t
* State space in standardised shocks n: z_t = A z_{t-1} + D n_{t-1} + C n_t,
* so that M = D inv(C) and Sigma = C C'; nlcom returns both.
constraint 1 [z1]e.n2 = 0
constraint 2 [n1]e.n1 = 1
constraint 3 [n2]e.n2 = 1
constraint 4 [y1]z1 = 1
constraint 5 [y2]z2 = 1
program define derived
    args fh model
    local c11 [z1]e.n1
    local c21 [z2]e.n1
    local c22 [z2]e.n2
    nlcom (m11: [z1]L.n1/`c11' - [z1]L.n2*`c21'/(`c11'*`c22')) (m12: [z1]L.n2/`c22') ///
          (m21: [z2]L.n1/`c11' - [z2]L.n2*`c21'/(`c11'*`c22')) (m22: [z2]L.n2/`c22') ///
          (s11: `c11'^2) (s21: `c21'*`c11') (s22: `c21'^2 + `c22'^2)
    tempname b V
    matrix `b' = r(b)
    matrix `V' = r(V)
    local names : colnames `b'
    local j = 0
    foreach nm of local names {
        local ++j
        file write `fh' "`model',`nm'," %21.17g (`b'[1,`j']) "," %21.17g (sqrt(`V'[`j',`j'])) _n
    }
end
* Crude starting values on the invertible side: the likelihood has a second,
* lower maximum with a non-invertible MA part, where the default start ends.
* The columns of e(b) come from a run of no iterations.
program define start
    args b0
    matrix `b0' = e(b)
    local names : colfullnames `b0'
    local j = 0
    foreach nm of local names {
        local ++j
        matrix `b0'[1,`j'] = 0
        if "`nm'" == "z1:L.z1" matrix `b0'[1,`j'] = .5
        if "`nm'" == "z2:L.z2" matrix `b0'[1,`j'] = .4
        if "`nm'" == "z1:L.n1" matrix `b0'[1,`j'] = .6
        if inlist("`nm'", "z1:L.n2", "z2:L.n1") matrix `b0'[1,`j'] = .1
        if inlist("`nm'", "z2:L.n2", "z2:e.n1") matrix `b0'[1,`j'] = .3
        if inlist("`nm'", "z1:e.n1", "z2:e.n2", "y1:_cons", "y2:_cons") matrix `b0'[1,`j'] = 1
        if inlist("`nm'", "n1:e.n1", "n2:e.n2", "y1:z1", "y2:z2") matrix `b0'[1,`j'] = 1
    }
end
tempname b0
local tight "iterate(100) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-10)"
local miss 0
if 1 {
    local model (z1 L.z1 L.z2 L.n1 L.n2 e.n1 e.n2, state noconstant) ///
         (z2 L.z1 L.z2 L.n1 L.n2 e.n1 e.n2, state noconstant) ///
         (n1 e.n1, state noconstant) (n2 e.n2, state noconstant) ///
         (y1 z1) (y2 z2)
    quietly sspace `model', constraints(1/5) covstate(identity) iterate(0)
    start `b0'
    sspace `model', constraints(1/5) covstate(identity) `tight' from(`b0')
    derived `fh' varma11_m`miss'
    dump `fh' varma11_m`miss'
    if !`miss' {
        tsappend, add(4)
        forvalues i = 1/2 {
            predict double f`i', dynamic(261) equation(y`i') rmse(r`i')
            forvalues h = 1/4 {
                file write `fh' "varma11_fc,y`i'_`h'," %21.17g (f`i'[260+`h']) "," %21.17g (r`i'[260+`h']) _n
            }
        }
        drop if t > 260
    }
    local model (z1 L.n1 L.n2 e.n1 e.n2, state noconstant) ///
         (z2 L.n1 L.n2 e.n1 e.n2, state noconstant) ///
         (n1 e.n1, state noconstant) (n2 e.n2, state noconstant) ///
         (y1 z1) (y2 z2)
    quietly sspace `model', constraints(1/5) covstate(identity) iterate(0)
    start `b0'
    sspace `model', constraints(1/5) covstate(identity) `tight' from(`b0')
    derived `fh' vma1_m`miss'
    dump `fh' vma1_m`miss'
}
file close `fh'
