* Chamberlain's correlated random effects: Stata references for
* tests/reference_parity/test_chamberlain_parity.py, on chamberlain_data.csv
* (written by _generate_chamberlain.R).
*   gls_*  xtreg, re with x of every period added by hand
*   md_*   minimum distance with official commands. The reduced form is an
*          exactly identified gmm; e(W) is the inverse of the variance of its
*          moments. The restricted model is a one-step gmm with that weight:
*          for a linear model it is the optimal minimum-distance estimator, and
*          e(J) the minimised distance. The standard errors use the variance
*          of the reduced form itself, (R' V^-1 R)^-1 (sureg / gmm e(V)).
version 18
set more off
set type double
import delimited chamberlain_data.csv, clear asdouble
tempname fh
file open `fh' using "chamberlain_Stata.csv", write replace
file write `fh' "case,term,b,se,p,ll,ul" _n
capture program drop wr
program define wr
    args fh case
    tempname T
    matrix `T' = r(table)
    local names : colfullnames `T'
    local j 0
    foreach n of local names {
        local ++j
        if `T'[2,`j'] < . {
            file write `fh' "`case',`n'," %25.17e (`T'[1,`j']) "," %25.17e (`T'[2,`j']) "," ///
                %25.17e (`T'[4,`j']) "," %25.17e (`T'[5,`j']) "," %25.17e (`T'[6,`j']) _n
        }
    }
end
mata:
// standard errors of the restricted model, (R' V^-1 R)^-1 with V = e(V) of the
// reduced form; parameters: b (K), l (k), an intercept for each period
real rowvector md_se(real scalar k, real scalar T, real scalar K)
{
    real matrix V, R, C
    real scalar t, j, row
    V = st_matrix("V")
    R = J(T*(k + 1), K + k + T, 0)
    for (t = 1; t <= T; t++) {
        row = (t - 1)*(k + 1)
        for (j = 1; j <= K; j++) R[row + (j - 1)*T + t, j] = 1
        for (j = 1; j <= k; j++) R[row + j, K + j] = 1
        R[row + k + 1, K + k + t] = 1
    }
    C = invsym(R' * invsym(V) * R)
    return(sqrt(diagonal(C))')
}
end
capture program drop sc
program define sc
    args fh case name value
    file write `fh' "`case',`name'," %25.17e (`value') ",,,," _n
end

* ---- GLS -----------------------------------------------------------------
xtset id t
local lam
foreach v in x1 x2 h {
    forvalues s = 2001/2005 {
        egen double `v'_t`s' = total(cond(t == `s', `v', 0)), by(id)
        local lam `lam' `v'_t`s'
    }
}
foreach c in "unadjusted|" "robust|vce(robust)" "cluster_st|vce(cluster st)" {
    gettoken tag opt : c, parse("|")
    local opt = subinstr("`opt'", "|", "", 1)
    quietly xtreg y x1 x2 h z `lam', re `opt'
    wr `fh' gls_`tag'
    sc `fh' gls_`tag' r2_w e(r2_w)
    sc `fh' gls_`tag' r2_b e(r2_b)
    sc `fh' gls_`tag' r2_o e(r2_o)
    sc `fh' gls_`tag' sigma_u e(sigma_u)
    sc `fh' gls_`tag' sigma_e e(sigma_e)
    quietly test `lam'
    sc `fh' gls_`tag' wald r(chi2)
    sc `fh' gls_`tag' wald_df r(df)
}
quietly xtreg y x1 x2 h i.t `lam', re vce(robust)
wr `fh' gls_time_robust
drop `lam'
* complete units of a panel with missing values
egen byte miss = max(missing(x2m)), by(id)
local lam
foreach v in x1 x2m {
    forvalues s = 2001/2005 {
        egen double `v'_t`s' = total(cond(t == `s', `v', 0)), by(id)
        local lam `lam' `v'_t`s'
    }
}
quietly xtreg y x1 x2m `lam' if !miss, re vce(robust)
wr `fh' gls_complete_robust
drop `lam' miss x2m st

* ---- minimum distance -----------------------------------------------------
reshape wide y x1 x2 h, i(id) j(t)
* regressor by regressor, as xvars in every equation
local X x12001 x12002 x12003 x12004 x12005 x22001 x22002 x22003 x22004 x22005 ///
    h2001 h2002 h2003 h2004 h2005
foreach variant in "nonrobust|0" "robust|0" "nonrobust|1" "robust|1" {
    gettoken v z : variant, parse("|")
    local withz = substr("`z'", 2, 1)
    local XX `X'
    if `withz' local XX `X' z
    local U
    local M
    forvalues s = 2001/2005 {
        local U `U' (y`s' - {p`s':`XX' _cons})
        local l = cond(`s' == 2001, "{l:`XX'}", "{l:}")
        local M `M' (y`s' - {x1}*x1`s' - {x2}*x2`s' - {h}*h`s' - `l' - {a`s'})
    }
    local w = cond("`v'" == "robust", "robust", "unadjusted")
    quietly gmm `U', instruments(`XX') twostep winitial(unadjusted, independent) ///
        wmatrix(`w') vce(`w')
    matrix W = e(W)
    matrix V = e(V)
    quietly gmm `M', instruments(`XX') onestep winitial(W) vce(unadjusted)
    matrix B = e(b)
    local case md_`v'
    if `withz' local case md_z_`v'
    sc `fh' `case' J e(J)
    local k : word count `XX'
    local over = 5*(`k' + 1) - colsof(B)
    sc `fh' `case' J_df `over'
    mata: st_matrix("SE", md_se(`k', 5, 3))
    local names : colfullnames B
    local j 0
    foreach n of local names {
        local ++j
        file write `fh' "`case',`n'," %25.17e (B[1,`j']) "," %25.17e (SE[1,`j']) ",,," _n
    }
}
file close `fh'
