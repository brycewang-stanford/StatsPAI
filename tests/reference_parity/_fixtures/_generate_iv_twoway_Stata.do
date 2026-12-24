* Two-way clustered IV in Stata: every convention of ivreg2 and ivreghdfe.
* Data: vce_menu_data.csv (g x yr clusters), and vce_menu_nonpsd_twoway.csv,
* whose raw covariance is not positive semi-definite.
* For each fit: b, se, p and the 95% limits of d and x1 as the program prints
* them, e(df_r) (missing: normal), and the rk statistics e(idstat) e(widstat).
* Requires ivreg2 4.1.12, ranktest, ivreghdfe, reghdfe. Run from the
* repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_iv_twoway_Stata.do
version 18
clear all
set type double
global FIX "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "$FIX/iv_twoway_Stata.csv", write replace text
file write `fh' "key,term,b,se,p,lo,hi,df_r,idstat,widstat" _n

capture program drop _put
program define _put
    args fh key terms
    tempname T
    ereturn display
    matrix `T' = r(table)
    foreach t of local terms {
        file write `fh' "`key',`t'"
        foreach s in b se pvalue ll ul {
            file write `fh' "," %24.17e (`T'["`s'", "`t'"])
        }
        file write `fh' "," (e(df_r)) "," %24.17e (e(idstat)) "," %24.17e (e(widstat)) _n
    }
end

import delimited "$FIX/vce_menu_data.csv", clear asdouble
foreach sm in "" small {
    local tag = cond("`sm'" == "", "nosmall", "small")
    ivreg2 y x1 x2 x3 (d = z1 z2), cluster(g yr) `sm'
    _put `fh' "ivreg2_2sls_`tag'" "d x1 _cons"
    ivreg2 y x1 x2 x3 (d = z1 z2), liml cluster(g yr) `sm'
    _put `fh' "ivreg2_liml_`tag'" "d x1 _cons"
    ivreg2 y x1 x2 x3 (d = z1 z2), fuller(1) cluster(g yr) `sm'
    _put `fh' "ivreg2_fuller_`tag'" "d x1 _cons"
    ivreg2 y x1 x2 x3 (d = z1 z2), fuller(4) cluster(g yr) `sm'
    _put `fh' "ivreg2_fuller4_`tag'" "d x1 _cons"
}
ivreg2 y x1 x2 x3 (d = z1 z2) [aw=w], cluster(g yr) small
_put `fh' "ivreg2_2sls_aw_small" "d x1 _cons"
ivreghdfe y x1 x2 x3 (d = z1 z2), absorb(yr) cluster(g yr)
_put `fh' "ivreghdfe_2sls_absorb_yr" "d x1"
ivreghdfe y x1 x2 x3 (d = z1 z2), absorb(h) cluster(g yr)
_put `fh' "ivreghdfe_2sls_absorb_h" "d x1"
ivreghdfe y x1 x2 x3 (d = z1 z2), absorb(h) cluster(g yr) liml
_put `fh' "ivreghdfe_liml_absorb_h" "d x1"

import delimited "$FIX/vce_menu_nonpsd_twoway.csv", clear asdouble
ivreg2 y x (d = z), cluster(a b) small
_put `fh' "ivreg2_nonpsd_small" "d x _cons"
file close `fh'
