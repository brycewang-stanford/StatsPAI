* Stata rdhte 0.2.1 under two releases of rdrobust, the cells of
* _generate_rdhte_release_R.R. rdhte takes its bandwidths from the rdbwselect
* that is on the adopath. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rdhte_release_Stata.do RELEASE [ADO]
* RELEASE is the version line of rdrobust.ado (11.1.1 or 11.1.3); ADO is a
* directory in front of the adopath that holds it. rdhte needs rdrobust 11, so
* 4.0.0 has no Stata side. Cells 2 and 12 (vce hc0) are left out: Stata's
* vce(hc0) reports its vce(hc1) numbers.
args release ado
version 18
set processors 1
set more off
if "`ado'" != "" {
    adopath ++ "`ado'"
    mata: mata mlib index
}
findfile rdrobust.ado
scalar src = fileread("`r(fn)'")
assert strpos(src, "*! version `release'")

global fx "tests/reference_parity/_fixtures"
import delimited using "$fx/rd_iv_hte.csv", clear asdouble
replace x = real(string(x, "%9.2f"))
file open out using "$fx/rdhte_release_Stata_`release'.csv", write replace
file write out "cell,what,i,value" _n

capture program drop putm
program define putm
    args cell what M
    local k 0
    forvalues i = 1/`=rowsof(`M')' {
        forvalues j = 1/`=colsof(`M')' {
            local ++k
            if !missing(`M'[`i',`j']) file write out "`cell',`what',`k'," %24.16e (`M'[`i',`j']) _n
        }
    }
end
capture program drop cell
program define cell
    gettoken cell 0 : 0
    gettoken cov rest : 0, parse(",")
    gettoken comma rest : rest, parse(",")
    tempname M
    quietly rdbwhte y x, covs_hte(`cov') `rest'
    matrix `M' = e(h)
    putm `cell' h `M'
    quietly rdhte y x, covs_hte(`cov') `rest'
    foreach pair in "coef tau_hat" "coef_bc tau_bc" "se_rb tau_se" "pv tau_pv" "lo tau_ci_lb" "up tau_ci_ub" {
        gettoken what name : pair
        matrix `M' = e(`=trim("`name'")')
        putm `cell' `what' `M'
    }
end
local base 0
foreach cov in "c.z" "i.zb" {
    cell `=`base'+1' `cov',
    cell `=`base'+3' `cov', vce(hc1)
    cell `=`base'+4' `cov', vce(hc2)
    cell `=`base'+5' `cov', kernel(uni)
    cell `=`base'+6' `cov', kernel(epa)
    cell `=`base'+7' `cov', p(2)
    cell `=`base'+8' `cov', bwselect(msetwo)
    cell `=`base'+9' `cov', bwselect(cerrd)
    cell `=`base'+10' `cov', vce(cluster cl)
    local base 10
}
file close out
