* Stata estimates run to convergence, for gaps that came from the default
* (or an only moderately tight) stopping rule. Read by
* tests/reference_parity/test_w5_causes_parity.py.
* Run from the repository root:
*   stata-mp -q -b do tests/reference_parity/_fixtures/_generate_optimisers_tight_Stata.do
version 18
clear all
set processors 1
set type double
local fix "tests/reference_parity/_fixtures"
tempname h
file open `h' using "`fix'/optimisers_tight_Stata.csv", write text replace
file write `h' "case,name,b,se" _n
capture program drop dump
program define dump
    args h case
    matrix B = e(b)
    matrix V = e(V)
    local names : colfullnames B
    local j = 0
    foreach c of local names {
        local ++j
        file write `h' "`case',`c'," %24.17e (B[1,`j']) "," %24.17e (sqrt(V[`j',`j'])) _n
    }
    if !missing(e(ll)) file write `h' "`case',_ll," %24.17e (e(ll)) "," _n
end
local tight nolog tolerance(1e-14) ltolerance(0) nrtolerance(1e-14) iterate(60)

* ---- the vce() grid of test_vce_grammar_stata_parity.py --------------------
import delimited using "`fix'/vce_grammar_data.csv", clear asdouble
foreach v in oim robust "cluster g" {
    local tag : word 1 of `v'
    betareg yf x1 x2, vce(`v') `tight'
    dump `h' betareg_`tag'
    truncreg ytr x1 x2 if ytr > 0, ll(0) vce(`v') `tight'
    dump `h' truncreg_`tag'
    zinb yzn x1 x2, inflate(x1 x2) vce(`v') `tight'
    dump `h' zinb_`tag'
    glm yl x1 x2, family(gaussian) link(log) vce(`v') `tight'
    dump `h' glm_log_`tag'
}

* ---- population-averaged models of test_stata_translation_p28_parity.py ----
import delimited using "`fix'/panel_hac_data.csv", clear asdouble
xtset id t
xtreg y x x2, pa nolog tolerance(1e-14) iterate(500)
dump `h' xtpa
xtreg y x x2, pa corr(ar 1) vce(robust) nolog tolerance(1e-14) iterate(500)
dump `h' xtpa_ar1

* ---- nls, vce(opg): mlexp with the derivatives supplied --------------------
import delimited using "`fix'/estopt_nls.csv", clear asdouble
mlexp (lnnormalden(y, {a=2}+{b=3}*x^{c=.5}, exp({ls=0}))), vce(opg) `tight' ///
    derivative(/a = (y-({a}+{b}*x^{c}))/exp({ls})^2) ///
    derivative(/b = (y-({a}+{b}*x^{c}))/exp({ls})^2*x^{c}) ///
    derivative(/c = (y-({a}+{b}*x^{c}))/exp({ls})^2*{b}*x^{c}*ln(x)) ///
    derivative(/ls = (y-({a}+{b}*x^{c}))^2/exp({ls})^2-1)
dump `h' nls_opg

* ---- truncated NB1 ----------------------------------------------------------
import delimited using "`fix'/pc_regression_ldv.csv", clear asdouble
tnbreg cnt x1 x2 if cnt > 0, ll(0) dispersion(constant) `tight'
dump `h' tnbreg_constant

* ---- Heckman two-step: the probit run to convergence, and the two-step -------
* command, whose own probit has no tolerance option, with its full e(V)
import delimited using "src/statspai/datasets/data/lalonde_matchit.csv", clear asdouble
quietly generate double y = re78 if re78 > 0
generate byte sel = y < .
probit sel age educ married, `tight'
dump `h' heckman_probit
heckman y age educ, select(age educ married) twostep
dump `h' heckman_twostep
matrix V = e(V)
matrix G = V["select:", "select:"]
forvalues i = 1/4 {
    forvalues j = 1/4 {
        file write `h' "heckman_select_V,`i'_`j'," %24.17e (G[`i',`j']) "," _n
    }
}
file close `h'
