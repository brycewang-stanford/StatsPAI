* Stata side of test_option_values_mediation_parity.py: package cmed 0.5.1.
* cmed takes regress, logit or poisson for the mediator and logit or ologit
* for the confounder; _generate_option_values_mediation_R.R has the rest.
* stata-mp -b do _generate_option_values_mediation_Stata.do <folder of cmed> <folder of the fixtures>
version 18
clear all
set processors 2
set type double
adopath ++ "`1'"
import delimited "`2'/option_values_mediation.csv", asdouble clear
tempname fh
file open `fh' using "`2'/option_values_mediation_Stata.csv", write replace
file write `fh' "case,effect,estimate" _n
program define keepb
    args fh tag
    matrix b = e(b)
    local names : colfullnames b
    local j = 0
    foreach nm of local names {
        local ++j
        file write `fh' "`tag',`nm'," %24.16e (b[1,`j']) _n
    }
end
global R reps(2) seed(1)
global C x1 x2
cmed ipw yc ((poisson) cnt) d = $C, $R mvalue(1)
keepb `fh' cde_poisson
cmed ipw yc ((regress) m2) d = $C, $R mvalue(0.5)
keepb `fh' cde_linear
cmed ipw yc ((logit) m1) d = $C, $R mvalue(1)
keepb `fh' cde_logit
cmed ipw yc ((poisson) cnt) ((ologit) lo) d = $C, $R
keepb `fh' int_poisson_ologit
cmed ipw yc ((regress) m2) ((logit) lb) d = $C, $R
keepb `fh' int_linear_logit
file close `fh'
