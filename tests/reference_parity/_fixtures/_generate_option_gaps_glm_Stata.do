* glm, vce(opg): the outer product of the gradients (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_gaps_glm_Stata.do
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_gaps_glm_Stata.csv", write replace
file write `h' "key,value" _n
import delimited using "`fx'/option_gaps_glm.csv", clear asdouble
local gau family(gaussian) link(identity)
local poi family(poisson) link(log)
local poe family(poisson) link(log) exposure(exposure)
local bin family(binomial) link(logit)
local prb family(binomial) link(probit)
local gam family(gamma) link(log)
foreach m in gau poi poe bin prb gam {
    local y = cond("`m'"=="poe","poi",cond("`m'"=="prb","bin","`m'"))
    foreach v in opg oim eim {
        glm `y' x1 x2, ``m'' vce(`v') ltolerance(1e-13) tolerance(1e-13)
        foreach p in x1 x2 _cons {
            file write `h' "`m'_`v'_b_`p'," %24.16g (_b[`p']) _n
            file write `h' "`m'_`v'_se_`p'," %24.16g (_se[`p']) _n
        }
    }
}
file close `h'
