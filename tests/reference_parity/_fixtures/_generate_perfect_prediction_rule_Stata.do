* Stata reference for tests/reference_parity/test_perfect_prediction_rule_Stata_parity.py
* 131 small designs (perfect_prediction_rule.csv, one block of rows per id) with the
* right-hand sides of perfect_prediction_rule_specs.csv. Designs 1-11 are written by
* hand (0/1, 1/2, 0/3, -1/0 and -1/1 codings, complete separation, no perfect
* prediction); the others are random draws in which the outcome is often set to a
* constant on one side of a dummy, in a level of a factor or in a cell of two.
version 18
clear all
set more off
import delimited using perfect_prediction_rule_specs.csv, varnames(1) clear
local M = _N
forvalues i = 1/`M' {
    local r`i' = rhs[`i']
}
import delimited using perfect_prediction_rule.csv, clear asdouble
tempfile all
save `all'
file open f using perfect_prediction_rule_Stata.csv, write replace
file write f "id;model;rc;N;ll;missing;names;b;se;p" _n
forvalues i = 1/`M' {
    use `all' if id == `i', clear
    foreach c in logit probit cloglog fweight pweight {
        local cmd = cond(inlist("`c'", "fweight", "pweight"), "logit", "`c'")
        local wt = cond("`cmd'" == "`c'", "", "[`c'=w]")
        cap `cmd' y `r`i'' `wt', iterate(60) tol(1e-12) nrtol(1e-13) ltol(1e-14)
        local rc = _rc
        if `rc' {
            file write f "`i';`c';`rc';;;;;;;" _n
            continue
        }
        mat b = e(b)
        mat V = e(V)
        local nm : colfullnames b
        local bs
        local ss
        forvalues j = 1/`=colsof(b)' {
            local bs `bs' `=string(b[1,`j'], "%21.17g")'
            local ss `ss' `=string(sqrt(V[`j',`j']), "%21.17g")'
        }
        local n = e(N)
        local ll = string(e(ll), "%21.17g")
        cap drop p
        qui predict double p
        local ms
        forvalues j = 1/`=_N' {
            if missing(p[`j']) local ms `ms' `j'
        }
        * cloglog stores no rules: its predictions are recorded instead
        local ps
        if "`c'" == "cloglog" {
            forvalues j = 1/`=_N' {
                local ps `ps' `=string(p[`j'], "%15.10g")'
            }
        }
        file write f "`i';`c';0;`n';`ll';`ms';`nm';`bs';`ss';`ps'" _n
    }
}
file close f
