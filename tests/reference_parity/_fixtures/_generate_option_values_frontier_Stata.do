* Stochastic frontiers: variance estimators, inefficiency distributions and
* both efficiency predictors (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_frontier_Stata.do
* Official frontier on frontier_struct_malm.csv (three periods, 80 units) and
* on tests/r_parity/data/29_panel_sfa.csv.
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_frontier_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'
global tight "nolog tolerance(1e-12) ltolerance(1e-15) nrtolerance(1e-14)"

program fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
    file write $H "`key',ll," %24.16g (e(ll)) "," _n
end

* ---- variance estimators, production and cost. Not the truncated normal:
* frontier refuses vce(robust) with it and returns e(V) = 0 for vce(opg)
import delimited using "tests/r_parity/data/29_panel_sfa.csv", clear asdouble
gen neg = -lny
foreach d in hnormal exponential {
    foreach v in robust opg "cluster unit" {
        local w = word("`v'", 1)
        fit p_`d'_`w' frontier lny lnk lnl, distribution(`d') vce(`v') $tight
        fit c_`d'_`w' frontier neg lnk lnl, cost distribution(`d') vce(`v') $tight
    }
}
* ---- true fixed effects: unit dummies, 10 firms of 30 rows
sort unit year
gen long firm = floor(unit / 5)
gen y2 = lny - 1.5 * abs(sin(1.7 * _n))^3
fit tfe_opg     frontier y2 lnk lnl i.firm, vce(opg) $tight
fit tfe_robust  frontier y2 lnk lnl i.firm, vce(robust) $tight
fit tfe_cluster frontier y2 lnk lnl i.firm, vce(cluster firm) $tight
* ---- one frontier per period, with the efficiency predictors of each unit
import delimited using "`fx'/frontier_struct_malm.csv", clear asdouble
gen neg = -y
foreach d in hnormal exponential tnormal {
    foreach c in p c {
        gen te_`d'_`c' = .
        gen u_`d'_`c' = .
        forvalues t = 1/3 {
            local y = cond("`c'" == "p", "y", "neg")
            local cost = cond("`c'" == "p", "", "cost")
            fit t`t'_`d'_`c' frontier `y' x1 x2 if t == `t', `cost' distribution(`d') $tight
            predict a if e(sample), te
            predict b if e(sample), u
            replace te_`d'_`c' = a if t == `t'
            replace u_`d'_`c' = b if t == `t'
            drop a b
        }
    }
}
format te_* u_* %24.16g
export delimited id t te_* u_* using "`fx'/option_values_frontier_te_Stata.csv", replace datafmt
file close `h'
