* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_hausman_generic_parity.py
*
* Requires: Stata 18 (official commands only).
* Run:      stata-mp -b do _generate_hausman_generic_Stata.do  (this directory)
*
* `hausman` between two stored fits, with its three variance options, on the
* committed panel hausman_data.csv (written by _generate_hausman_stata.do):
* fixed effects against random effects, and fixed effects against pooled
* least squares. Writes hausman_generic_Stata.txt: "key value" per line.
* ---------------------------------------------------------------------------
version 18
clear all
set type double
import delimited using "hausman_data.csv", clear asdouble
xtset id year

capture file close fh
file open fh using "hausman_generic_Stata.txt", write replace text
file write fh "stata_version `c(stata_version)'" _n
capture program drop put
program define put
    args key value
    file write fh "`key' " %25.17e (`value') _n
end

foreach p in a b {
    quietly xtreg y`p' x1`p' x2, fe
    estimates store fe
    quietly xtreg y`p' x1`p' x2, re
    estimates store re
    quietly regress y`p' x1`p' x2
    estimates store ols
    foreach eff in re ols {
        foreach opt in none sigmamore sigmaless {
            local o = cond("`opt'" == "none", "", "`opt'")
            quietly hausman fe `eff', `o'
            put `p'.fe_`eff'.`opt'.chi2 r(chi2)
            put `p'.fe_`eff'.`opt'.df r(df)
            put `p'.fe_`eff'.`opt'.p r(p)
        }
    }
}
file close fh
