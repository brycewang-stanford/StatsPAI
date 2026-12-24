* Regenerates xtfrontier_tre_Stata.csv: sfpanel (SSC), model(tre), whose
* simulated likelihood integrates the unit effect over Halton draws.
* Data: xtfrontier_tre.csv (_generate_xtfrontier_tre_data.py).
* Run from this folder:  stata-mp -b do _generate_xtfrontier_tre_Stata.do
version 18
clear all
set type double
import delimited "xtfrontier_tre.csv", clear asdouble
xtset unit year
tempname H
file open `H' using "xtfrontier_tre_Stata.csv", write replace text
file write `H' "nsim,name,value" _n
foreach m in 50 500 5000 {
    sfpanel yt lnk lnl, model(tre) dist(hnormal) simtype(halton) base(7) ///
        nsim(`m') tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
    matrix b = e(b)
    local names : colfullnames b
    local j = 0
    foreach n of local names {
        local ++j
        file write `H' "`m',`n'," %24.17g (b[1, `j']) _n
    }
    file write `H' "`m',ll," %24.17g (e(ll)) _n
}
file close `H'
