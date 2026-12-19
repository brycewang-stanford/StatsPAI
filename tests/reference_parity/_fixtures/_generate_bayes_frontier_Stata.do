* Stata reference for the likelihood sp.bayes_frontier samples from.
* Run from the repository root:
*   python tests/reference_parity/_fixtures/_generate_bayes_frontier_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_bayes_frontier_Stata.do
* Writes tests/reference_parity/_fixtures/bayes_frontier_Stata.json (%24.16e).
* Official Stata only: frontier (cross-section; exponential, half-normal and
* truncated-normal inefficiency; production and cost) and xtfrontier, ti
* (panel, time-invariant truncated-normal inefficiency). Each block stores
* e(b), its standard errors and e(ll). Stata has no Bayesian frontier
* command (bayes: frontier is not allowed; the generator records the return
* code), so the reference is the maximum-likelihood fit of the same density.
version 18
clear all
set type double
local fix "tests/reference_parity/_fixtures"

capture program drop wfit
program define wfit
    args fh key last
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local k = colsof(`b')
    local names : colfullnames `b'
    file write `fh' `"  "`key'": {"names": ["'
    local j = 0
    foreach n of local names {
        local ++j
        if `j' > 1 file write `fh' ", "
        file write `fh' `""`n'""'
    }
    file write `fh' `"], "b": ["'
    forvalues j = 1/`k' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (`b'[1, `j'])
    }
    file write `fh' `"], "se": ["'
    forvalues j = 1/`k' {
        if `j' > 1 file write `fh' ", "
        file write `fh' %24.16e (sqrt(`V'[`j', `j']))
    }
    file write `fh' `"], "ll": "' %24.16e (e(ll)) `", "N": "' (e(N)) "}`last'" _n
end

tempname fh
file open `fh' using "`fix'/bayes_frontier_Stata.json", write replace
file write `fh' "{" _n
file write `fh' `"  "versions": {"stata": "`c(stata_version)'", "born": "`c(born_date)'"},"' _n

import delimited using "`fix'/bayes_frontier_cs.csv", clear asdouble
capture bayes: frontier y x1 x2
file write `fh' `"  "bayes_prefix_frontier_rc": "' (_rc) "," _n
frontier y x1 x2, distribution(exponential) nrtolerance(1e-12)
wfit `fh' cs_exponential ","
frontier y x1 x2, distribution(hnormal) nrtolerance(1e-12)
wfit `fh' cs_hnormal ","
frontier y x1 x2, distribution(tnormal) nrtolerance(1e-12)
wfit `fh' cs_tnormal ","
frontier c x1 x2, distribution(exponential) cost nrtolerance(1e-12)
wfit `fh' cs_cost_exponential ","
frontier c x1 x2, distribution(hnormal) cost nrtolerance(1e-12)
wfit `fh' cs_cost_hnormal ","

import delimited using "`fix'/bayes_frontier_panel.csv", clear asdouble
xtset id t
xtfrontier y x1 x2, ti nrtolerance(1e-12)
wfit `fh' panel_ti_tnormal ""
file write `fh' "}" _n
file close `fh'
