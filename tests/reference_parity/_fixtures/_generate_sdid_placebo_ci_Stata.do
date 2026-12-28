* The placebo estimates of a design with one treated unit from Stata sdid
* 2.0.2 (SSC), for sp.sdid(treat=, ci_method="placebo"). sdid reports the
* standard error of vce(placebo) only, so each control in turn is given the
* treatment on the controls-only panel and its estimate is kept (Algorithm 4
* with every control used once). The estimate is read from e(tau): e(ATT)
* holds 7 significant digits.
* Data: tests/r_parity/data/12_sdid.csv, and did_synth_sdid_panel.csv with
* one of its five treated units (u26).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_sdid_placebo_ci_Stata.do
version 18
clear all
set processors 1
set type double
file open fh using "tests/reference_parity/_fixtures/sdid_placebo_ci_Stata.csv", write text replace
file write fh "data,method,covariates,unit,estimate" _n

capture program drop every_control
program define every_control
    args tag y id t first treated cov
    foreach m in sdid sc did {
        if "`cov'" != "" & "`m'" != "sdid" continue
        local copt = cond("`cov'" == "", "", "covariates(`cov', projected)")
        quietly sdid `y' `id' `t' w, vce(noinference) method(`m') `copt'
        matrix tau = e(tau)
        file write fh "`tag',`m',`cov',`treated'," %21.15e (tau[1,1]) _n
        preserve
        quietly drop if `id' == "`treated'"
        quietly levelsof `id', local(controls)
        foreach c of local controls {
            quietly replace w = (`id' == "`c'") & `t' >= `first'
            quietly sdid `y' `id' `t' w, vce(noinference) method(`m') `copt'
            matrix tau = e(tau)
            file write fh "`tag',`m',`cov',`c'," %21.15e (tau[1,1]) _n
        }
        restore
    }
end

import delimited "tests/r_parity/data/12_sdid.csv", clear asdouble
generate w = treated
every_control prop99 cigsale state year 1989 California
every_control prop99 cigsale state year 1989 California retprice

import delimited "tests/reference_parity/_fixtures/did_synth_sdid_panel.csv", clear asdouble
drop if inlist(unit, "u27", "u28", "u29", "u30")
generate w = treated
quietly summarize year if treated == 1
every_control one_of_five y unit year `r(min)' u26
file close fh
