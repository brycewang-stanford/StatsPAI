* Stata reference for sp.cox(ties="exactm"), the exact marginal likelihood.
*
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_cox_exactm_Stata.do
*
* Reads gaps_surv.csv (_generate_gaps_epi_data.py); writes
* cox_exactm_Stata.csv (long: case, name, value). Stata 18 MP, stcox only.
* The "coarse" cases round time up to a multiple of ten, which leaves
* up to 83 failures at one time: more than the 15-point quadrature of stcox
* can integrate (see test_cox_exactm_parity.py).
clear all
set type double
tempname fh
file open `fh' using "cox_exactm_Stata.csv", write replace
file write `fh' "case,name,value" _n

program define _fit
    args fh case
    matrix T = r(table)
    foreach v in age ecog arm {
        local j = colnumb(T, "`v'")
        file write `fh' "`case',b_`v'," %24.16e (T[1,`j']) _n
        file write `fh' "`case',se_`v'," %24.16e (T[2,`j']) _n
        file write `fh' "`case',p_`v'," %24.16e (T[4,`j']) _n
        file write `fh' "`case',lo_`v'," %24.16e (T[5,`j']) _n
        file write `fh' "`case',hi_`v'," %24.16e (T[6,`j']) _n
    }
    file write `fh' "`case',ll," %24.16e (e(ll)) _n
    file write `fh' "`case',ll_0," %24.16e (e(ll_0)) _n
end

import delimited "gaps_surv.csv", clear
stset time, failure(event)
stcox age ecog arm, exactm nohr
_fit `fh' plain
stcox age ecog arm, exactm nohr strata(site)
_fit `fh' strata
stset time, failure(event) enter(time entry)
stcox age ecog arm, exactm nohr
_fit `fh' entry
stcox age ecog arm, exactm nohr strata(site)
_fit `fh' entry_strata
gen coarse = 10 * ceil(time / 10)
stset coarse, failure(event)
stcox age ecog arm, exactm nohr
_fit `fh' coarse
stcox age ecog arm, exactm nohr strata(site)
_fit `fh' coarse_strata
bysort coarse: egen d = total(event)
bysort coarse: gen n = _N
tabstat d n, by(coarse)
file close `fh'
