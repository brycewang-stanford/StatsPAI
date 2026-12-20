* Seed-replication study seed1, Stata side (2026-12-20, round 2): bayes: clogit
* on bayes_choice_panel.csv, normal(0, 100) priors. Protocol and margins:
* _generate_seed1_py.py, written before either side was run. 20 runs, seeds
* 1000 + 100000 k, k = 101..120. Run inside this folder:
*   stata-mp -b do _generate_seed1_Stata.do
version 18
clear all
set more off
tempname fh
file open `fh' using seed1_clogit_Stata.csv, write replace
file write `fh' "seed,name,mean,sd" _n
import delimited bayes_choice_panel.csv, clear
gen b2 = brand == 2
gen b3 = brand == 3
forvalues k = 101/120 {
    local seed = 1000 + 100000 * `k'
    quietly bayes, prior({choice:}, normal(0,100)) mcmcsize(10000) ///
        burnin(5000) thinning(5) rseed(`seed'): ///
        clogit choice price feat b2 b3, group(case)
    matrix s = e(mean) \ e(sd)
    local names : colnames s
    forvalues j = 1/`=colsof(s)' {
        file write `fh' "`seed',`:word `j' of `names''," %21.0g (s[1,`j']) "," %21.0g (s[2,`j']) _n
    }
}
file close `fh'
display c(stata_version)
