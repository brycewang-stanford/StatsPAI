* Reference posteriors for tests/reference_parity/test_bayes_choice_parity.py
* bayes: clogit, melogit and mepoisson on bayes_choice_panel.csv and
* bayes_choice_groups.csv. Writes bayes_choice_Stata.csv (posterior mean, sd,
* MCSE, percentiles) in the working directory; run inside this folder:
*   stata-mp -b do _generate_bayes_choice_Stata.do
version 18
clear all
set more off
tempname fh
file open `fh' using bayes_choice_Stata.csv, write replace
file write `fh' "model,name,mean,sd,mcse,median,q025,q975" _n

import delimited bayes_choice_panel.csv, clear
gen b2 = brand == 2
gen b3 = brand == 3
bayes, prior({choice:}, normal(0,100)) mcmcsize(100000) burnin(5000) thinning(2) rseed(201): ///
    clogit choice price feat b2 b3, group(case)
matrix s = e(mean) \ e(sd) \ e(mcse) \ e(median) \ e(cri)
local names : colnames s
forvalues j = 1/`=colsof(s)' {
    file write `fh' "clogit,`:word `j' of `names''"
    forvalues i = 1/6 {
        file write `fh' "," %12.0g (s[`i',`j'])
    }
    file write `fh' _n
}

import delimited bayes_choice_groups.csv, clear
bayes, prior({yes:}, normal(0,100)) prior({U0:sigma2}, igamma(1.5,0.5)) ///
    mcmcsize(60000) burnin(10000) thinning(5) rseed(202): melogit yes x || g:
matrix s = e(mean) \ e(sd) \ e(mcse) \ e(median) \ e(cri)
matrix list s
local names : colnames s
forvalues j = 1/`=colsof(s)' {
    file write `fh' "melogit,`:word `j' of `names''"
    forvalues i = 1/6 {
        file write `fh' "," %12.0g (s[`i',`j'])
    }
    file write `fh' _n
}

* observation-level normal error: one random effect per observation, with a
* fine thinning since Stata's sampler moves the effects one at a time
gen obs = _n
bayes, prior({count:}, normal(0,100)) prior({U0:sigma2}, igamma(1.5,0.5)) ///
    prior({UU0:sigma2}, igamma(3,0.5)) ///
    mcmcsize(20000) burnin(20000) thinning(10) rseed(203): ///
    mepoisson count x || g: || obs:
matrix s = e(mean) \ e(sd) \ e(mcse) \ e(median) \ e(cri)
matrix list s
local names : colnames s
local eqs : coleq s
forvalues j = 1/`=colsof(s)' {
    file write `fh' "mepoisson,`:word `j' of `eqs'':`:word `j' of `names''"
    forvalues i = 1/6 {
        file write `fh' "," %12.0g (s[`i',`j'])
    }
    file write `fh' _n
}
file close `fh'
display c(stata_version)
