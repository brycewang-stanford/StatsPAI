* Reference values for tests/reference_parity/test_mte_mtefe_parity.py
* (sp.mte against Stata mtefe, separate approach with a polynomial MTR).
*
* Stata 18 MP with mtefe (M. E. Andresen, SSC). Run from this folder:
*     stata-mp -b do _generate_mte_Stata.do
* Reads mte_mtefe.csv (written by _generate_mte_data.py); writes
* mte_Stata.csv, one number per row (key, value at %24.17g), and a
* "version_mtefe" row with the first line of the ado-file.
* mtefe is installed from SSC into a private directory outside the
* repository if it is missing, never into the user's PLUS directory.
clear all
set more off
set type double
capture mkdir "~/.statspai-ado-pc-iv2"
adopath ++ "~/.statspai-ado-pc-iv2"
capture which mtefe
if _rc {
    net set ado "~/.statspai-ado-pc-iv2"
    ssc install mtefe
}

import delimited using "mte_mtefe.csv", clear case(preserve) asdouble

tempname post
postfile `post' str60 key double value str120 text using "_mte_tmp", replace
quietly findfile mtefe.ado
tempname fh
file open `fh' using "`r(fn)'", read text
file read `fh' line
file close `fh'
post `post' ("version_mtefe") (.) (`"`macval(line)'"')
post `post' ("version_stata") (c(stata_version)) ("`c(born_date)'")

* mtefe fits its first stage with -logit- / -probit- at Stata's default
* convergence tolerance. For the logit that stops about 1e-7 short of the
* maximum on these data (three iterations), which moves every number of
* the logit cases by 1e-7 or more. Both solutions are recorded so that the
* test can show which one sp.mte reproduces.
foreach s in all bal {
    local cond = cond("`s'" == "bal", "if balanced == 1", "")
    foreach m in logit probit {
        quietly `m' d z1 z2 `cond'
        foreach v in z1 z2 _cons {
            post `post' ("`s'_`m'_default_`v'") (_b[`v']) ("")
        }
        quietly `m' d z1 z2 `cond', tolerance(1e-13) ltolerance(0) nrtolerance(1e-15)
        foreach v in z1 z2 _cons {
            post `post' ("`s'_`m'_tight_`v'") (_b[`v']) ("")
        }
    }
}

* each case: sample link degree
foreach spec in "all logit 1" "all logit 2" "all logit 3" ///
    "bal logit 1" "bal logit 2" "bal logit 3" ///
    "all probit 2" "bal probit 2" "all lpm 2" "bal lpm 2" {
    tokenize `spec'
    local cond = cond("`1'" == "bal", "if balanced == 1", "")
    local stub "`1'_`2'_k`3'"
    * trimsupport(0): no trimming of the common support.
    * vce(robust): heteroskedasticity-robust, propensity score as given.
    quietly mtefe y (d = z1 z2) `cond', separate polynomial(`3') link(`2') ///
        trimsupport(0) vce(robust)
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    post `post' ("`stub'_N") (e(N)) ("")
    post `post' ("`stub'_iv") (e(iv)) ("")
    local j 0
    foreach nm of local names {
        local ++j
        local nm = subinstr("`nm'", ":", "__", 1)
        post `post' ("`stub'_b_`nm'") (b[1, `j']) ("")
        post `post' ("`stub'_se_`nm'") (sqrt(V[`j', `j'])) ("")
    }
    matrix watt = e(weightsatt)
    matrix watut = e(weightsatut)
    matrix sup = e(support)
    forvalues i = 1/`=rowsof(sup)' {
        post `post' ("`stub'_support_`i'") (sup[`i', 1]) ("")
        post `post' ("`stub'_watt_`i'") (watt[`i', 1]) ("")
        post `post' ("`stub'_watut_`i'") (watut[`i', 1]) ("")
    }
}
postclose `post'
use "_mte_tmp", clear
format value %24.17g
export delimited using "mte_Stata.csv", replace
erase "_mte_tmp.dta"
