* Commands whose first references were run on data stored as float, rerun in
* double precision (import delimited, asdouble; set type double):
*
*   did_imputation, project()        test_bjs_project_parity.py
*   did_multiplegt_stat, exact_match test_did_multiplegt_stat_parity.py
*   xtreg, fe on the castle panel    test_castle_stata_parity.py
*
* Stata 18 MP; did_imputation (2023-11-22), did_multiplegt_stat (2024-01-29)
* from SSC. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_did_double_Stata.do
version 18
clear all
set processors 1
set type double

file open fh using "tests/reference_parity/_fixtures/did_double_Stata.csv", write text replace
file write fh "block,spec,term,estimate,se,n1,n2" _n

* --- did_imputation, project() -----------------------------------------------
import delimited "tests/orig_parity/data/02_mpdta_original.csv", clear asdouble
gen Ei = first_treat
replace Ei = . if first_treat == 0
foreach tight in default tight {
    local o ""
    if "`tight'" == "tight" local o "tol(1e-13) maxit(100000)"
    quietly did_imputation lemp countyreal year Ei, project(lpop) `o'
    local names : colnames e(b)
    foreach t of local names {
        file write fh "project,`tight',`t'," %21.15e (_b[`t']) "," %21.15e (_se[`t']) ",," _n
    }
}

* --- did_multiplegt_stat -----------------------------------------------------
import delimited "tests/reference_parity/_fixtures/did_multiplegt_stat_panel.csv", clear asdouble
foreach s in all up down {
    local o ""
    if "`s'" != "all" local o "switchers(`s')"
    quietly did_multiplegt_stat y g t d, estimator(as was) placebo(1) ///
        exact_match graph_off `o'
    foreach m in AS WAS Placebo_1_AS Placebo_1_WAS {
        matrix M = e(`m')
        forvalues i = 1/`=rowsof(M)' {
            file write fh "`m',`s',`i'," %21.15e (M[`i',1]) "," %21.15e (M[`i',2]) ///
                "," (M[`i',5]) "," (M[`i',6]) _n
        }
    }
}

* --- castle doctrine: the paper's saturated specification --------------------
import delimited "src/statspai/datasets/data/castle_2013.csv", clear asdouble
local q 0
foreach r in northeast midwest south west {
    local ++q
    forvalues y = 2000/2010 {
        gen r`y'`q' = `r' * (year == `y')
    }
}
forvalues j = 1/51 {
    gen trend_`j' = (sid == `j') * (year - 1999)
}
xtset sid year
local x l_police unemployrt poverty l_income l_prisoner l_lagprisoner ///
    blackm_15_24 whitem_15_24 blackm_25_44 whitem_25_44 l_exp_subsidy l_exp_pubwelfare
local spec_unweighted "i.year post"
local spec_weighted "i.year post [aweight=popwt]"
local spec_controls "i.year `x' post [aweight=popwt]"
local spec_full "i.year r20001-r20104 `x' trend_1-trend_51 post [aweight=popwt]"
foreach s in unweighted weighted controls full {
    quietly xtreg l_homicide `spec_`s'', fe vce(cluster sid)
    file write fh "castle,`s',post," %21.15e (_b[post]) "," %21.15e (_se[post]) ",," _n
}
file close fh
