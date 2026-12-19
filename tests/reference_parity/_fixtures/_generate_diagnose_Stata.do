* Reference values for tests/reference_parity/test_diagnose_parity.py
* (sp.diagnose against Stata's estat hettest, rhs iid and estat vif).
* Stata 18 MP, official commands only. Run from this folder:
*     stata-mp -b do _generate_diagnose_Stata.do
* Reads diagnose.csv; writes diagnose_Stata.csv (key, value at %24.17g).
clear all
set more off
set type double
import delimited using "diagnose.csv", clear case(preserve) asdouble
tempname post
postfile `post' str40 key double value using "_diagnose_tmp", replace
post `post' ("version_stata") (c(stata_version))
foreach spec in "x123: x1 x2 x3" "x13: x1 x3" "x32: x3 x2" {
    gettoken stub xs : spec, parse(":")
    local xs = subinstr("`xs'", ":", "", 1)
    quietly regress y `xs'
    post `post' ("`stub'_nobs") (e(N))
    * Koenker's N R^2 form on the regressors: lmtest::bptest's default
    quietly estat hettest, rhs iid
    post `post' ("`stub'_bp_statistic") (r(chi2))
    post `post' ("`stub'_bp_df") (r(df))
    post `post' ("`stub'_bp_pvalue") (r(p))
    quietly estat vif
    local i 0
    * estat vif lists the variables by decreasing VIF and names them
    forvalues j = 1/`: word count `xs'' {
        post `post' ("`stub'_vif_`r(name_`j')'") (r(vif_`j'))
    }
}
postclose `post'
use "_diagnose_tmp", clear
format value %24.17g
export delimited using "diagnose_Stata.csv", replace
erase "_diagnose_tmp.dta"
