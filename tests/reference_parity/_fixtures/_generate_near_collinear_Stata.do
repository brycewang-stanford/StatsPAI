* regress on the designs of near_collinear.csv.
* Run: stata-mp -b do _generate_near_collinear_Stata.do   (from this folder)
version 18
clear all
import delimited using near_collinear.csv, asdouble case(preserve)
levelsof case, local(cases) clean
tempname f
file open `f' using near_collinear_Stata.json, write replace
file write `f' "{" _n
foreach k of local cases {
    quietly regress y x z w if case == "`k'"
    file write `f' `"  "`k'": {"'
    local sep ""
    foreach v in x z w _cons {
        * an omitted regressor has a zero coefficient and a zero standard error
        file write `f' `"`sep'"`v'": ["' (strtrim(string(_b[`v'], "%24.16e"))) ", " (strtrim(string(_se[`v'], "%24.16e"))) "]"
        local sep ", "
    }
    file write `f' "}," _n
}
file write `f' `"  "meta": {"version": "Stata `c(stata_version)'"}"' _n "}" _n
file close `f'
