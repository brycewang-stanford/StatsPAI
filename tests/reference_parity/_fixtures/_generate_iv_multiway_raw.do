* Two-way clustered variances of ivreghdfe and ivreg2 with a negative
* eigenvalue (Stata 18, both from SSC). Neither command repairs them: e(V) has
* negative variances, shown as missing standard errors. Reference numbers of
* tests/reference_parity/test_iv_multiway_raw_stata_parity.py
version 18
clear all
import delimited using multiway_translation_data.csv, clear asdouble
gen double iv = x + mod(id * 7 + t * 3, 11) / 5
gen double iv2 = z * x + mod(id * 3 + t, 7)
cap program drop putrow
program putrow
    gettoken lab 0 : 0
    mat b = e(b)
    mat V = e(V)
    foreach v in x z {
        local j = colnumb(b, "`v'")
        file write f "`lab',`v'," (strtrim(string(b[1,`j'], "%21.17g"))) ///
            "," (strtrim(string(V[`j',`j'], "%21.17g"))) _n
    }
end
file open f using iv_multiway_raw_Stata.csv, write replace
file write f "case,term,b,variance" _n
foreach c in "id t" "region t" "mover t" "region mover" {
    local k = subinstr("`c'", " ", "_", .)
    ivreghdfe y z (x = iv), absorb(region) cluster(`c') keepsingletons
    putrow ivreghdfe:`k'
    ivreghdfe y z (x = iv iv2), absorb(region) cluster(`c') keepsingletons
    putrow ivreghdfe_over:`k'
    ivreg2 y z (x = iv), cluster(`c') small
    putrow ivreg2:`k'
}
file close f
