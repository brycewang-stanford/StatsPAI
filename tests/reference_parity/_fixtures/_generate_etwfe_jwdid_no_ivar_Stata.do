* jwdid without ivar() on mpdta: the design of sp.etwfe(panel=False).
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_etwfe_jwdid_no_ivar_Stata.do
version 18
clear all
import delimited "tests/r_parity/data/17_etwfe.csv", clear case(preserve) asdouble
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/etwfe_jwdid_no_ivar_Stata.csv", write replace text
file write `fh' "design,agg,j,b,se" _n
foreach design in ivar noivar {
    local iv = cond("`design'" == "ivar", "ivar(countyreal)", "")
    jwdid lemp, `iv' tvar(year) gvar(first_treat) cluster(countyreal)
    foreach agg in simple group calendar event {
        estat `agg'
        matrix B = r(b)
        matrix V = r(V)
        forvalues j = 1/`=colsof(B)' {
            file write `fh' "`design',`agg',`j'," %24.17e (B[1,`j']) "," %24.17e (sqrt(V[`j',`j'])) _n
        }
    }
}
file close `fh'
