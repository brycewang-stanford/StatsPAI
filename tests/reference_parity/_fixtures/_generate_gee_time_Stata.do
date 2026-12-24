* xtgee on panels with late entry and gaps (gee_time_data.csv), Stata 18 MP.
* Writes gee_time_Stata.csv: case, name, b, se. Rows "R_i_j" hold e(R).
* Run from tests/reference_parity/_fixtures:
*   stata-mp -b do _generate_gee_time_Stata.do
version 18
set more off
file open fh using gee_time_Stata.csv, write replace
file write fh "case,name,b,se" _n
program define put
    args case
    foreach v in x _cons {
        file write fh "`case',`v'," %21.0g (_b[`v']) "," %21.0g (_se[`v']) _n
    }
    file write fh "`case',N," %21.0g (e(N)) "," %21.0g (e(N_g)) _n
    matrix R = e(R)
    local k = rowsof(R)
    forvalues i = 2/`k' {
        forvalues j = 1/`=`i'-1' {
            file write fh "`case',R_`i'_`j'," %21.0g (R[`i', `j']) ",." _n
        }
    }
end
foreach s in late biennial holes {
    import delimited using gee_time_data.csv, clear asdouble
    keep if sample == "`s'"
    xtset id t
    local o nolog tol(1e-13) iterate(500)
    foreach v in robust conventional {
        xtgee y x, corr(unstructured) vce(`v') `o'
        put `s'_uns_`v'
        xtgee c x, family(poisson) corr(unstructured) vce(`v') `o'
        put `s'_uns_poisson_`v'
        xtgee y x, corr(ar 1) vce(`v') `o'
        put `s'_ar1_`v'
        xtgee y x, corr(ar 2) vce(`v') `o'
        put `s'_ar2_`v'
        xtgee y x, corr(ar 1) vce(`v') force `o'
        put `s'_ar1_force_`v'
        xtgee y x, corr(ar 2) vce(`v') force `o'
        put `s'_ar2_force_`v'
    }
}
file close fh
