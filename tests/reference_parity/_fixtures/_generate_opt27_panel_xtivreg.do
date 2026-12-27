* Reference numbers for test_opt27_panel_xtivreg_Stata_parity.py: xtivreg with a
* regressor that repeats another one (c1), or repeats it within units (c2).
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_panel_xtivreg.do
version 18
clear all
set type double
local fx "tests/reference_parity/_fixtures"
import delimited "`fx'/panel_ec_data.csv", clear asdouble
gen double c1 = 1 - 3 * x1
gen double c2 = x1 + id
tempname h
file open `h' using "`fx'/opt27_panel_xtivreg_Stata.csv", write replace
file write `h' "sample,extra,method,term,b,se" _n
foreach s in balanced holes {
    if "`s'" == "holes" drop if holes == 1
    xtset id t
    foreach c in c1 c2 {
        foreach m in re "re ec2sls" "re nosa" fe be fd {
            * Stata refuses c2 with fe: "collinear with the panel variable"
            if "`c'" == "c2" & "`m'" == "fe" continue
            qui xtivreg y1 x1 x2 `c' (y2 = x3 x4 w), `m'
            matrix b = e(b)
            matrix V = e(V)
            local names : colfullnames b
            local j = 0
            foreach n of local names {
                local ++j
                file write `h' "`s',`c',`m',`n'," %21.16g (b[1,`j']) "," %21.16g (sqrt(V[`j',`j'])) _n
            }
            file write `h' "`s',`c',`m',sigma," %21.16g (e(sigma_e)) "," %21.16g (e(sigma_u)) _n
        }
    }
}
file close `h'
