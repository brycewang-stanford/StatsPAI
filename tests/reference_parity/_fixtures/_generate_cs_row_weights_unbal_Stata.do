* Stata csdid with a time-varying [iw=] that is missing in 12% of the rows.
* Reference for sp.callaway_santanna(weights_period="earlier"). csdid and
* csdid_estat are used as a black box: only their outputs are read.
* Run from tests/reference_parity/_fixtures (csdid 1.81, csdid_estat 1.6, Stata 18):
*   stata-mp -q -b do _generate_cs_row_weights_unbal_Stata.do
version 18
set processors 2
set type double
import delimited using cs_row_weights_unbal.csv, clear asdouble
tempname H
file open `H' using cs_row_weights_unbal_Stata.csv, write replace
file write `H' "spec,block,name,b,se" _n
foreach spec in never notyet long2 {
    local opt = cond("`spec'" == "never", "", "`spec'")
    qui csdid y [iw=w], ivar(id) time(year) gvar(g) method(reg) `opt'
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    local k = 1
    foreach n of local names {
        if strpos("`n'", "wgt:") == 0 {
            file write `H' "`spec',attgt,`n'," %21.16g (b[1,`k']) "," ///
                %21.16g (sqrt(V[`k',`k'])) _n
        }
        local ++k
    }
    if "`spec'" == "long2" continue
    foreach a in simple group calendar event {
        qui estat `a'
        matrix T = r(table)
        local names : colnames T
        local k = 1
        foreach n of local names {
            file write `H' "`spec',`a',`n'," %21.16g (T[1,`k']) "," ///
                %21.16g (T[2,`k']) _n
            local ++k
        }
    }
}
file close `H'
