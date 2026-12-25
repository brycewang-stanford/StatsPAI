* Stata side of test_option_values_cr2_fe_parity.py: vce(hc2 clustvar) of the
* regressions on fixed-effect dummies. Run after the R script.
* stata-mp -b do _generate_option_values_cr2_fe_Stata.do <folder of the fixtures>
version 18
clear all
set processors 2
local fx "`1'"
import delimited using "`fx'/option_values_cr2_fe.csv", clear asdouble case(preserve)
tempname fh
file open `fh' using "`fx'/option_values_cr2_fe_Stata.csv", write replace
file write `fh' "fe,cluster,weights,x,z" _n
foreach w in none w {
    local aw = cond("`w'" == "w", "[aw=w]", "")
    foreach g in i s t {
        quietly regress y x z i.i `aw', vce(hc2 `g')
        file write `fh' "i,`g',`w'," %21.16e (_se[x]) "," %21.16e (_se[z]) _n
        quietly regress y x z i.i i.t `aw', vce(hc2 `g')
        file write `fh' "i + t,`g',`w'," %21.16e (_se[x]) "," %21.16e (_se[z]) _n
        quietly regress y x z i.i c.w#i.i i.t `aw', vce(hc2 `g')
        file write `fh' "i + i#c.w + t,`g',`w'," %21.16e (_se[x]) "," %21.16e (_se[z]) _n
    }
}
file close `fh'
