* Stata side of test_opt27_fixest_R_parity.py: weighted vce(hc2 clustvar),
* acreg and the score bootstrap of boottest on opt27_fixest.csv.
* stata-mp -b do _generate_opt27_fixest_menu_Stata.do <folder of the fixtures>
* Requires acreg 1.1.0 and boottest 4.5.3. Stata 18 MP.
version 18
clear all
set processors 2
set type double
local fx "`1'"
import delimited using "`fx'/opt27_fixest.csv", clear asdouble case(preserve)
global S4H fh
tempname fh
file open `fh' using "`fx'/opt27_fixest_menu_Stata.csv", write replace
global S4H `fh'
run "`fx'/_side_s4_put.do"
file write `fh' "key,value" _n
egen byte ok = rownonmiss(y x1 x2)
bysort firm: egen n = total(ok == 3)
foreach w in none w {
    local aw = cond("`w'" == "w", "[aw=w]", "")
    qui regress y x1 x2 `aw', vce(hc2 ind)
    put "cr2,`w',none,x1" _se[x1]
    put "cr2,`w',none,x2" _se[x2]
    qui regress y x1 x2 i.firm `aw' if n > 1, vce(hc2 ind)
    put "cr2,`w',firm,x1" _se[x1]
    put "cr2,`w',firm,x2" _se[x2]
    qui regress y x1 x2 i.year `aw', vce(hc2 ind)
    put "cr2,`w',year,x1" _se[x1]
    put "cr2,`w',year,x2" _se[x2]
}
preserve
keep if ok == 3
qui acreg y x1 x2, spatial latitude(lat) longitude(lon) dist(100)
put "conley,none,none,x1" _se[x1]
put "conley,none,none,x2" _se[x2]
restore
qui poisson c x1 x2, vce(cluster ind) tolerance(1e-12) ltolerance(1e-14)
foreach v in x1 x2 _cons {
    qui boottest `v', reps(9999) weighttype(rademacher) nograph noci
    put "poisson,rademacher,p,`v'" r(p)
    qui boottest `v', reps(99999) weighttype(webb) nograph noci seed(1)
    put "poisson,webb,p,`v'" r(p)
}
qui logit b x1 x2, vce(cluster ind) tolerance(1e-12) ltolerance(1e-14)
foreach v in x1 x2 _cons {
    qui boottest `v', reps(9999) weighttype(rademacher) nograph noci
    put "logit,rademacher,p,`v'" r(p)
    qui boottest `v', reps(99999) weighttype(webb) nograph noci seed(1)
    put "logit,webb,p,`v'" r(p)
}
qui xtset firm
qui xtreg y x1 x2 if n > 1, fe vce(cluster ind)
foreach v in x1 x2 {
    foreach h in 0 .1 .9 {
        qui boottest `v' = `h', reps(9999) weighttype(rademacher) nograph noci
        put "within,`h',p,`v'" r(p)
    }
}
file close `fh'
