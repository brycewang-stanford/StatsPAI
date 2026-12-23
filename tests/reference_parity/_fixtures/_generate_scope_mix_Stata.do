* Reference numbers for test_scope_multilevel_parity.py (Stata mixed / melogit).
* Run in a scratch folder that holds scope_mix_data.csv.
version 18
set processors 2
clear all
set type double
import delimited using scope_mix_data.csv, clear asdouble case(preserve)
tempname h
file open `h' using scope_mix_Stata.csv, write replace
file write `h' "case,name,b,se,p,lo,hi,df" _n
program define wr
    args h case
    matrix T = r(table)
    local cn : colfullnames T
    local j = 0
    foreach c of local cn {
        local ++j
        file write `h' "`case'," _char(34) "`c'" _char(34)
        foreach r in 1 2 4 5 6 7 {
            file write `h' "," %24.16g (T[`r',`j'])
        }
        file write `h' _n
    }
    file write `h' "`case',_ll," %24.16g (e(ll)) ",,,,," _n
end
local tight nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-10) iterate(100)
local ri "|| sch:"
local un "|| sch: x, cov(unstructured)"
local di "|| sch: x, cov(independent)"
local id "|| sch: x, cov(identity)"
local n3 "|| sch: || cls:"
local cr "|| _all: R.rater || sch:"
foreach s in ri un di id n3 cr {
    foreach m in reml ml {
        local c = cond(strpos("``s''", ","), "", ",")
        capture noisily mixed y x z ``s'' `c' `m' `tight'
        if _rc == 0 wr `h' mixed.`s'.`m'.oim
        if "`m'" == "ml" & "`s'" != "cr" {
            foreach v in robust "cluster reg" {
                local vn : word 1 of `v'
                capture noisily mixed y x z ``s'' `c' `m' vce(`v') `tight'
                if _rc == 0 wr `h' mixed.`s'.`m'.`vn'
            }
        }
        if "`m'" == "reml" {
            capture noisily mixed y x z ``s'' `c' `m' dfmethod(kroger) `tight'
            if _rc == 0 {
                mixed, small
                wr `h' mixed.`s'.reml.kroger
            }
        }
    }
}
mixed y x z || sch:, reml level(90) `tight'
wr `h' mixed90.ri.reml.oim
foreach s in ri un di {
    local c = cond(strpos("``s''", ","), "", ",")
    foreach q in 7 15 {
        foreach v in oim robust "cluster reg" {
            local vn : word 1 of `v'
            capture noisily melogit yb x z ``s'' `c' intpoints(`q') vce(`v') `tight'
            if _rc == 0 wr `h' melogit.`s'.q`q'.`vn'
        }
    }
    capture noisily melogit yb x z ``s'' `c' intmethod(laplace) `tight'
    if _rc == 0 wr `h' melogit.`s'.laplace.oim
    capture noisily melogit k x z ``s'' `c' binomial(m) intpoints(15) `tight'
    if _rc == 0 wr `h' melogitbin.`s'.q15.oim
}
file close `h'
