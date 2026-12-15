* Tables of mlogit, rrr and the estimates behind them (Stata 18, official).
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_b7_rrr_Stata.do
* Reads b7_discrete.csv; writes b7_rrr_stata.csv, one line per coefficient
* with the rows of r(table).
version 18.0
clear all
set more off
tempname h
file open `h' using b7_rrr_stata.csv, write replace
file write `h' "case,name,b,se,z,p,lo,hi" _n
capture program drop wr
program wr
    args h case
    tempname T
    matrix `T' = r(table)
    local names : colfullnames `T'
    local j 0
    foreach n of local names {
        local ++j
        file write `h' "`case',`n'"
        forvalues i = 1/6 {
            file write `h' "," %21.15g (`T'[`i',`j'])
        }
        file write `h' _n
    }
end
import delimited using b7_discrete.csv, clear case(preserve) asdouble
local tight tol(1e-12) ltol(1e-14) nrtol(1e-12)
mlogit y x1 x2 b, base(1) rrr `tight'
wr `h' oim
mlogit y x1 x2 b, base(1) rrr vce(robust) level(90) `tight'
wr `h' robust_90
mlogit y x1 x2 b, base(1) rrr vce(cluster g) `tight'
wr `h' cluster
constraint 1 [2]x1 = [3]x1
mlogit y x1 x2 b, base(1) rrr constraints(1) `tight'
wr `h' constrained
file close `h'
