* Tables of the irr option: poisson, nbreg, xtnbreg (Stata 18, official).
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_b7_irr_Stata.do
* Reads b7_count_data.csv and b7_gee_data.csv; writes b7_irr_stata.csv,
* one line per coefficient with the rows of r(table).
version 18.0
clear all
set more off
tempname h
file open `h' using b7_irr_stata.csv, write replace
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
import delimited using b7_count_data.csv, clear case(preserve) asdouble
poisson y x1 x2, irr
wr `h' poisson
poisson y x1 x2, irr vce(robust) exposure(expo) level(90)
wr `h' poisson_robust_90
nbreg y x1 x2, irr
wr `h' nbreg
nbreg y x1 x2, irr dispersion(constant) vce(cluster id)
wr `h' nbreg_constant_cluster
import delimited using b7_gee_data.csv, clear case(preserve) asdouble
xtset id t
* The default nrtolerance stops 1.4e-4 (fe) and 6e-7 (re) short in the constant
local tight tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-13)
xtnbreg yn x1 x2, fe irr `tight'
wr `h' xtnbreg_fe
xtnbreg yn x1 x2, re irr `tight'
wr `h' xtnbreg_re
file close `h'
