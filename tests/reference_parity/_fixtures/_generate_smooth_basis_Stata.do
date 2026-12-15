* Stata 18: makespline bspline and orthpoly for sp.mkspline and sp.orthpoly.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_smooth_basis_Stata.do
* Reads smooth_basis_data.csv; writes smooth_basis_stata.csv, one line per
* number: case, name, row, value. Bases are kept for rows 1-10.
version 18.0
clear all
set more off
set processors 2
tempname h
file open `h' using smooth_basis_stata.csv, write replace
file write `h' "case,name,row,value" _n
capture program drop keepmat
program keepmat
    args h case M
    local r = rowsof(`M')
    local c = colsof(`M')
    forvalues i = 1/`r' {
        forvalues j = 1/`c' {
            file write `h' "`case',`j',`i'," %23.17g (`M'[`i',`j']) _n
        }
    }
end
import delimited using smooth_basis_data.csv, clear case(preserve) asdouble
local c1 "knotslist(2 6 12)"
local c2 "knotslist(2 6 12) order(1)"
local c3 "knotslist(2 6 12) order(2)"
local c4 "knots(3)"
* (uniformknots is not compared: Stata 18.0 stops with "if not found")
local c5 "knots(5) order(1)"
local c6 "knotslist(5) bsepsilon(.05)"
local c7 "knots(2) order(2)"
forvalues s = 1/7 {
    capture drop b_*
    makespline bspline x, `c`s'' basis(b)
    matrix K = r(knots)
    keepmat `h' knots`s' K
    mkmat b_* in 1/10, matrix(B)
    keepmat `h' basis`s' B
}
makespline bspline x, knotslist(2 6 12) basis(b) replace
regress y b_*
matrix R = r(table)
matrix R = R[1..2, 1...]
keepmat `h' reg R
* orthogonal polynomials
orthpoly x, generate(p1 p2 p3 p4) degree(4) poly(P)
keepmat `h' opP P
mkmat p1-p4 in 1/10, matrix(B)
keepmat `h' op B
orthpoly x [fw = w], generate(f1 f2 f3) degree(3) poly(P)
keepmat `h' opwP P
mkmat f1-f3 in 1/10, matrix(B)
keepmat `h' opw B
orthog x z y, generate(q1 q2 q3) matrix(R)
keepmat `h' ogR R
mkmat q1-q3 in 1/10, matrix(B)
keepmat `h' og B
file close `h'
