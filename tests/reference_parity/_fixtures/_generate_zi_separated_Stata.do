* References for tests/reference_parity/test_zi_separated_parity.py.  Stata 18.
* Reads zi_separated_data.csv (_generate_zi_separated_data.py); writes
* zi_separated_stata.csv with the columns case, vce, name, b, se.
*
* The likelihood of these fits rises for ever along some coefficients, and
* zip / zinb stop where their stopping rule says so. The limit is obtained by
* holding those coefficients, with constraints(), where the index of every
* separated row is at least 30 in absolute value: its probability is then
* within 1e-13 of zero or one, and the rest is an ordinary maximum that
* Stata's Newton-Raphson finds. The held coefficients are not written.
version 18
clear all
set more off
set type double
tempname h
file open `h' using zi_separated_stata.csv, write replace
file write `h' "case,vce,name,b,se" _n

program wr
    args h case vce
    tempname b V
    mat `b' = e(b)
    mat `V' = e(V)
    local nm : colfullnames `b'
    forvalues j = 1/`=colsof(`b')' {
        local a : word `j' of `nm'
        local v = `V'[`j',`j']
        if `v' > 0 & `v' < . {
            file write `h' "`case',`vce',`a'," %21.16g (`b'[1,`j']) "," %21.16g (sqrt(`v')) _n
        }
    }
    file write `h' "`case',`vce',ll," %21.16g (e(ll)) "," _n
end

import delimited using zi_separated_data.csv, clear asdouble
local o nolog tolerance(1e-12) ltolerance(1e-15) nrtolerance(1e-14) iterate(200)
quietly summarize w if y3 > 0
local lo = r(max)
quietly summarize w if y3 == 0
local hi = r(min)
local slope = 60/(`hi' - `lo')
constraint 1 [inflate]s = -40
constraint 2 [inflate]w = `slope'
constraint 3 [inflate]_cons = -`slope'*(`lo' + `hi')/2
constraint 4 [inflate]_cons = -40
constraint 5 [inflate]a = -90
constraint 6 [inflate]b = -45
constraint 7 [y6]g = -40

foreach v in oim robust "cluster id" {
    local t : word 1 of `v'
    zip y1 x s, inflate(x s) constraints(1) vce(`v') `o'
    wr `h' zip_group `t'
    zinb y2 x s, inflate(x s) constraints(1) vce(`v') `o'
    wr `h' zinb_group `t'
    zip y3 x, inflate(w) constraints(2 3) vce(`v') `o'
    wr `h' zip_complete `t'
    zip y4 x, inflate(_cons) constraints(4) vce(`v') `o'
    wr `h' zip_none `t'
    * the direction (constant, a, b) = (1, -2, -1): with b held, the constant
    * moves with it and constant + b is estimated
    zinb y5 x a b, inflate(x a b) constraints(5 6) vce(`v') `o'
    wr `h' zinb_pattern `t'
    zip y6 x g, inflate(x) constraints(7) vce(`v') `o'
    wr `h' zip_empty `t'
}
file close `h'
