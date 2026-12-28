* Reference numbers of tests/reference_parity/test_i3sls_parity.py.
* Stata 18 MP: reg3, ireg3 (iterated three-stage least squares).
* Run in this folder: stata-mp -b do _generate_i3sls_Stata.do
version 18
set processors 2
import delimited using i3sls_data.csv, clear asdouble
tempname out
file open `out' using i3sls_Stata.csv, write replace text
file write `out' "key,i,b,se" _n
local eqs (y1 y2 x1 x2) (y2 y1 y3 x2 w1) (y3 y1 x1 w2 w3)
capture program drop put
program define put
    args out key
    local k = colsof(e(b))
    forvalues i = 1/`k' {
        file write `out' "`key',`i'," %24.17g (el(e(b), 1, `i')) "," ///
            %24.17g (sqrt(el(e(V), `i', `i'))) _n
    }
    file write `out' "`key'_ic,1," %9.0g (e(ic)) ",." _n
end
constraint 1 [y1]x2 + [y2]x2 = 0
local plain
local dfk dfk
local small small
local con constraints(1)
foreach o in plain dfk small con {
    reg3 `eqs', exog(x1 x2 w1 w2 w3) ireg3 ``o'' tolerance(1e-13) iterate(500)
    put `out' `o'
}
* the default stopping rule, and the first iterations
reg3 `eqs', exog(x1 x2 w1 w2 w3) ireg3
put `out' default
foreach m in 0 1 2 3 {
    capture noisily reg3 `eqs', exog(x1 x2 w1 w2 w3) ireg3 tolerance(0) iterate(`m')
    if !_rc put `out' iter`m'
}
reg3 `eqs', exog(x1 x2 w1 w2 w3)
put `out' twostep
file close `out'
