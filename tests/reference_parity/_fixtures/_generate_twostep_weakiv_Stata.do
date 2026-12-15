* Reference numbers for tests/reference_parity/test_twostep_weakiv_parity.py.
* Stata 18 MP, twostepweakiv 1.0.02 (03Jan2019, SSC).
* Run in this folder: stata-mp -b do _generate_twostep_weakiv_Stata.do
version 18
set processors 2
set seed 20261214
import delimited using twostep_weakiv.csv, clear asdouble

tempname out
file open `out' using twostep_weakiv_Stata.csv, write replace text
file write `out' "spec,stat,null1,null2,value" _n

capture program drop dump
program define dump
    args out spec two
    matrix T = e(citable)
    local cols : colnames T
    foreach c of local cols {
        if inlist("`c'", "null1", "null2") continue
        local j = colnumb(T, "`c'")
        forvalues r = 1/`=rowsof(T)' {
            file write `out' "`spec',`c'," %21.15g (T[`r', 1]) ","
            if "`two'" == "two" file write `out' %21.15g (T[`r', 2])
            file write `out' "," %21.15g (T[`r', `j']) _n
        }
    }
    file write `out' "`spec',gamma_hat,,," %21.15g (e(gamma_hat)) _n
    matrix b = e(wbeta)
    matrix V = e(var_wbeta)
    forvalues i = 1/`=colsof(b)' {
        file write `out' "`spec',b`i',,," %21.15g (b[1, `i']) _n
        file write `out' "`spec',v`i',,," %21.15g (V[`i', `i']) _n
    }
end

local one y w (x1 = z1 z2 z3)
local g gridpoints(5) gridmin(-1) gridmax(1)
twostepweakiv 2sls `one', `g'
dump `out' robust
twostepweakiv 2sls `one', `g' small
dump `out' robust_small
twostepweakiv 2sls `one', `g' cluster(cl)
dump `out' cluster
twostepweakiv 2sls `one', `g' cluster(cl) small
dump `out' cluster_small
twostepweakiv md2s `one', `g'
dump `out' md2s
twostepweakiv 2sls `one', gridpoints(71) gridmin(-3) gridmax(4)
dump `out' fine
twostepweakiv 2sls `one', gridpoints(71) gridmin(-3) gridmax(4) level(90) gammalevel(10)
dump `out' fine90
twostepweakiv 2sls y w (x1 = z1), `g'
dump `out' just
twostepweakiv 2sls y w (x1 x2 = z1 z2 z3 z4), gridpoints(3 3) gridmin(-.5 -1) ///
    gridmax(1.5 0) citestlist(ar k_2sls lc_2sls) project(_all)
dump `out' two two
file close `out'
