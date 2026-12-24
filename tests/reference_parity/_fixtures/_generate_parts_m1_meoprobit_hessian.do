* Is the standard error meoprobit reports with intmethod(laplace) the curvature
* of the log likelihood it reports? Second differences of e(ll) itself.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_m1_meoprobit_hessian.do
version 18
set more off
set type double
local fix "tests/reference_parity/_fixtures"
import delimited "`fix'/glmm_multilevel_data.csv", clear asdouble
meoprobit yord x grp || cl:, intmethod(laplace) tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-11)
matrix b0 = e(b)
matrix V = e(V)
capture program drop llat
program define llat, rclass
    args b
    quietly meoprobit yord x grp || cl:, intmethod(laplace) from(`b') iterate(0)
    return scalar ll = e(ll)
end
llat b0
scalar f0 = r(ll)
local h = 0.004
capture file close fh
file open fh using "`fix'/parts_m1_meoprobit_hessian_Stata.csv", write replace text
file write fh "i,j,ll_pp,ll_pm,ll_mp,ll_mm,V,b" _n
file write fh "0,0," %23.16e (f0) ",,,,," _n
forvalues i = 1/6 {
    forvalues j = `i'/6 {
        foreach s in pp pm mp mm {
            local a = cond(substr("`s'",1,1)=="p", 1, -1)
            local c = cond(substr("`s'",2,1)=="p", 1, -1)
            matrix b1 = b0
            matrix b1[1,`i'] = b1[1,`i'] + `a'*`h'
            matrix b1[1,`j'] = b1[1,`j'] + `c'*`h'
            llat b1
            scalar f_`s' = r(ll)
        }
        file write fh "`i',`j'," %23.16e (f_pp) "," %23.16e (f_pm) "," %23.16e (f_mp) "," %23.16e (f_mm) "," %23.16e (V[`i',`j']) "," %23.16e (b0[1,`j']) _n
    }
}
file close fh
