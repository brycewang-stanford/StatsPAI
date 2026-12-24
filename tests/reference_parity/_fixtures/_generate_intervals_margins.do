* p-values and 95% / 90% limits of `margins', by the model it follows, for
* test_intervals_margins_parity.py. Stata 18.
* Data: b6_margins_data.csv, scope_post.csv, and ldv.csv, which
*   python ../../fixtures/ldv_margins/_data.py .
* writes into this folder (delete it afterwards).
* Run from this folder: stata-mp -q -b do _generate_intervals_margins.do
version 18
clear all
set processors 1
set linesize 255
do _intervals_dump.do
iv_open "intervals_margins_Stata.csv"

* im_run <spec> <margins options>: r(table) at 95 and at 90
capture program drop im_run
program define im_run
    gettoken spec 0 : 0
    tempname T U
    quietly margins `0' level(95)
    matrix `T' = r(table)
    quietly margins `0' level(90)
    matrix `U' = r(table)
    _iv_rows `spec' `T' `U'
end

import delimited using "ldv.csv", clear asdouble
replace g2 = g==2
replace g3 = g==3
quietly mlogit ym x1 x2 i.g, base(0)
im_run mlogit , dydx(*)
im_run mlogit_mem , dydx(*) atmeans
quietly ologit yo x1 x2 i.g
im_run ologit , dydx(*)
quietly oprobit yo x1 x2 i.g
im_run oprobit , dydx(*)
quietly tobit yt x1 x2 i.g, ll(0)
im_run tobit_xb , dydx(*)
im_run tobit_e , dydx(*) predict(e(0,.))
im_run tobit_ystar , dydx(*) predict(ystar(0,.))
im_run tobit_pr , dydx(*) predict(pr(0,.))
quietly tobit yt x1 x2 i.g, ll(0) vce(robust)
im_run tobit_robust_e , dydx(*) predict(e(0,.))
quietly heckman yh x1 x2 g2 g3, select(s = z x1)
im_run heckman_xb , dydx(*)
im_run heckman_ycond , dydx(*) predict(ycond)
quietly ivprobit yb x1 g2 g3 (xe = z)
im_run ivprobit , dydx(*)
quietly heckprobit ybh x1 x2 g2 g3, select(s = z x1)
im_run heckprobit , dydx(*)

import delimited using "b6_margins_data.csv", clear asdouble
quietly logit yb c.x##i.h i.g, vce(robust) nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
im_run logit_eydx , eydx(*)
quietly regress ypos c.x##i.h i.g, vce(robust)
im_run ols_eydx , eydx(h g)
im_run ols_eydx_at , eydx(x h g) at(x=30 h=1 g=3)
im_run ols_rb3 rb3.g,
svyset psu [pweight=pw], strata(st)
quietly svy: logit yb c.x##i.h i.g, nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
im_run svylogit , dydx(*)
quietly svy: poisson yc c.x##i.h i.g, nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
im_run svypois , dydx(*)

* after ivregress, small the coefficient table is t(G - 1), margins is normal
import delimited using "scope_post.csv", clear asdouble
quietly ivregress 2sls yiv x1 x2 i.g (xe = z1 z2), small vce(cluster cl)
im_run iv_at , at(x1 = (0 1 2))
im_run iv_at_r , at(x1 = (0 1 2)) contrast(atcontrast(r))
im_run iv_r r.g,
im_run iv_p p.g,
* the pairwise table is r(table_vs)
capture program drop im_pw
program define im_pw
    gettoken spec 0 : 0
    tempname T U
    quietly margins g, pwcompare(effects) level(95) `0'
    matrix `T' = r(table_vs)
    quietly margins g, pwcompare(effects) level(90) `0'
    matrix `U' = r(table_vs)
    _iv_rows `spec' `T' `U'
end
im_pw iv_pw
im_pw iv_pw_bonf mcompare(bonferroni)
file close IV
