* Reference numbers for tests/reference_parity/test_zero_weights_parity.py.
* Run from the repository root: stata-se -b do <this file>. Stata 18.
* twowayfeweights and ineqdeco come from SSC.
clear all
set more off
local fx "tests/reference_parity/_fixtures/zero_weights_"
capture file close out
file open out using "`fx'Stata.txt", write replace text
capture program drop put
program define put
    args name value
    file write out "`name' " %21.17g (`value') _n
end

import delimited "`fx'rows.csv", clear asdouble
quietly anova y c.x s [aw=w]
put anova_ss_x e(ss_1)
put anova_ss_s e(ss_2)
put anova_F_x e(F_1)
put anova_F_s e(F_2)
put anova_df_r e(df_r)
quietly ineqdeco ypos [aw=w]
put gini r(gini)
put ge1 r(ge1)
quietly teffects ipw (y) (d x x1) [pw=w], ate
put ipw_b _b[ATE:r1vs0.d]
put ipw_se _se[ATE:r1vs0.d]
put ipw_n e(N)

import delimited "`fx'regions.csv", clear asdouble
* the shift-share instrument: shocks 1, -2, 0.5, 3, -1, 2
gen b = s0 - 2*s1 + 0.5*s2 + 3*s3 - s4 + 2*s5
quietly ivregress 2sls y (x = b) [pw=w], small
put iv_b _b[x]
put iv_se _se[x]
put iv_n e(N)
put iv_df e(df_r)

import delimited "`fx'panel.csv", clear asdouble
quietly twowayfeweights y id t d, type(feTR) weight(w)
put twfe_beta e(beta)
put twfe_lb_se_te e(lb_se_te)
matrix M = e(M)
put twfe_n_positive M[1,1]
put twfe_sum_weights M[3,2]
file close out

* other bad weights, for the record: Stata 18 drops both kinds of row without a
* word on it (R lm refuses a negative weight, as sp does)
import delimited "`fx'rows.csv", clear asdouble
replace w = . if bad
regress y x [aw=w]
di "NOTE missing: N = " e(N)
replace w = -1 if bad
capture noisily regress y x [aw=w]
di "NOTE negative: rc = " _rc
exit, clear STATA
