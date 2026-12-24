* Stata 18 reference for test_parts_m1_misc_parity.py.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_m1_misc.do
* Writes parts_m1_misc_Stata.csv (key,value).
version 18
set more off
set type double
local fix "tests/reference_parity/_fixtures"
global TIGHT "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
capture file close fh
file open fh using "`fix'/parts_m1_misc_Stata.csv", write replace text
file write fh "key,value" _n
capture program drop put
program define put
    gettoken key 0 : 0
    scalar v_ = `0'
    file write fh "`key'," %23.16e (v_) _n
end
capture program drop putb
program define putb
    args key
    matrix b_ = e(b)
    matrix V_ = e(V)
    local names : colfullnames b_
    local k = colsof(b_)
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        file write fh "`key'.b.`nm'," %23.16e (b_[1,`j']) _n
        file write fh "`key'.se.`nm'," %23.16e (sqrt(V_[`j',`j'])) _n
    }
end
import delimited "`fix'/parts_m1_misc.csv", clear asdouble

* --- Wald tests of homoskedasticity ---------------------------------------
hetprobit ybin x1 x2, het(x2) waldhet $TIGHT
put hetprobit1.chi2 e(chi2_c)
put hetprobit1.p e(p_c)
hetprobit ybin x1 x2, het(x1 x2) waldhet $TIGHT
put hetprobit2.chi2 e(chi2_c)
put hetprobit2.df e(df_m_c)
put hetprobit2.p e(p_c)
hetprobit ybin x1 x2, het(x1 x2) vce(robust) $TIGHT
put hetprobitr.chi2 e(chi2_c)
put hetprobitr.p e(p_c)
hetregress y x1 x2, het(x1 x2) mle waldhet $TIGHT
put hetregress.chi2 e(chi2_c)
put hetregress.p e(p_c)
hetregress y x1 x2, het(x1 x2) mle vce(robust) $TIGHT
put hetregressr.chi2 e(chi2_c)
put hetregressr.p e(p_c)

* --- rreg with rows dropped by the Cook's distance screen -----------------
rreg yout xout x2, genwt(w_)
putb rreg
put rreg.N e(N)
put rreg.rmse e(rmse)
count if missing(w_)
put rreg.dropped r(N)

* --- fractional polynomials of a variable that is not positive ------------
fp <xneg>, scale: regress yfp <xneg> x2
putb fp
put fp.shift e(fp_scale_a)
put fp.scale e(fp_scale_b)
matrix F = e(fp_compare)
forvalues r = 1/`=rowsof(F)' {
    put fp.dev`r' F[`r',2]
}
matrix P = e(fp_fp)
put fp.p1 P[1,1]
put fp.p2 P[1,2]


* --- a likelihood with its derivatives supplied ----------------------------
mlexp (ybin*({xb: x1 x2 _cons}) - ln(1 + exp({xb:}))), derivative(/xb = ybin - invlogit({xb:})) $TIGHT
putb mlexp
put mlexp.ll e(ll)

* --- quantile regression, default standard errors --------------------------
foreach q in 25 50 75 {
    qreg y x1 x2, quantile(`q') vce(iid)
    putb qreg`q'
}

* --- Shapiro-Wilk in small samples ------------------------------------------
foreach m in 4 5 7 10 11 12 20 {
    swilk y in 1/`m'
    put swilk`m'.W r(W)
    put swilk`m'.V r(V)
    put swilk`m'.z r(z)
    put swilk`m'.p r(p)
}

* --- kappa ------------------------------------------------------------------
kap rater_a rater_b, tab
put kap.kappa r(kappa)
put kap.z r(z)
put kap.se r(se)
kap rater_a rater_b, wgt(w)
put kapw.kappa r(kappa)
put kapw.z r(z)
kap rater_a rater_b, wgt(w2)
put kapw2.kappa r(kappa)
put kapw2.z r(z)

* --- random coefficients: best linear predictors of the units --------------
xtset id t
xtrc y x1 x2, betas
matrix BP = e(beta_ps)
matrix VP = e(V_ps)
putb xtrc


forvalues g = 1/20 {
    forvalues j = 1/3 {
        put xtrc.beta.`g'.`j' BP[`g',`j']
        put xtrc.var.`g'.`j' VP[`g',`=(`j'-1)*3+`j'']
    }
}

* --- threshold regression with absorbed unit effects: areg on every candidate
quietly {
    sort q
    local best = .
    local lo = floor(0.15*_N)
    forvalues i = `lo'/`=_N-`lo'' {
        scalar g_ = q[`i']
        if `i' < _N {
            if q[`=`i'+1'] == g_ continue
        }
        gen byte above_ = q > g_
        areg yth x1 x2 above_ c.x1#c.above_, absorb(id)
        if e(rss) < `best' {
            local best = e(rss)
            scalar q_ = g_
        }
        drop above_
    }
}
put threshold.q q_
put threshold.rss `best'
gen byte above_ = q > q_
areg yth x1 x2 above_ c.x1#c.above_, absorb(id)
putb threshold_ols
areg yth x1 x2 above_ c.x1#c.above_, absorb(id) vce(robust)
putb threshold_robust
drop above_
sort id t

* --- population attributable fraction, exposure estimated (punaf from SSC) --
preserve
clear
input y x n
1 1 40
0 1 60
1 0 20
0 0 80
end
expand n
glm y i.x, family(binomial) link(log) vce(robust) $TIGHT
punaf, atspec(x=0) eform vce(unconditional)
matrix C = r(cimat)
forvalues j = 1/`=colsof(C)' {
    put punaf.`j' C[1,`j']
}
restore

* --- LM test with negative within-group correlation ------------------------
xtreg yneg x1, re
xttest0
put xttest0.lm r(lm)
put xttest0.p r(p)

* --- rolling windows of a series with gaps ----------------------------------
preserve
keep if id == 1 | id == 2
gen tt = t + 15*(id - 1)
drop if inlist(tt, 8, 9, 20)
tsset tt
rolling _b _se n=e(N), window(8) saving("`c(tmpdir)'/roll_", replace double) nodots: regress y x1
use "`c(tmpdir)'/roll_", clear
local M = _N
forvalues r = 1/`M' {
    put roll.`r'.start start[`r']
    put roll.`r'.end end[`r']
    put roll.`r'.n _eq2_n[`r']
    put roll.`r'.b _b_x1[`r']
    put roll.`r'.se _se_x1[`r']
}
restore

* the same with a panel whose units start and stop at different periods
preserve
keep if id <= 3
drop if id == 2 & (t < 4 | inlist(t, 9, 10))
drop if id == 3 & t > 11
rolling _b _se n=e(N), window(7) stepsize(2) saving("`c(tmpdir)'/rollp_", replace double) nodots: regress y x1
use "`c(tmpdir)'/rollp_", clear
local M = _N
forvalues r = 1/`M' {
    put rollp.`r'.id id[`r']
    put rollp.`r'.start start[`r']
    put rollp.`r'.end end[`r']
    put rollp.`r'.n _eq2_n[`r']
    put rollp.`r'.b _b_x1[`r']
    put rollp.`r'.se _se_x1[`r']
}
restore

* recursive, and windows too thin for the regression
preserve
keep if id == 1
drop if inlist(t, 4, 5, 6, 7)
tsset t
rolling _b _se n=e(N), window(4) recursive saving("`c(tmpdir)'/rollr_", replace double) nodots: regress y x1
use "`c(tmpdir)'/rollr_", clear
list
local M = _N
forvalues r = 1/`M' {
    put rollr.`r'.start start[`r']
    put rollr.`r'.end end[`r']
    put rollr.`r'.n _eq2_n[`r']
    put rollr.`r'.b _b_x1[`r']
    put rollr.`r'.se _se_x1[`r']
}
restore
preserve
keep if id == 1
drop if inlist(t, 4, 5, 6, 7)
tsset t
rolling _b _se n=e(N), window(4) saving("`c(tmpdir)'/rollt_", replace double) nodots: regress y x1
use "`c(tmpdir)'/rollt_", clear
list
local M = _N
forvalues r = 1/`M' {
    put rollt.`r'.start start[`r']
    put rollt.`r'.end end[`r']
    put rollt.`r'.n _eq2_n[`r']
    put rollt.`r'.b _b_x1[`r']
    put rollt.`r'.se _se_x1[`r']
}
restore
file close fh
