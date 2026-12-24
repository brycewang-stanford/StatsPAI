* Stata numbers for super_learner, dml_model_averaging, rlasso_effects and
* rlassologit_effect (their other reference is R). Run from the repository root:
*   stata-mp -b do .../_generate_side_s2_ml_Stata.do <python> <site-packages>
* with a Python 3.11 that has scikit-learn (pystacked and the ddml stacking
* run in it). Packages (SSC): pystacked, ddml, lassopack, pdslasso.
* Writes side_s2_ml_Stata.csv.
version 18
args pyexe site
clear all
set processors 1
set linesize 255
python set exec `pyexe'
python set userpath `site'
local fx "tests/reference_parity/_fixtures"
do `fx'/_side_s2_put.do
global S2H "s2h"
file open s2h using "`fx'/side_s2_ml_Stata.csv", write replace text
file write s2h "key,value" _n

* ---- super_learner: pystacked, nnls1, supplied folds ---------------------
import delimited using "`fx'/super_learner_data.csv", clear asdouble
quietly pystacked y || m(ols) xvars(x1 x2 x3 x4) || m(ols) xvars(x1) ///
    || m(ols) xvars(c.(x1 x2 x3 x4)##c.(x1 x2 x3 x4)) ||, ///
    type(reg) foldvar(fold_reg) finalest(nnls1)
matrix W = e(weights)
putm sl.reg.w W
predict double yh
predict double z, basexb cvalid
quietly pystacked yb || m(logit) xvars(x1 x2 x3 x4) || m(logit) xvars(x1) ||, ///
    type(class) foldvar(fold_clf) finalest(nnls1)
matrix W = e(weights)
putm sl.clf.w W
predict double ph, pr
predict double q, basexb cvalid
forvalues i = 1/25 {
    put sl.reg.pred[`i'] yh[`i']
    put sl.clf.pred[`i'] ph[`i']
    forvalues j = 1/3 {
        put sl.reg.cv[`i';`j'] z`j'[`i']
        if `j' < 3 put sl.clf.cv[`i';`j'] q`j'[`i']
    }
}

* ---- dml_model_averaging: ddml partial, shortstack, supplied folds -------
import delimited using "`fx'/ml_causal_panel.csv", clear asdouble
generate f = fold + 1
forvalues j = 1/3 {
    generate double x`j'sq = x`j'^2
}
quietly ddml init partial, foldvar(f)
foreach v in y d {
    local eq = cond("`v'" == "y", "E[Y|X]", "E[D|X]")
    quietly ddml `eq': reg `v' x1 x2 x3
    quietly ddml `eq': reg `v' x1
    quietly ddml `eq': reg `v' x1 x2 x3 x1sq x2sq x3sq
}
quietly ddml crossfit, shortstack
quietly ddml estimate, robust
put ma.b _b[d]
put ma.se _se[d]
matrix W = e(D_d_ssw)
putm ma.wd W
* the stacked prediction is an exact combination of the three candidates
quietly regress Y_y_ss_1 Y1_reg_1 Y2_reg_1 Y3_reg_1, noconstant
matrix W = e(b)
putm ma.wy W
* our divisor: no constant and no degrees of freedom
generate double yr = y - Y_y_ss_1
generate double dr = d - D_d_ss_1
quietly regress yr dr, noconstant vce(robust)
put ma.b0 _b[dr]
put ma.se0 _se[dr] * sqrt((e(N) - 1) / e(N))

* ---- rlasso_effects: pdslasso, each target in turn -----------------------
import delimited using "`fx'/rlasso_fe_panel.csv", clear asdouble
xtset id year
unab all : x1-x30
foreach t in d x1 x2 x5 {
    local rest d `all'
    local rest : list rest - t
    quietly pdslasso y `t' (`rest'), fe robust
    foreach m in pds lasso plasso {
        matrix B = e(beta_`m')
        matrix V = e(V_`m')
        put fe.`t'.`m'.b B[1,1]
        put fe.`t'.`m'.V V[1,1]
    }
    quietly pdslasso y `t' (`rest'), fe cluster(id)
    foreach m in pds lasso plasso {
        matrix B = e(beta_`m')
        matrix V = e(V_`m')
        put fecl.`t'.`m'.b B[1,1]
        put fecl.`t'.`m'.V V[1,1]
    }
}

* ---- rlassologit_effect --------------------------------------------------
* the three steps with lassopack's selection commands; gamma() gives the
* second step the penalty level of hdm, 2.2 sqrt(n) invnormal(1 - .05 / n)
import delimited using "`fx'/hdm_rlassologit_effect_data.csv", clear asdouble
local n = _N
quietly rlassologit y d x1-x30
local s1 "`e(selected)'"
quietly logit y `s1', tolerance(1e-14) nrtolerance(1e-13)
predict double p1, pr
generate double f = sqrt(p1 * (1 - p1))
forvalues j = 1/30 {
    generate double xf`j' = x`j' * f
}
generate double df = d * f
local gamma = 2 * 30 * 0.05 / max(`n', 30 * ln(`n'))
quietly rlasso df xf1-xf30, robust gamma(`gamma') maxpsiiter(15)
put lg.lambda0 e(lambda0)
local s2 "`e(selected)'"
quietly regress df `s2'
predict double z, residuals
quietly replace z = z / f
local s2 : subinstr local s2 "xf" "x", all
local sel : list s1 | s2
local target d
local ctrl : list sel - target
put lg.nsel `: word count `ctrl''
quietly logit y d `ctrl', tolerance(1e-14) nrtolerance(1e-13)
put lg.b _b[d]
predict double p3, pr
generate double a = (y - p3)^2 * z^2
generate double b = p3 * (1 - p3) * d * z
generate double c = p3 * (1 - p3) * d^2
quietly summarize a, meanonly
local ma = r(mean)
quietly summarize b, meanonly
local s21 = `ma' / r(mean)^2
quietly summarize c, meanonly
put lg.se sqrt(max(`s21', 1 / r(mean)) / `n')
* the built-in command with its own plug-in penalties: a smaller control set
quietly dslogit y d, controls(x1-x30) coef
put lg.ds_b _b[d]
put lg.ds_k `e(k_controls_sel)'
quietly logit y d `e(controls_sel)', tolerance(1e-14) nrtolerance(1e-13)
put lg.ds_logit _b[d]
file close s2h
