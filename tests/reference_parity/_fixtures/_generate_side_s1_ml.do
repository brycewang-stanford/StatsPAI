* Second-side references in Stata for learning-based tools:
*   sp.rlassologit          rlassologit / lassologit (lassopack, SSC)
*   sp.rlassologit_effects  lassologit, rlasso and logit, composed
*   sp.dml_panel            xtreg residuals and ddml partial (ddml, SSC)
*   sp.cate_by_group        xtile, tabstat / mean
*   sp.predict_cate         regress and logit, composed S-, T- and X-learner
* Run from the repository root (see _side_s1_common.do).
run "tests/reference_parity/_fixtures/_side_s1_common.do"
foreach c in lassologit ddml {
    capture which `c'
    if _rc ssc install `=cond("`c'" == "lassologit", "lassopack", "`c'")'
}
jopen "$SIDE_FIX/side_s1_ml_Stata.json"
local tight "tolerance(1e-14) ltolerance(1e-14) nrtolerance(1e-14)"

* ---- rigorous logistic lasso -------------------------------------------------
* post = post-logit coefficients, pen = penalised ones; "own" is the command's
* own penalty rule, "hdm" the level sp (and R hdm) use, at lambda0 / 2
import delimited using "$SIDE_FIX/rlassologit_data.csv", clear asdouble case(preserve)
local n = _N
local p = 0
foreach v of varlist V* {
    local ++p
}
local lam = 1.1/2*sqrt(`n')*invnormal(1 - .1/log(`n')/(2*`p'))
local lt "tolopt(1e-13) quadprec maxiter(100000)"
capture program drop fullb
program fullb   // key: coefficients of all V*, then _cons
    args key
    tempname b
    matrix `b' = e(b)
    local out
    foreach v of varlist V* {
        local j = colnumb(`b', "`v'")
        local out `out' `=cond(missing(`j'), 0, `b'[1, `j'])'
    }
    jkey_ `key'
    file write jout_ "["
    foreach v of local out {
        jval_ `v'
        file write jout_ ","
    }
    jval_ `b'[1, colsof(`b')]
    file write jout_ "]"
end
quietly rlassologit y V*, postlogit `lt'
jnum rll_own_lambda e(lambda)
fullb rll_own_post
quietly rlassologit y V*, `lt'
fullb rll_own_pen
quietly lassologit y V*, lambda(`=`lam'/2') postlogit `lt'
fullb rll_hdm_post
quietly lassologit y V*, lambda(`=`lam'/2') `lt'
fullb rll_hdm_pen

* ---- effect of each target after double selection ----------------------------
import delimited using "$SIDE_FIX/hdm_rlassologit_effect_data.csv", clear asdouble
local n = _N
unab X : x*
foreach t in x1 x2 {
    local W : list X - t
    local p : word count `W'
    * y on target and controls
    local la1 = 1.1/2*sqrt(`n')*invnormal(1 - .05/max(`n', (`p' + 1)*log(`n')))
    quietly lassologit y `t' `W', lambda(`=`la1'/2') postlogit `lt'
    local s1 `e(selected)'
    di "`t' step 1: `s1'"
    quietly logit y `s1', `tight'
    quietly predict double xb, xb
    quietly gen double f = sqrt(exp(xb))/(1 + exp(xb))
    * target on controls, both weighted
    local wf
    foreach v of local W {
        quietly gen double f_`v' = `v'*f
        local wf `wf' f_`v'
    }
    quietly gen double tf = `t'*f
    local gam = 2*`p'*.05/max(`n', `p'*log(`n'))
    rlasso tf `wf', robust c(1.1) gamma(`gam') tolopt(1e-14)
    local s2 `e(selected)'
    di "`t' step 2: `s2'"
    quietly regress tf `s2'
    quietly predict double z, residuals
    quietly replace z = z/f
    local s2 : subinstr local s2 "f_" "", all
    local u : list s1 | s2
    local u : list u - t
    quietly logit y `t' `u', `tight'
    quietly predict double g3, pr
    quietly gen double a = (y - g3)^2*z^2
    quietly gen double b = g3*(1 - g3)*`t'*z
    quietly gen double c = g3*(1 - g3)*`t'^2
    foreach v in a b c {
        quietly summarize `v'
        local m`v' = r(mean)
    }
    scalar S2 = max(`ma'/`mb'^2, 1/`mc')
    jnum eff_`t'_b _b[`t']
    jnum eff_`t'_se sqrt(S2/`n')
    local ns : word count `u'
    jnum eff_`t'_nsel `ns'
    drop xb f f_* tf z g3 a b c
}

* ---- partially linear model on the within-transformed panel -------------------
foreach s in unit twoway {
    import delimited using "$SIDE_FIX/ml_causal_panel.csv", clear asdouble
    xtset unit time
    foreach v in y d x1 x2 x3 {
        if "`s'" == "unit" quietly xtreg `v', fe
        else quietly xtreg `v' i.time, fe
        quietly predict double w_`v', e
    }
    quietly replace fold = fold + 1
    ddml init partial, foldvar(fold)
    ddml E[Y|X]: regress w_y w_x1 w_x2 w_x3
    ddml E[D|X]: regress w_d w_x1 w_x2 w_x3
    quietly ddml crossfit
    quietly ddml estimate, cluster(unit)
    jnum ddml_`s'_b _b[w_d]
    jnum ddml_`s'_se _se[w_d]
}

* ---- group means of given effects ---------------------------------------------
import delimited using "$SIDE_FIX/cate_tools_data.csv", clear asdouble
quietly xtile q_cate = tau, nq(4)
quietly xtile q_x1 = x1, nq(5)
gen q_g = g
foreach v in q_cate q_x1 q_g {
    quietly levelsof `v', local(L)
    local G : word count `L'
    quietly tabstat tau, by(`v') statistics(mean semean n) save
    matrix T = J(`G', 3, .)
    forvalues i = 1/`G' {
        matrix S = r(Stat`i')
        forvalues k = 1/3 {
            matrix T[`i', `k'] = S[`k', 1]
        }
    }
    jmat cbg_`v' T
}

* ---- predictions at new rows --------------------------------------------------
import delimited using "$SIDE_FIX/metalearner_train.csv", clear asdouble
gen byte new = 0
tempfile tr
quietly save `tr'
import delimited using "$SIDE_FIX/metalearner_new.csv", clear asdouble
gen byte new = 1
gen long row = _n
append using `tr'
local Q c.(x1 x2 x3)##c.(x1 x2 x3)
quietly regress y d x1 x2 x3 if !new
gen double s = _b[d]
forvalues a = 0/1 {
    quietly regress y `Q' if !new & d == `a'
    quietly predict double mu`a', xb
}
gen double t = mu1 - mu0
gen double imp = cond(d == 1, y - mu0, mu1 - y) if !new
forvalues a = 0/1 {
    quietly regress imp x1 x2 x3 if !new & d == `a'
    quietly predict double tau`a', xb
}
quietly logit d x1 x2 x3 if !new, `tight'
quietly predict double e, pr
gen double x = e*tau0 + (1 - e)*tau1
keep if new
sort row
foreach v in s t x {
    jvar cate_`v' `v'
}
jclose
