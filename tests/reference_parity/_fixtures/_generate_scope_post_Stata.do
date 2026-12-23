* Stata reference for tests/reference_parity/test_scope_post_parity.py
*
* Requires: Stata 18; reghdfe (SSC) for the absorbed fits.
* Run:      stata-mp -b do _generate_scope_post_Stata.do   (from this directory)
*
* For each fit (estimator x vce x weights) every post-estimation command a user
* follows it with: test, lincom, nlcom, margins (slopes, atmeans, at(),
* unconditional), margins r.g, all with p-values and limits, and once each at
* the 90% level. One line per number set:
*   fit,command,term,b,se,stat,p,ll,ul,df
* (test: b = q, se blank, stat = F or chi2, df = denominator df, blank = chi2).
version 18
clear all
set type double
set maxiter 200
import delimited "scope_post.csv", clear asdouble
xtset uid t

capture file close fh
file open fh using "scope_post_Stata.csv", write replace text
file write fh "fit,command,term,b,se,stat,p,ll,ul,df" _n

capture program drop pp_w
program define pp_w
    * pp_w fit command term b se stat p ll ul df
    args fit cmd term b se stat p ll ul df
    file write fh "`fit',`cmd',`term'"
    foreach v in b se stat p ll ul df {
        if missing(``v'') file write fh ","
        else file write fh "," %24.16e (``v'')
    }
    file write fh _n
end

capture program drop pp_tab
program define pp_tab
    * every non-base column of r(table)
    args fit cmd
    tempname T
    matrix `T' = r(table)
    local cn : colfullnames `T'
    local j 0
    foreach c of local cn {
        local ++j
        if missing(`T'[2, `j']) | `T'[2, `j'] == 0 continue
        local s = `T'[3, `j']
        pp_w `fit' `cmd' "`c'" `T'[1,`j'] `T'[2,`j'] `T'[3,`j'] `T'[4,`j'] ///
            `T'[5,`j'] `T'[6,`j'] `T'[7,`j']
    }
end

capture program drop pp_test
program define pp_test
    args fit cmd
    if !missing(r(F)) pp_w `fit' `cmd' "" r(df) . r(F) r(p) . . r(df_r)
    else pp_w `fit' `cmd' "" r(df) . r(chi2) r(p) . . .
end

capture program drop pp_lin
program define pp_lin
    args fit cmd
    local s = cond(missing(r(t)), r(z), r(t))
    pp_w `fit' `cmd' "" r(estimate) r(se) `s' r(p) r(lb) r(ub) r(df)
end

capture program drop pp_hyp
program define pp_hyp
    * test / lincom / nlcom; last argument: second coefficient
    args fit x2
    test x1 = `x2'
    pp_test `fit' test_equal
    test x1 `x2'
    pp_test `fit' test_joint
    test x1 = 0.3
    pp_test `fit' test_value
    test (x1 = 0.3) (`x2' = -0.1)
    pp_test `fit' test_group
    test x1 = 2*`x2'
    pp_test `fit' test_lin
    lincom x1 - 2*`x2'
    pp_lin `fit' lincom
    lincom x1 - 2*`x2', level(90)
    pp_lin `fit' lincom90
    nlcom x1_x2: _b[x1] / _b[`x2']
    matrix b = r(b)
    matrix V = r(V)
    local se = sqrt(V[1,1])
    pp_w `fit' nlcom "" b[1,1] `se' b[1,1]/`se' 2*normal(-abs(b[1,1]/`se')) ///
        b[1,1]-invnormal(.975)*`se' b[1,1]+invnormal(.975)*`se' .
end

capture program drop pp_me
program define pp_me
    * margins after a model with factors (full = 1) or without; dfo is empty
    * or df(#): after ivregress, small, Stata's margins refers to N(0, 1) by
    * itself although test / lincom use t (kept as command dydx_default)
    args fit full dfo
    if "`dfo'" != "" {
        margins, dydx(*)
        pp_tab `fit' dydx_default
    }
    margins, dydx(*) `dfo'
    pp_tab `fit' dydx
    margins, dydx(*) level(90) `dfo'
    pp_tab `fit' dydx90
    margins, dydx(*) atmeans `dfo'
    pp_tab `fit' dydx_mem
    margins, dydx(x1) at(x2 = 1.5) `dfo'
    pp_tab `fit' dydx_at
    margins, eyex(x1 x2) `dfo'
    pp_tab `fit' eyex
    margins, eydx(x1 x2) `dfo'
    pp_tab `fit' eydx
    margins, dyex(x1 x2) `dfo'
    pp_tab `fit' dyex
    margins, eyex(x1 x2) atmeans `dfo'
    pp_tab `fit' eyex_mem
    if `full' {
        margins, eydx(g) `dfo'
        pp_tab `fit' eydx_g
        margins r.g, `dfo'
        pp_tab `fit' contrast_r
        margins ar.g, `dfo'
        pp_tab `fit' contrast_ar
        margins gw.g, `dfo'
        pp_tab `fit' contrast_gw
        margins r.g, level(90) `dfo'
        pp_tab `fit' contrast_r90
    }
end

capture program drop pp_unc
program define pp_unc
    args fit
    margins, dydx(*) vce(unconditional)
    pp_tab `fit' dydx_unc
end

capture program drop pp_mefe
program define pp_mefe
    * after an absorbed linear fit: the slopes, with Stata's own N(0, 1)
    * (dydx_default) and with the t(e(df_r)) that lincom uses
    args fit
    local df = e(df_r)
    margins, dydx(*)
    pp_tab `fit' dydx_default
    margins, dydx(*) df(`df')
    pp_tab `fit' dydx
    margins, dydx(*) df(`df') level(90)
    pp_tab `fit' dydx90
end

local plain x1 x2
local full c.x1##i.h x2 i.g

* ------------------------------------------------------------ OLS
foreach m in plain full {
    local isfull = "`m'" == "full"
    foreach spec in "ols||" "robust||vce(robust)" "hc2||vce(hc2)" ///
        "hc3||vce(hc3)" "cluster||vce(cluster cl)" "aw|[aw=w]|" ///
        "awrob|[aw=w]|vce(robust)" "pw|[pw=w]|" "pwcl|[pw=w]|vce(cluster cl)" ///
        "fw|[fw=fw]|" "fwrob|[fw=fw]|vce(robust)" ///
        "twoway||vce(cluster cl t)" "cr2||vce(hc2 cl)" {
        tokenize "`spec'", parse("|")
        local nm `1'
        if "`3'" == "|" {
            local wt
            local v `4'
        }
        else {
            local wt `3'
            local v `5'
        }
        regress yl ``m'' `wt', `v'
        pp_hyp reg_`nm'_`m' x2
        pp_me reg_`nm'_`m' `isfull'
        if inlist("`nm'", "robust", "cluster") pp_unc reg_`nm'_`m'
    }
    * ---------------------------------------------------- ML
    foreach est in logit probit poisson nbreg {
        local y = cond(inlist("`est'", "logit", "probit"), "yb", "yc")
        foreach spec in "oim||" "robust||vce(robust)" "cluster||vce(cluster cl)" ///
            "fw|[fw=fw]|" "pw|[pw=w]|" "pwcl|[pw=w]|vce(cluster cl)" {
            tokenize "`spec'", parse("|")
            local nm `1'
            if "`3'" == "|" {
                local wt
                local v `4'
            }
            else {
                local wt `3'
                local v `5'
            }
            `est' `y' ``m'' `wt', `v' tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-14)
            pp_hyp `est'_`nm'_`m' x2
            pp_me `est'_`nm'_`m' `isfull'
            if inlist("`nm'", "robust", "cluster") pp_unc `est'_`nm'_`m'
        }
    }
    * ---------------------------------------------------- 2SLS
    foreach sm in small large {
        local s = cond("`sm'" == "small", "small", "")
        foreach nm in ols robust cluster {
            local v = cond("`nm'"=="ols","", cond("`nm'"=="robust","vce(robust)","vce(cluster cl)"))
            ivregress 2sls yiv ``m'' (xe = z1 z2), `v' `s'
            pp_hyp iv_`nm'_`sm'_`m' xe
            local dfo
            if "`sm'" == "small" local dfo df(`e(df_r)')
            pp_me iv_`nm'_`sm'_`m' `isfull' "`dfo'"
        }
    }
}
poisson yc `full', exposure(expo) tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-14)
pp_hyp poisson_expo_full x2
pp_me poisson_expo_full 1
poisson yc `full', offset(expo) tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-14)
pp_hyp poisson_offset_full x2
pp_me poisson_offset_full 1
logit yb `full', offset(expo) tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-14)
pp_hyp binomial_offset_full x2
pp_me binomial_offset_full 1
* ---------------------------------------------------------------- FE
xtreg yl x1 x2, fe
pp_hyp xtfe_ols x2
pp_mefe xtfe_ols
xtreg yl x1 x2, fe vce(cluster uid)
pp_hyp xtfe_cluster x2
pp_mefe xtfe_cluster
foreach fe in one two {
    local ab = cond("`fe'" == "one", "uid", "uid t")
    foreach nm in ols robust cluster {
        local v = cond("`nm'"=="ols","", cond("`nm'"=="robust","vce(robust)","vce(cluster cl)"))
        reghdfe yl x1 x2, absorb(`ab') `v' tolerance(1e-12)
        pp_hyp hdfe_`nm'_`fe' x2
        pp_mefe hdfe_`nm'_`fe'
    }
}
file close fh
