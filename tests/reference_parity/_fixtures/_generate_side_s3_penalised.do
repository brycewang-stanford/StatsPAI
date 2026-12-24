* ---------------------------------------------------------------------------
* Stata side of the penalised regressions and subset selection (first compared
* with R glmnet, gamlr, MASS, leaps and pls).
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_penalised.do
*
* from the repository root. Needs lassopack (lasso2, cvlasso), ridgereg and
* vselect from SSC. Reads the committed glmnet_*.csv, shrinkage.csv and
* lasso_select_*.csv.
* ---------------------------------------------------------------------------
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
global tight tolopt(1e-15) tolzero(1e-12) maxiter(200000)
capture program drop rd
program define rd
    args file
    import delimited using "$SIDE_FIX/`file'.csv", clear asdouble case(preserve) varnames(1)
end
* a row of coefficients by name; official lasso keeps the selected ones only
capture program drop putnam
program define putnam
    args key m
    local names : colnames `m'
    forvalues j = 1/`=colsof(`m')' {
        put `key'.`: word `j' of `names'' `m'[1,`j']
    }
end
putopen side_s3_penalised_Stata.csv

* ----- glmnet: lasso2 in glmnet's parameterisation, and cvlasso -------------
foreach d in tall wide {
    rd glmnet_`d'
    unab x : X*
    foreach a in 1 .5 0 {
        local t = 10 * `a'
        lasso2 y `x', alpha(`a') lambda(1 .3 .05) lglmnet $tight
        putmat `d'.a`t' e(betas)
        * on a training fold cvlasso's penalty is that of glmnet times the share
        * of rows it holds: 5 equal folds, so times 5/4
        cvlasso y `x', alpha(`a') lambda(1.25 .375 .1875 .0625) lglmnet foldvar(foldid) $tight
        putmat `d'.cvm`t' e(mmspe)
        putmat `d'.cvsd`t' e(cvsd)
        put `d'.lopt`t' e(lopt)
        put `d'.lse`t' e(lse)
    }
}
* ----- glmnet: elasticnet, linear and logit, with an unpenalised column -----
capture program drop enet
program define enet
    args key model rhs a
    elasticnet `model' y `rhs', selection(none) alphas(`a') grid(5, ratio(.01)) tolerance(1e-14) stop(0)
    lassoknots, alllambdas
    matrix K = r(table)
    putmat `key'.knots K
    foreach i in 2 4 5 {
        lassoselect id = `i'
        putnam `key'.b`i' e(b)
    }
end
rd glmnet_tall
enet linear10 linear "X*" 1
enet linear5 linear "X*" .5
enet fixed5 linear "(X1) X2-X10" .5
rd glmnet_binomial
enet logit10 logit "X*" 1
enet logit5 logit "X*" .5
enet logitfixed5 logit "(X1) X2-X8" .5

* ----- lasso_select ---------------------------------------------------------
rd lasso_select_folds
save "`c(tmpdir)'/side_s3_folds.dta", replace
foreach d in tall wide {
    use "`c(tmpdir)'/side_s3_folds.dta", clear
    keep if design == "`d'"
    sort row
    keep row fold
    rename fold f0
    save "`c(tmpdir)'/side_s3_f.dta", replace
    rd `=cond("`d'" == "tall", "shrinkage", "lasso_select_wide")'
    unab x : `=cond("`d'" == "tall", "x*", "w*")'
    gen long row = _n
    merge 1:1 row using "`c(tmpdir)'/side_s3_f.dta", nogenerate assert(match)
    sort row
    lasso linear y `x', selection(bic, alllambdas gridminok) grid(100, ratio(.001)) tolerance(1e-14) stop(0)
    put sel.`d'.bic.lambda e(lambda_sel)
    putnam sel.`d'.bic.b e(b)
    lasso2 y `x', lcount(100) lminratio(.001) nodevcrit $tight
    putmat sel.`d'.lambdas e(lambdamat)
    putmat sel.`d'.ic e(IC)
    putmat sel.`d'.rss e(rss)
    putmat sel.`d'.s e(s)
    foreach c in aic bic aicc {
        put sel.`d'.l2`c' e(l`c')
    }
    matrix B = e(betas)
    foreach i in 10 40 70 {
        matrix b = B[`i', 1...]
        putmat sel.`d'.path`i' b
    }
    cvlasso y `x', lcount(100) lminratio(.001) foldvar(f0) $tight
    putmat sel.`d'.cvm e(mmspe)
    put sel.`d'.lopt e(lopt)
}

* ----- ridge ----------------------------------------------------------------
rd shrinkage
foreach l in 1 10 100 {
    lasso2 y x1-x8, alpha(0) lambda(`=2 * `l'') $tight
    putmat ridge.l2_`l' e(betaAll)
}
foreach k in .01 .1 .5 {
    ridgereg y x1-x8, model(orr) kr(`k')
    putmat ridge.kr`=100 * `k'' e(b)
}

* ----- shrinkage: lasso and ridge at given penalties, principal components --
foreach p in 5 50 200 {
    * sd with divisor n - 1 there, n here
    lasso2 y x1-x8, lambda(`=`p' * sqrt(120 / 119)') $tight
    putmat shr.lasso`p' e(betaAll)
    lasso2 y x1-x8, alpha(0) lambda(`=2 * `p' * 120 / 119') $tight
    putmat shr.ridge`p' e(betaAll)
    foreach f in 1 2 3 4 5 6 {
        * 100 training rows: the same scaling with their count
        lasso2 y x1-x8 if fold != `f', lambda(`=`p' * sqrt(100 / 99)') $tight
        matrix b = e(betaAll)
        capture drop h
        matrix score double h = b
        capture gen double e2l`p' = .
        replace e2l`p' = (y - h)^2 if fold == `f'
        lasso2 y x1-x8 if fold != `f', alpha(0) lambda(`=2 * `p' * 100 / 99') $tight
        matrix b = e(betaAll)
        drop h
        matrix score double h = b
        capture gen double e2r`p' = .
        replace e2r`p' = (y - h)^2 if fold == `f'
    }
    summarize e2l`p', meanonly
    put shr.cvlasso`p' r(mean)
    summarize e2r`p', meanonly
    put shr.cvridge`p' r(mean)
}
forvalues m = 1/8 {
    pca x1-x8, components(`m')
    matrix L = e(L)
    predict double pc*, score
    regress y pc*
    matrix b = e(b)
    matrix b = b[1, 1..`m']
    matrix g = b * L'
    putmat shr.pcr`m' g
    drop pc*
    capture drop e2
    gen double e2 = .
    foreach f in 1 2 3 4 5 6 {
        pca x1-x8 if fold != `f', components(`m')
        predict double pc*, score
        regress y pc* if fold != `f'
        predict double h`f'
        replace e2 = (y - h`f')^2 if fold == `f'
        drop pc* h`f'
    }
    summarize e2, meanonly
    put shr.cvpcr`m' r(mean)
}

* ----- best_subset ----------------------------------------------------------
capture program drop subset
program define subset
    args key
    matrix I = r(info)
    putmat best.`key'.info I
    forvalues k = 1/`=rowsof(I)' {
        foreach v in `r(best`k')' {
            put best.`key'.`k'.`v' 1
        }
    }
end
rd shrinkage
vselect y x1-x8, best
subset all
vselect y x2-x8, best fix(x1)
subset fix
rd glmnet_low
vselect y X*, best
subset low
file close fh
