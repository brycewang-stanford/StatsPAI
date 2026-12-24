* ---------------------------------------------------------------------------
* Stata side of sp.knn, sp.tree, sp.random_forest, sp.mccrary_test and
* sp.ordinal_gof (first compared with R class, rpart, randomForest, rdd and
* generalhoslem).
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_learners.do
*
* from the repository root. Needs crtrees, rforest and lddtest (SSC or Stata
* Journal) and ologitgof (Stata Journal st0491).
* ---------------------------------------------------------------------------
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen side_s3_learners_Stata.csv

* ----- knn: votes of the k nearest rows, no scaling and scaled ---------------
import delimited using "$SIDE_FIX/ml_R_data.csv", clear asdouble varnames(1)
encode g, generate(gg)
foreach v in a b c {
    egen double z`v' = std(`v')
}
foreach s in raw scaled {
    local x = cond("`s'" == "raw", "a b c", "za zb zc")
    foreach y in gg k {
        discrim knn `x', group(`y') k(7) priors(proportional) ties(nearest)
        predict double p*, pr
        predict double l*, loopr
        predict lc, looclass
        foreach v of varlist p1-p`=cond("`y'" == "gg", 3, 2)' {
            putvar knn.`s'.`y'.`v' `v'
        }
        foreach v of varlist l1-l`=cond("`y'" == "gg", 3, 2)' {
            putvar knn.`s'.`y'.`v' `v'
        }
        count if lc != `y'
        put knn.`s'.`y'.loo r(N)/_N
        drop p1-p2 l1-l2 lc
        capture drop p3 l3
    }
}

* ----- tree: the pruning sequence and the predictions of the largest tree ----
foreach m in 10 20 {
    crtrees y a b c, vcv(5) stop(`m') seed(1)
    matrix S = e(R_T_j)
    matrix S = S[1..., 1..2]
    putmat tree.y`m'.seq S
    crtrees y a b c, bootstraps(3) stop(`m') seed(1) rule(0) generate(p)
    putvar tree.y`m'.p p
    putmat tree.y`m'.tree e(tree)
    drop p*
}
foreach i in gini entropy {
    crtrees k a b c, class vcv(5) stop(20) seed(1) impurity(`i')
    matrix S = e(R_T_j)
    matrix S = S[1..., 1..2]
    putmat tree.k`i'.seq S
}

* ----- random_forest: one tree on all rows and variables ---------------------
* Eight cells of 25 rows, far apart. crtrees, stop(20) cannot split a cell of 25
* and a forest whose nodes split above 39 rows does not, so that both rules
* stop at the cells. Rows 201-300 are new points: predictions only.
clear
set seed 20261224
set obs 300
forvalues j = 1/3 {
    gen byte bit`j' = mod(floor((_n - 1) / 2^(`j' - 1)), 2)
    gen double x`j' = round(.55 * bit`j' + .45 * runiform(), .00001) if _n <= 200
    replace x`j' = round(runiform(), .00001) if _n > 200
}
gen double y = round(10 * bit1 + 5 * bit2 + 2 * bit3 + 1.5 * bit1 * bit3 + .3 * rnormal(), .00001) if _n <= 200
drop bit*
format x* y %9.0g
export delimited using "$SIDE_FIX/side_s3_forest_data.csv", replace datafmt
crtrees y x1 x2 x3 if _n <= 200, bootstraps(3) stop(20) seed(1) rule(0) generate(p)
putmat rf.one.tree e(tree)
* predictions at the new points: walk down the tree
matrix T = e(tree)
matrix C = e(coefficients)
gen double f = .
forvalues i = 1/300 {
    local node = 1
    while T[`node', 2] > 0 {
        local v = T[`node', 3]
        local node = T[`node', 2] + (x`v'[`i'] > T[`node', 4])
    }
    forvalues r = 1/`=rowsof(C)' {
        if C[`r', 1] == `node' quietly replace f = C[`r', 2] in `i'
    }
}
putvar rf.one.p f
import delimited using "$SIDE_FIX/ml_R_data.csv", clear asdouble varnames(1)
* out-of-bag errors of eight forests, one or two of three variables a split; the
* error of a regression is the mean absolute one (the help says RMSE)
forvalues s = 1/8 {
    foreach m in 1 2 {
        rforest y a b c, type(reg) iterations(1000) numvars(`m') variance(0) seed(`s')
        put rf.oob.reg`m'.`s' e(OOB_Error)
        rforest k a b c, type(class) iterations(1000) numvars(`m') seed(`s')
        put rf.oob.class`m'.`s' e(OOB_Error)
    }
}

* ----- mccrary_test ----------------------------------------------------------
* lddtest prints and returns its results, then stops with an error over a
* temporary variable of its own: hence capture
capture program drop dens
program define dens
    args key
    foreach s in theta se bandwidth binsize {
        put mc.`key'.`s' r(`s')
    }
end
import delimited using "$SIDE_FIX/rd_iv_density.csv", clear asdouble
capture noisily lddtest x, breakpoint(0) epsilon(1.5)
dens zero
import delimited using "$SIDE_FIX/rd_iv_density.csv", clear asdouble
capture noisily lddtest x, breakpoint(.5) epsilon(1.5) b(.05) h(.4)
dens fixed
import delimited using "$SIDE_FIX/rdsenate.csv", clear asdouble
capture noisily lddtest margin, breakpoint(0) epsilon(1.5)
dens senate

* ----- ordinal_gof -----------------------------------------------------------
import delimited using "$SIDE_FIX/b7_discrete.csv", clear asdouble
gen byte c3 = mod(g, 3)
capture program drop gof
program define gof
    args key
    foreach s in chi2_HL df_HL P_HL chi2_PR D2 df_PR P_chi2 P_D2 chi2_L df_L P_L {
        put gof.`key'.`s' r(`s')
    }
end
ologit o x1 x2 b, tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-13)
ologitgof b
gof b10
foreach g in 5 6 7 14 {
    ologitgof b, group(`g')
    gof b`g'
}
ologit o x1 x2 b i.c3, tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-13)
ologitgof b c3
gof c10
file close fh
