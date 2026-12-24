* ---------------------------------------------------------------------------
* Stata side of sp.svm and sp.simex (first compared with R e1071 and simex).
*
* svmachines (Stata Journal st0461) and simex (merror package of Hardin,
* Schmiediche and Carroll, www.stata.com/merror) are compiled plugins with
* no build for Apple silicon. The environment variable SIDE_PLUGINS names a
* folder that holds their ado-files and the Intel plugins, with a libsvm 3.25
* built for x86_64. From the repository root:
*
*   SIDE_PLUGINS=<folder> arch -x86_64 <Stata>/stata-mp -b do \
*       tests/reference_parity/_fixtures/_generate_side_s3_plugins.do
* ---------------------------------------------------------------------------
local src : env SIDE_PLUGINS
if "`src'" != "" adopath ++ "`src'"
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen side_s3_plugins_Stata.csv

* ----- svm: predictors as they are, and standardised as sp.svm(scale=True) ---
import delimited using "$SIDE_FIX/ml_R_data.csv", clear asdouble varnames(1)
encode g, generate(gg)
label values gg
foreach v in a b c y {
    egen double z`v' = std(`v')
}
foreach s in raw scaled {
    local x = cond("`s'" == "raw", "a b c", "za zb zc")
    local y = cond("`s'" == "raw", "y", "zy")
    foreach k in rbf linear poly sigmoid {
        local o kernel(`k') c(2) tolerance(1e-9) shrinking
        if "`k'" != "linear" local o `o' gamma(.4)
        if inlist("`k'", "poly", "sigmoid") local o `o' coef0(.1)
        svmachines `y' `x', type(svr) eps(.1) `o'
        put svm.`s'.`k'.reg.nsv e(N_SV)
        predict double f
        svmachines k `x', type(svc) `o'
        put svm.`s'.`k'.two.nsv e(N_SV)
        predict double s, scores
        forvalues i = 1/40 {
            put svm.`s'.`k'.reg.`i' f[`i']
            put svm.`s'.`k'.two.`i' s_0_1[`i']
        }
        drop f s*
        svmachines gg `x', type(svc) `o'
        put svm.`s'.`k'.three.nsv e(N_SV)
        predict double s, scores
        forvalues i = 1/40 {
            put svm.`s'.`k'.class.`i' s[`i']
            * classes in the order in which they appear in the data
            foreach p in 1_2 1_3 3_2 {
                put svm.`s'.`k'.three`p'.`i' s_`p'[`i']
            }
        }
        drop s*
    }
}

* ----- simex: known error variance, 20000 simulated samples ------------------
import delimited using "$SIDE_FIX/simex_det_data.csv", clear asdouble
matrix S = (.25)
foreach o in "gaussian y" "binomial d" "poisson cnt" {
    tokenize `o'
    foreach e in quadratic linear {
        simex (`2'=z) (tx: w), suuinit(S) srep(20000) seed(1) family(`1') ltolerance(1e-13) `=cond("`e'" == "linear", "linear", "")'
        matrix T = e(theta)
        putmat simex.`1'.`e' T
    }
}
file close fh
