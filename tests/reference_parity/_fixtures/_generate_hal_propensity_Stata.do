* The L1 logit on step functions of sp.HALClassifier(C=None), with lassopack.
*
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_hal_propensity_Stata.do
*
* Stata has no highly adaptive lasso. The columns x <= q are built here, at the
* knots of max_anchors_per_col = 12: every value of a covariate with 12 values or
* fewer, else eleven interpolated quantiles. cvlassologit then searches the first
* 45 penalties of glmnet's default path on the folds of the file, and lassologit
* fits at the one it chooses. nostd: columns as they are. lambdan: the penalty
* per row. noseqrule: with the sequential strong rule lassopack leaves out a
* column that belongs in the model at one penalty (3e-5 in the deviance).
version 18
clear all
import delimited hal_propensity_data.csv, clear asdouble
drop if missing(x1)
mata:
void knots(string scalar name)
{
    x = sort(st_data(., name), 1)
    q = uniqrows(x)
    if (rows(q) > 12) {
        h = (rows(x) - 1) :* (1::11) :/ 12 :+ 1
        q = x[floor(h)] + (h - floor(h)) :* (x[floor(h) :+ 1] - x[floor(h)])
    }
    st_local("values", invtokens(strofreal(q', "%21.17g")))
}
end
local k 0
foreach v in x1 x2 x3 x4 {
    mata: knots("`v'")
    foreach a of local values {
        local ++k
        qui gen double b`k' = `v' <= `a' + 1e-9
        qui summarize b`k', meanonly
        if r(min) == 1 drop b`k'
    }
}
mata:
X = st_data(., "b*"); d = st_data(., "d"); n = rows(d)
top = max(abs(X' * (d :- mean(d)))) / n
path = top :* 1e-4 :^ ((0..44) :/ 99)
st_local("path", invtokens(strofreal(path, "%21.17g")))
st_matrix("path", path)
end
tempname out
file open `out' using hal_propensity_Stata.csv, write replace
file write `out' "folds,name,index,value" _n
foreach f in given drawn {
    qui gen byte fold = `f' + 1
    qui cvlassologit d b*, lambda(`path') lambdan nostd foldvar(fold) ///
        lossmeasure(deviance) tolopt(1e-13) tolzero(1e-12) noseqrule
    matrix loss = e(mloss)
    local star = strofreal(e(lopt), "%21.17g")
    forvalues j = 1/45 {
        file write `out' "`f',deviance,`j'," %21.17g (loss[1, `j']) _n
        file write `out' "`f',lambda,`j'," %21.17g (path[1, `j']) _n
    }
    file write `out' "`f',lambda_star,1,`star'" _n
    qui lassologit d b*, lambda(`star') lambdan nostd tolopt(1e-13) tolzero(1e-12) noseqrule
    matrix b = e(b)
    qui matrix score double xb = b
    forvalues i = 1/`=_N' {
        file write `out' "`f',g,`i'," %21.17g (invlogit(xb[`i'])) _n
    }
    drop fold xb
}
file close `out'
