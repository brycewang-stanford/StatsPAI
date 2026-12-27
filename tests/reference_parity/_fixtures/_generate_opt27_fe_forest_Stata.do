* Weights that add up to zero (RATE) or are regression weights (calibration) need
* the option `sum' of did_imputation, which the R package does not have.
* Run in this folder: stata-mp -b do _generate_opt27_fe_forest_Stata.do
* Reads opt27_fe_forest.csv, writes opt27_fe_forest_Stata.csv.
version 18
clear all
set type double
import delimited opt27_fe_forest.csv, asdouble case(preserve)
gen double cohort_ = cond(cohort == 0, ., cohort)
gen double y_less = y - tau * d
* calibration: the two rows of (X'X)^-1 X'
quietly summarize tau if d == 1, meanonly
gen double w_mean = d / (r(N) * r(mean))
gen double dev = (tau - r(mean)) * d
gen double dev2 = dev^2
quietly summarize dev2 if d == 1, meanonly
gen double w_dev = dev / r(sum)
local members A B C D E F G H I J K L
tempname out
file open `out' using opt27_fe_forest_Stata.csv, write replace
file write `out' "weight,rule,controls,cluster,estimate,se" _n
capture program drop functional
program functional, rclass
    args w rule controls cluster
    local c = cond("`controls'" == "yes", "controls(x2 z)", "")
    foreach v in y y_less {
        preserve
        quietly did_imputation `v' unit time cohort_, wtr(`w') sum `c' ///
            cluster(`cluster') minn(0) tol(1e-12) maxit(10000)
        local b_`v' = _b[tau]
        local s_`v' = _se[tau]
        restore
    }
    return scalar b = `b_y'
    return scalar s = cond("`rule'" == "bjs", `s_y', `s_y_less')
end
foreach w in u_autoc u_qini w_mean w_dev {
    foreach rule in bjs forest {
        foreach controls in no yes {
            functional `w' `rule' `controls' unit
            file write `out' "`w',`rule',`controls',unit," %24.17e (r(b)) "," %24.17e (r(s)) _n
        }
    }
}
* Dyadic variance of the RATE, composed from the weights v and residuals e that
* did_imputation saves: squared sums of v e over the rows of each member, less
* the squared sums over the rows of each pair, which the first count twice.
foreach rule in bjs forest {
    preserve
    local v = cond("`rule'" == "bjs", "y", "y_less")
    quietly did_imputation `v' unit time cohort_, wtr(u_autoc) sum cluster(unit) ///
        minn(0) tol(1e-12) maxit(10000) saveweights saveresid(e)
    unab saved : __w*
    gen double s = `saved' * e_tau
    scalar total = 0
    foreach m of local members {
        quietly summarize s if a == "`m'" | b == "`m'"
        scalar total = total + r(sum)^2
    }
    egen double pair = total(s), by(unit)
    egen byte first = tag(unit)
    gen double pair2 = pair^2 * first
    quietly summarize pair2
    scalar total = total - r(sum)
    file write `out' "u_autoc,`rule',no,dyadic,," %24.17e (sqrt(total)) _n
    restore
}
file close `out'
