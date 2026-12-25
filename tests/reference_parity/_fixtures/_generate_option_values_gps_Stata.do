* Stata side of test_option_values_gps_Stata_parity.py. Bia and Mattei's
* gpscore / doseresponse (st0150_4) and Stata's own normality tests.
* stata-mp -b do _generate_option_values_gps_Stata.do <folder of the fixtures>
version 18
clear all
set processors 2
local fx "`1'"
import delimited using "`fx'/gps_hirano_imbens_data.csv", clear asdouble case(preserve)
generate cut = cond(t <= 1.5, 1, cond(t <= 3, 2, 3))
generate byte count = round(3 * yb + x1 * x1)
tempfile d
save `d'
tempname fh
file open `fh' using "`fx'/option_values_gps_Stata.csv", write replace
file write `fh' "case,item,value" _n
matrix tp = (.5 \ 1 \ 2 \ 3 \ 5 \ 8)

* cubic in the score: doseresponse, whose curve is stored in single precision
foreach y in y yb {
    use `d', clear
    local cmd = cond("`y'" == "yb", "cmd(logit)", "")
    quietly doseresponse x1 x2 x3, outcome(`y') t(t) gpscore(r) predict(h) sigma(s) ///
        cutpoints(cut) index(p50) nq_gps(4) flag(0) dose_response(dr) tpoints(tp) ///
        delta(1) analysis(no) filename(gpsopt) t_transf(ln) ///
        reg_type_t(quadratic) reg_type_gps(cubic) `cmd'
    use gpsopt, clear
    forvalues i = 1/6 {
        file write `fh' "cubic_`y'," %9.0g (treatment_level[`i']) "," %24.16e (dr[`i']) _n
    }
    erase gpsopt.dta
}

* Poisson outcome model on the same score (not offered by doseresponse)
use `d', clear
quietly gpscore x1 x2 x3, t(t) gpscore(r) predict(h) sigma(s) cutpoints(cut) ///
    index(p50) nq_gps(4) t_transf(ln)
generate double lt = ln(t)
quietly regress lt x1 x2 x3
predict double m, xb
quietly generate double e = lt - m
quietly summarize e
scalar sg = sqrt(r(Var) * (r(N) - 1) / r(N))
quietly generate double score = normalden(lt, m, sg)
generate double t2 = t^2
generate double g2 = score^2
generate double tg = t * score
quietly poisson count t t2 score g2 tg, nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
foreach v in .5 1 2 3 5 8 {
    quietly generate double g = normalden(ln(`v'), m, sg)
    quietly generate double p = exp(_b[_cons] + _b[t] * `v' + _b[t2] * `v'^2 + ///
        _b[score] * g + _b[g2] * g^2 + _b[tg] * `v' * g)
    quietly summarize p
    file write `fh' "poisson,`v'," %24.16e (r(mean)) _n
    drop g p
}

* normality of the residuals
quietly generate double z = e / sg
quietly summarize z
quietly ksmirnov z = normal((z - r(mean)) / r(sd))
file write `fh' "ksmirnov,stat," %24.16e (r(D)) _n
quietly swilk z
file write `fh' "swilk,stat," %24.16e (r(W)) _n "swilk,p," %24.16e (r(p)) _n
quietly sktest z
file write `fh' "sktest,stat," %24.16e (r(chi2)) _n "sktest,p," %24.16e (r(p_chi2)) _n
file close `fh'
