* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_inference_dec20_parity.py
*
* Reads inference_dec20.csv (written by _generate_inference_dec20_data.py)
* and writes inference_dec20_Stata.txt: one "key value" line per number,
* %23.16e. Run from the repository root (Stata 18):
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_inference_dec20_Stata.do
*
* Official commands only. (SSC jb prints the Jarque-Bera statistic to four
* digits and stores nothing in r(), so it is not a usable reference.)
* ---------------------------------------------------------------------------
version 18
clear all
set more off
set type double

capture program drop emit
program emit
    args key value
    file write fh "`key' " %23.16e (`value') _n
end
capture file close fh
file open fh using "tests/reference_parity/_fixtures/inference_dec20_Stata.txt", write replace
file write fh "stata_version " %23.16e (c(stata_version)) _n

import delimited using "tests/reference_parity/_fixtures/inference_dec20.csv", clear asdouble

* ------------------------------------------------------------------ t tests
capture program drop emit_t
program emit_t
    args tag
    foreach s in t df_t p p_l p_u se {
        emit `tag'.`s' r(`s')
    }
end
ttest y == 1.5
emit_t tt.one
emit tt.one.mu r(mu_1)
ttest y, by(d)
emit_t tt.pooled
emit tt.pooled.mu0 r(mu_1)
emit tt.pooled.mu1 r(mu_2)
emit tt.pooled.sd0 r(sd_1)
emit tt.pooled.sd1 r(sd_2)
ttest y, by(d) unequal
emit_t tt.unequal
ttest y, by(d) unequal welch
emit_t tt.welch
ttest y == y2
emit_t tt.paired
ttest y, by(d) level(90)
scalar lb90 = r(mu_1) - r(mu_2) - invttail(r(df_t), 0.05) * r(se)
scalar ub90 = r(mu_1) - r(mu_2) + invttail(r(df_t), 0.05) * r(se)
emit tt.pooled90.lb lb90
emit tt.pooled90.ub ub90

* ------------------------------------------------- proportions, binomial
prtest b == 0.4
foreach s in z p p_l p_u se lb ub P {
    emit pr.one.`s' r(`s')
}
prtest b, by(d)
foreach s in z p p_l p_u se_diff se_diff0 lb_diff ub_diff P_diff {
    emit pr.two.`s' r(`s')
}
bitest b == 0.4
foreach s in p p_l p_u k_opp k N {
    emit bi.`s' r(`s')
}
bitest b == 0.55
emit bi55.p r(p)
emit bi55.k_opp r(k_opp)

* ---------------------------------------------------------------- variances
sdtest y, by(d)
foreach s in F df_1 df_2 p p_l p_u {
    emit sd.two.`s' r(`s')
}
sdtest y == 2
foreach s in chi2 df p p_l p_u {
    emit sd.one.`s' r(`s')
}
ztest y == 1, sd(2)
foreach s in z p p_l p_u se lb ub {
    emit z.one.`s' r(`s')
}
ztest y, by(d) sd1(2) sd2(3)
foreach s in z p p_l p_u se_diff lb_diff ub_diff {
    emit z.two.`s' r(`s')
}

* ---------------------------------------------------------------- intervals
ci means y
foreach s in mean se lb ub {
    emit ci.mean.`s' r(`s')
}
ci variances y
emit ci.var.lb r(lb)
emit ci.var.ub r(ub)
ci variances y, sd
emit ci.sd.lb r(lb)
emit ci.sd.ub r(ub)
foreach m in exact wald wilson agresti jeffreys {
    ci proportions b, `m'
    emit ci.`m'.lb r(lb)
    emit ci.`m'.ub r(ub)
}

* ---------------------------------------------------------------- normality
sktest y
foreach s in p_skew p_kurt chi2 p_chi2 {
    emit sk.`s' r(`s')
}
sktest y, noadjust
emit sk.noadj.chi2 r(chi2)
emit sk.noadj.p_chi2 r(p_chi2)
swilk y
foreach s in W V z p {
    emit sw.y.`s' r(`s')
}
swilk x
foreach s in W V z p {
    emit sw.x.`s' r(`s')
}

* -------------------------------------------------------------- correlation
pwcorr y x, sig
emit cor.rho r(rho)
matrix S = r(sig)
emit cor.p S[2,1]
pcorr y x w d
matrix P = r(p_corr)
emit cor.partial P[1,1]

* ------------------------------------------------------------- Fisher exact
tabulate d b, exact
emit fi.p r(p_exact)
emit fi.p1 r(p1_exact)
tabulate r3 c4 in 1/60, exact
emit fi.rxc.p r(p_exact)

* ------------------------------------------------- loneway (and sp.moulton)
loneway y g
foreach s in rho se lb ub sd_b sd_w rho_t N {
    emit lw.`s' r(`s')
}
loneway y g, level(90)
emit lw90.lb r(lb)
emit lw90.ub r(ub)
loneway x blk
emit lwneg.rho r(rho)
oneway y g
emit lw.F r(F)
emit lw.df_m r(df_m)
emit lw.df_r r(df_r)

* Moulton factor from Stata's own pieces: the conventional OLS standard
* errors, the ANOVA intraclass correlation (loneway) of the residual and of
* each regressor partialled out on the other, and the mean and variance
* (summarize's r(Var), divisor G - 1) of the group sizes.
regress y x w
emit mo.b_x _b[x]
emit mo.b_w _b[w]
emit mo.se_x _se[x]
emit mo.se_w _se[w]
emit mo.se_cons _se[_cons]
predict double e, resid
loneway e g
scalar rho_e = r(rho)
emit mo.rho_e rho_e
bysort g: gen double ng = _N
bysort g: gen byte first = _n == 1
summarize ng if first
scalar mbar = r(mean)
scalar vng = r(Var)
emit mo.mbar mbar
emit mo.vng vng
regress x w
predict double xr, resid
loneway xr g
emit mo.rho_x r(rho)
regress w x
predict double wr, resid
loneway wr g
emit mo.rho_w r(rho)

file close fh
