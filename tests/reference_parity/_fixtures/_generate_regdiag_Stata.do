* ---------------------------------------------------------------------------
* Stata reference for tests/reference_parity/test_regdiag_parity.py
*
* Requires: Stata 18 (official commands only).
* Run:      stata-mp -b do _generate_regdiag_Stata.do   (from this directory)
*
* The postestimation tests of `regress` that sp.estat runs: estat dwatson,
* hettest, imtest, ovtest, bgodfrey, durbinalt, archlm, vif, ic, linktest and
* `regress, beta`. Reads regdiag_data.csv (written by
* _generate_regdiag_data.py); writes regdiag_Stata.txt, one "key value" pair
* per line at 17 significant digits.
* ---------------------------------------------------------------------------
version 18
clear all
set type double
import delimited using "regdiag_data.csv", clear asdouble
tsset t

capture file close fh
file open fh using "regdiag_Stata.txt", write replace text
capture program drop put
program define put
    args key value
    file write fh "`key' " %25.17e (`value') _n
end
file write fh "stata_version `c(stata_version)'" _n
file write fh "born_date `c(born_date)'" _n

quietly regress y x1 x2 d

quietly estat dwatson
put dwatson.d r(dw)

foreach spec in "default|" "rhs|rhs" "iid|iid" "rhs_iid|rhs iid" "rhs_fstat|rhs fstat" "fstat|fstat" {
    tokenize "`spec'", parse("|")
    local name `1'
    local opts `3'
    quietly estat hettest, `opts'
    if strpos("`opts'", "fstat") {
        put hettest.`name'.stat r(F)
        put hettest.`name'.df_r r(df_r)
        put hettest.`name'.df r(df_m)
    }
    else {
        put hettest.`name'.stat r(chi2)
        put hettest.`name'.df r(df)
    }
    put hettest.`name'.p r(p)
}
quietly estat hettest x1 d
put hettest.x1_d.stat r(chi2)
put hettest.x1_d.df r(df)
put hettest.x1_d.p r(p)
quietly estat hettest x1, iid
put hettest.x1_iid.stat r(chi2)
put hettest.x1_iid.df r(df)
put hettest.x1_iid.p r(p)

quietly estat imtest
foreach part in h s k t {
    put imtest.chi2_`part' r(chi2_`part')
    put imtest.df_`part' r(df_`part')
}
quietly estat imtest, white
put white.chi2 r(chi2)
put white.df r(df)
put white.p r(p)

quietly estat ovtest
put ovtest.F r(F)
put ovtest.df r(df)
put ovtest.df_r r(df_r)
put ovtest.p r(p)
quietly estat ovtest, rhs
put ovtest_rhs.F r(F)
put ovtest_rhs.df r(df)
put ovtest_rhs.df_r r(df_r)
put ovtest_rhs.p r(p)

foreach L in 1 2 3 {
    quietly estat bgodfrey, lags(`L')
    matrix C = r(chi2)
    matrix P = r(p)
    put bgodfrey.`L'.chi2 C[1,1]
    put bgodfrey.`L'.p P[1,1]
    quietly estat bgodfrey, lags(`L') small
    matrix C = r(F)
    matrix P = r(p)
    put bgodfrey.`L'.F C[1,1]
    put bgodfrey.`L'.F_p P[1,1]
    quietly estat bgodfrey, lags(`L') nomiss0
    matrix C = r(chi2)
    matrix P = r(p)
    put bgodfrey.`L'.nomiss0_chi2 C[1,1]
    put bgodfrey.`L'.nomiss0_p P[1,1]
    quietly estat durbinalt, lags(`L')
    matrix C = r(chi2)
    matrix P = r(p)
    put durbinalt.`L'.chi2 C[1,1]
    put durbinalt.`L'.p P[1,1]
    quietly estat durbinalt, lags(`L') small
    matrix C = r(F)
    matrix P = r(p)
    put durbinalt.`L'.F C[1,1]
    put durbinalt.`L'.F_p P[1,1]
    quietly estat archlm, lags(`L')
    matrix C = r(arch)
    matrix P = r(p)
    put archlm.`L'.chi2 C[1,1]
    put archlm.`L'.p P[1,1]
}

quietly estat vif
forvalues i = 1/3 {
    local nm = r(name_`i')
    put vif.`nm' r(vif_`i')
}

quietly regress y x1 x2 d, beta
matrix B = e(beta)
foreach v in x1 x2 d {
    local j = colnumb(B, "`v'")
    put beta.`v' B[1,`j']
}

quietly regress y x1 x2 d
quietly estat ic
matrix S = r(S)
put ic.N S[1,1]
put ic.ll S[1,3]
put ic.df S[1,4]
put ic.AIC S[1,5]
put ic.BIC S[1,6]

* estat ovtest and estat imtest keep single-precision temporaries: the same
* statistics from explicit double-precision variables and `regress`, for the
* comparison at full precision
quietly regress y x1 x2 d
predict double yh
predict double e, resid
forvalues k = 2/4 {
    gen double yh`k' = yh^`k'
    gen double x1_`k' = x1^`k'
    gen double x2_`k' = x2^`k'
}
quietly regress y x1 x2 d yh2 yh3 yh4
quietly test yh2 yh3 yh4
put ovtest_byhand.F r(F)
put ovtest_byhand.p r(p)
quietly regress y x1 x2 d x1_2 x2_2 x1_3 x2_3 x1_4 x2_4
quietly test x1_2 x2_2 x1_3 x2_3 x1_4 x2_4
put ovtest_rhs_byhand.F r(F)
put ovtest_rhs_byhand.p r(p)
quietly summarize e
scalar s2 = r(Var)*(r(N) - 1)/r(N)
scalar nobs = r(N)
gen double t3 = e^3 - 3*s2*e
quietly regress t3 x1 x2 d
scalar rss3 = e(rss)
quietly summarize t3
put imtest_byhand.chi2_s nobs*(1-rss3/(r(Var)*(nobs-1)+nobs*r(mean)^2))
gen double t4 = e^4 - 6*s2*e^2 + 3*s2^2
quietly summarize t4
put imtest_byhand.chi2_k nobs*(nobs*r(mean)^2/(r(Var)*(nobs-1)+nobs*r(mean)^2))

quietly regress y x1 x2 d
* linktest leaves r(t), the t statistic of _hatsq, and r(df)
quietly linktest
put linktest.t r(t)
put linktest.df r(df)
put linktest.p 2*ttail(r(df),abs(r(t)))

file close fh
