* Contrast operators, cointegration trends, unobserved components, generalized
* SEM families, multilevel survival, negative binomial panels and smoothing
* kernels: options that no comparison had used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_gaps_st_Stata.do
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
global fx `fx'
tempname h
file open `h' using "`fx'/option_gaps_st_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'

* every free coefficient of the last fit, in the order of e(b)
capture program drop put
program define put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        if `V'[`k',`k'] == 0 & `b'[1,`k'] == 0 continue
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end
capture program drop fit
program define fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
end
* a matrix, one row per element
capture program drop putm
program define putm
    args key M
    tempname A
    matrix `A' = `M'
    forvalues i = 1/`=rowsof(`A')' {
        forvalues j = 1/`=colsof(`A')' {
            file write $H `"`key',"`i'_`j'","' %24.16g (`A'[`i',`j']) "," _n
        }
    }
end
capture program drop puts
program define puts
    args key v
    file write $H "`key',scalar," %24.16g (`v') "," _n
end

* ---------------------------------------------------------------- contrasts
import delimited using "`fx'/option_gaps_ldv.csv", clear asdouble
* cat = 2 predicts the outcome perfectly in the probit, which leaves two
* levels; the regression keeps three
foreach fit in t w {
if "`fit'" == "t" quietly probit bin i.cat##i.ivb x1 x2, tolerance(1e-12) ltolerance(1e-14)
if "`fit'" == "w" quietly regress yc i.cat##i.ivb x1 x2
foreach op in r ar a g gw h hw j jw p q {
    quietly margins `op'.cat
    matrix T = r(table)
    matrix T = T[1..2,1...]
    putm c`fit'_`op' T
    quietly margins `op'.cat@ivb
    matrix T = r(table)
    matrix T = T[1..2,1...]
    putm c`fit'w_`op' T
}
foreach pr in "r r" "a r" "h r" "g g" "r a" "p r" {
    gettoken a b : pr
    local b = strtrim("`b'")
    quietly margins `a'.cat#`b'.ivb
    matrix T = r(table)
    matrix T = T[1..2,1...]
    putm c`fit'i_`a'`b' T
}
}

* ---------------------------------------------------------------- smoothing kernels
foreach k in biweight cosine epanechnikov epan2 gaussian parzen rectangle triangle {
    preserve
    quietly kdensity x1, kernel(`k') bwidth(0.4) n(25) generate(gx gd) nograph
    quietly keep in 1/25
    mkmat gx gd, matrix(T)
    putm kd_`k' T
    restore
    preserve
    quietly lpoly yc x1, kernel(`k') bwidth(0.5) degree(1) n(15) generate(gx gm) se(gs) nograph
    quietly keep in 1/15
    mkmat gx gm gs, matrix(T)
    putm lp_`k' T
    restore
    quietly lpoly yc x1, kernel(`k') degree(1) n(15) nograph
    puts lb_`k' r(bwidth)
    capture noisily npregress kernel yc x1, kernel(`k') meanbwidth(0.5, copy) derivbwidth(0.7, copy) predict(pm pd, replace)
    if !_rc {
        preserve
        quietly keep in 1/20
        mkmat pm pd, matrix(T)
        putm np_`k' T
        restore
    }
}

* ---------------------------------------------------------------- cointegration, lag order
import delimited using "`fx'/option_gaps_st_ts.csv", clear asdouble
quietly tsset t
foreach tr in none rconstant constant rtrend trend {
    foreach l in 2 3 {
        quietly vecrank y1 y2 y3, lags(`l') trend(`tr') max
        matrix T = e(trace)
        putm vt_`tr'_`l' T
        matrix T = e(max)
        putm vm_`tr'_`l' T
    }
    foreach rk in 1 2 {
        capture noisily vec y1 y2 y3, lags(2) rank(`rk') trend(`tr')
        if _rc continue
        matrix T = e(beta)
        putm vb_`tr'_`rk' T
        matrix T = e(alpha)
        putm va_`tr'_`rk' T
        puts vl_`tr'_`rk' e(ll)
    }
}
quietly varsoc y1 y2, maxlag(4)
matrix T = r(stats)
putm vs_c T
quietly varsoc y1 y2, maxlag(4) noconstant
matrix T = r(stats)
putm vs_n T
quietly varsoc y1 y2, maxlag(4) exog(t)
matrix T = r(stats)
putm vs_ct T

* ---------------------------------------------------------------- unobserved components
foreach m in ntrend dconstant llevel dtrend lldtrend rwalk rwdrift lltrend strend rtrend {
    local y = cond(inlist("`m'", "ntrend", "dconstant", "dtrend"), "sta", "lev")
    fit uc_`m' ucm `y', model(`m') nrtolerance(1e-10)
    puts ul_`m' e(ll)
}
fit ux_llevel ucm lev z, model(llevel) nrtolerance(1e-10)
fit ux_rwdrift ucm lev z, model(rwdrift) nrtolerance(1e-10)

* ---------------------------------------------------------------- generalized SEM
import delimited using "`fx'/option_gaps_st_me.csv", clear asdouble
local o "intpoints(7) nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-12)"
fit gs_probit gsem (b1 <- x1 M1[g]), probit `o'
fit gs_cloglog gsem (b2 <- x1 M1[g]), cloglog `o'
fit gs_logit gsem (b2 <- x1 M1[g]), logit `o'
fit gs_poisson gsem (c1 <- x1 M1[g]), poisson `o'
fit gs_nbreg gsem (c2 <- x1 M1[g]), nbreg `o'
fit gs_nbreg1 gsem (c2 <- x1 M1[g]), family(nbinomial constant) `o'
fit gs_gamma gsem (ga <- x1 M1[g]), gamma `o'
fit gs_ologit gsem (o1 <- x1 M1[g]), ologit `o'
fit gs_oprobit gsem (o2 <- x1 M1[g]), oprobit `o'
fit gs_tobit gsem (to <- x1 M1[g], family(gaussian, lcensored(0) rcensored(1.8))), `o'
fit gs_mlogit gsem (m1 <- x1), mlogit `o'
fit gs_robust gsem (c1 <- x1 M1[g]), poisson vce(robust) `o'
fit gs_cluster gsem (c1 <- x1 M1[g]), poisson vce(cluster h) `o'
fit gs_mixed gsem (b1 <- x1 M1[g], probit) (c1 <- x2 M1[g], poisson) (o1 <- x1 M1[g], ologit), `o'

* ---------------------------------------------------------------- negative binomial panels, survival
quietly xtset g
fit xn_pa nbreg c2 x1 x2, tolerance(1e-12) ltolerance(1e-14)
fit xn_pacl nbreg c2 x1 x2, vce(cluster g) tolerance(1e-12) ltolerance(1e-14)
fit xn_re xtnbreg c2 x1 x2, re tolerance(1e-12) ltolerance(1e-14)
fit xn_fe xtnbreg c2 x1 x2, fe tolerance(1e-12) ltolerance(1e-14)
fit xt_to xttobit to x1 x2, ll(0) ul(1.8) intpoints(12) tolerance(1e-10) ltolerance(1e-12)
quietly stset ti, failure(d)
foreach m in exponential weibull lognormal loglogistic gamma {
    fit ms_`m' mestreg x1 x2 || g:, distribution(`m') nolog nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-13)
}
fit ms_wcl mestreg x1 x2 || g:, distribution(weibull) vce(cluster h) nolog nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-13)
fit ms_rob mestreg x1 x2 || g:, distribution(weibull) vce(robust) nolog nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-13)
fit ms_id mestreg x1 x2 || g: x1, distribution(weibull) covariance(identity) nolog nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-13)
foreach m in weibull lognormal loglogistic gompertz ggamma {
    local nohr = cond(inlist("`m'", "weibull", "gompertz"), "nohr", "")
    fit sr_`m' streg x1 x2, distribution(`m') `nohr' nolog tolerance(1e-10) ltolerance(1e-13)
    fit sc_`m' streg x1 x2, distribution(`m') `nohr' vce(cluster g) nolog tolerance(1e-10) ltolerance(1e-13)
}
fit sf_gam streg x1 x2, distribution(weibull) nohr frailty(gamma) shared(g) nolog nrtolerance(1e-12) tolerance(1e-11) ltolerance(1e-15)
fit sf_inv streg x1 x2, distribution(weibull) nohr frailty(invgaussian) shared(g) nolog nrtolerance(1e-12) tolerance(1e-11) ltolerance(1e-15)
file close `h'
