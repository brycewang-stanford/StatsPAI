* Stata 18 reference numbers for likelihood-based time-series functions:
* arima (with regressors), etsauto (SSC), vec, sspace, and the joint normal
* distribution of a regression with random-walk coefficients in Mata.
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s4_tsmodels_Stata.do
version 18
set processors 1
clear all
set type double
set linesize 200
local fx "tests/reference_parity/_fixtures"
do "`fx'/_side_s4_put.do"
global S4H s4h
file open $S4H using "`fx'/side_s4_tsmodels_Stata.csv", write replace text
file write $S4H "key,value" _n

* -------------------------------------------------------- ARIMA, regressors
local tight "nolog tolerance(1e-9) ltolerance(1e-13) nrtolerance(1e-9) technique(nr) iterate(200)"
import delimited "`fx'/side_s4_arimax.csv", clear asdouble
tsset t
generate pulse = t == 90
generate x1 = cond(t == 1, ., L.x)
capture program drop postar
program define postar
    args key
    matrix b = e(b)
    matrix s = vecdiag(e(V))
    putm `key'.b b
    putm `key'.V s
    put `key'.ll e(ll)
end
arima y x pulse, ar(1) ma(1) `tight'
postar plain
arima y x x1, ar(1) `tight'
postar numer
* airline model with an additive outlier in 1957-04 (observation 100)
generate ao = t == 100
arima w ao if t <= 144, arima(0,1,1) sarima(0,1,1,12) noconstant `tight'
postar seas
* first-order denominator: profile likelihood over delta, z = w0 / (1 - d B) x
capture program drop zfit
program define zfit
    args d
    capture drop z
    quietly generate z = x
    quietly replace z = x + `d' * z[_n-1] if _n > 1
    quietly arima y z, ar(1) nolog tolerance(1e-9) ltolerance(1e-13) nrtolerance(1e-9) technique(nr)
end
* the log likelihood is concave in delta between .6 and .75
scalar s_d = .65
foreach h in .02 .01 .003 .001 .001 .001 {
    foreach j in -1 0 1 {
        local d = s_d + `j' * `h'
        zfit `d'
        scalar s_l`=`j'+1' = e(ll)
    }
    scalar s_d = s_d + `h' * (s_l0 - s_l2) / (2 * (s_l0 - 2 * s_l1 + s_l2))
}
local d = s_d
zfit `d'
put denom.delta `d'
postar denom

* ----------------------------------------------------- exponential smoothing
capture program drop etsrun
program define etsrun
    args key name opts
    import delimited "tests/reference_parity/_fixtures/forecasting_series.csv", clear asdouble
    quietly keep if series == "`name'"
    tsset t
    etsauto y, `opts' forecast(8) flevel(95) nomodels
    display "`e(method)'"
    put `key'.ll e(ll)
    put `key'.aicc e(aicc)
    put `key'.bic e(bic)
    put `key'.sigma2 e(sigma2)
    foreach q in alpha beta gamma phi {
        put `key'.`q' e(`q')
    }
    matrix A = e(initstate)
    putm `key'.init A
    matrix A = e(forecasts)
    putm `key'.fc A
end
etsrun level_ANN level "model(ANN) period(1)"
etsrun trend_AAN trend "model(AAN) damped(false) period(1)"
etsrun trend_MAN trend "model(MAN) damped(false) period(1)"
etsrun arma_AAdN arma "model(AAN) damped(true) period(1)"
etsrun quarterly_AAA quarterly "model(AAA) damped(false) period(4)"
etsrun quarterly_MNM quarterly "model(MNM) period(4)"
etsrun quarterly_MAM quarterly "model(MAM) damped(false) period(4)"
etsrun auto_level level "period(1)"
etsrun auto_quarterly quarterly "period(4)"

* ------------------------------------- restrictions on cointegrating vectors
* lags(3) in levels is lags=2 in differences
import delimited "`fx'/johansen_lrtest.csv", clear asdouble
describe, varlist
local v `r(varlist)'
display "`v'"
generate t = _n
tsset t
tokenize `v'
local vtight "tolerance(1e-10) ltolerance(1e-14) iterate(5000) nolog"
foreach tr in constant rconstant rtrend {
    vec `v', rank(2) lags(3) trend(`tr')
    scalar s_u = e(ll)
    put vec.`tr'.ll s_u
    vecrank `v', lags(3) trend(`tr')
    matrix A = e(trace)
    putm vec.`tr'.trace A
    constraint drop _all
    * every vector annihilates (1,1,1,0): the third coefficient is minus the
    * sum of the first two; each vector normalised on two coefficients
    local c 0
    forvalues e = 1/2 {
        constraint `++c' [_ce`e']`1' + [_ce`e']`2' + [_ce`e']`3' = 0
        constraint `++c' [_ce`e']``e'' = 1
        constraint `++c' [_ce`e']``=3-`e''' = 0
    }
    vec `v', rank(2) lags(3) trend(`tr') bconstraints(1/6) `vtight'
    put vec.`tr'.beta 2 * (s_u - e(ll))
    matrix B = e(beta)
    putm vec.`tr'.beta_B B
    put vec.`tr'.beta_chi2 e(chi2_res)
    put vec.`tr'.beta_df e(df_lr)
    put vec.`tr'.beta_p chi2tail(e(df_lr), e(chi2_res))
    * one vector known: (1, 0, -1, 0), the other normalised on two coefficients
    constraint drop _all
    constraint 1 [_ce1]`1' = 1
    constraint 2 [_ce1]`2' = 0
    constraint 3 [_ce1]`3' = -1
    constraint 4 [_ce1]`4' = 0
    constraint 5 [_ce2]`2' = 1
    constraint 6 [_ce2]`1' = 0
    local cc 1/6
    if "`tr'" == "rconstant" {
        constraint 7 [_ce1]_cons = 0
        local cc 1/7
    }
    if "`tr'" == "rtrend" {
        constraint 7 [_ce1]_trend = 0
        local cc 1/7
    }
    capture noisily vec `v', rank(2) lags(3) trend(`tr') bconstraints(`cc') `vtight'
    if !_rc put vec.`tr'.known 2 * (s_u - e(ll))
    * the fourth equation does not adjust
    constraint drop _all
    constraint 1 [D_`4']L._ce1 = 0
    constraint 2 [D_`4']L._ce2 = 0
    capture noisily vec `v', rank(2) lags(3) trend(`tr') aconstraints(1/2) `vtight'
    if !_rc put vec.`tr'.loading 2 * (s_u - e(ll))
}

* ------------------------------------------- state space at given parameters
import delimited "`fx'/statespace.csv", clear asdouble
generate t = _n
tsset t
capture program drop states
program define states     // key  state names : one-step, filtered, smoothed
    args key names
    foreach m in onestep filter smooth {
        capture drop s_* r_*
        local k : word count `names'
        predict s_*, states smethod(`m') rmse(r_*)
        forvalues j = 1/`k' {
            foreach i in 1 2 3 5 10 40 80 119 120 {
                if `i' <= _N {
                    put `key'.`m'.x`j'[`i'] s_`j'[`i']
                    put `key'.`m'.r`j'[`i'] r_`j'[`i']
                }
            }
        }
    }
end
* AR(2) plus noise: the parameters of statespace_spec.json, no iteration
constraint drop _all
constraint 1 [u1]L.u2 = -.3
constraint 2 [u2]L.u1 = 1
constraint 3 [ar2]u1 = 1
matrix b0 = (1.1, -.3, 1, 1, 2, .5, .4)
capture noisily sspace (u1 L.u1 L.u2, state noconstant) ///
    (u2 L.u1, state noconstant noerror) (ar2 u1), ///
    constraints(1/3) from(b0) iterate(0)
matrix b = e(b)
putm ar2.b b
put ar2.ll e(ll)
states ar2 "u1 u2"
* two observables with correlated errors. sspace refuses dates on which one
* of them is missing, so the model runs on two complete series.
rename (level ar2) (o1 o2)
constraint drop _all
constraint 1 [o1]v1 = 1
constraint 2 [o1]v2 = .5
constraint 3 [o2]v1 = .3
constraint 4 [o2]v2 = 1
matrix b0 = (.7, .2, -.1, .5, 1, .5, 1, .3, 1, -1, 1, .3, .6, .5, .2, .8)
capture noisily sspace (v1 L.v1 L.v2, state noconstant) ///
    (v2 L.v1 L.v2, state noconstant) (o1 v1 v2) (o2 v1 v2), ///
    constraints(1/4) covstate(unstructured) covobserved(unstructured) ///
    from(b0) iterate(0)
matrix list e(b)
matrix b = e(b)
putm biv.b b
put biv.ll e(ll)
states biv "v1 v2"
* random walk plus noise, diffuse start (De Jong's filter)
constraint drop _all
constraint 1 [w1]L.w1 = 1
constraint 2 [o1]w1 = 1
matrix b0 = (1, 1, .3, 1.2)
capture noisily sspace (w1 L.w1, state noconstant) (o1 w1, noconstant), ///
    constraints(1/2) from(b0) iterate(0)
matrix b = e(b)
putm rw.b b
put rw.ll e(ll)
states rw "w1"

* ------------------------------------------ state space, maximum likelihood
* one AR(1) factor behind three series
import delimited "`fx'/mts_varma_data.csv", clear asdouble
generate t = _n
tsset t
constraint drop _all
constraint 1 [y1]f = 1
sspace (f L.f, state noconstant) (y1 f) (y2 f) (y3 f), constraints(1) ///
    tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-10)
matrix list e(b)
matrix b = e(b)
matrix s = vecdiag(e(V))
putm ml.b b
putm ml.V s
put ml.ll e(ll)
put ml.aic -2 * e(ll) + 2 * 10

* ------------------ regression with random-walk coefficients, joint normal
* Var(y_s, y_t) = x_s' (C0 I + min(s, t) W) x_t + V 1(s = t): the filtered
* and smoothed coefficients are conditional means of a normal vector, no
* recursion involved
import delimited "`fx'/tvp_var.csv", clear asdouble
mata:
d = st_data(., "y1 y2 y3"); n = rows(d)
Y = d[|3,1 \ n,3|]
X = d[|2,1 \ n-1,3|], d[|1,1 \ n-2,3|], J(n-2,1,1)
T = rows(Y); k = cols(X); C0 = 4
V = (1, .9, .7)
fh = fopen("tvp.tmp", "w")
for (i=1; i<=3; i++) {
    W = J(1,k,0)
    for (j=1; j<=k; j++) W[j] = .002 * mod(i+j, 3)
    M = J(T,T,.)
    for (s=1; s<=T; s++) for (t=1; t<=T; t++) M[s,t] = min((s,t))
    S = C0 * X*X' + ((X :* W) * X') :* M + V[i] * I(T)
    S = (S + S') / 2
    y = Y[,i]
    ll = -.5 * (T*ln(2*pi()) + 2*sum(ln(diagonal(cholesky(S)))) + y'*invsym(S)*y)
    fput(fh, sprintf("tvp.ll[%g], %24.16e", i, ll))
    for (t=1; t<=T; t=t+15) {
        for (h=0; h<=1; h++) {
            m = h ? T : t
            C = J(k,m,.)       // Cov(b_t, y_1..y_m)
            for (s=1; s<=m; s++) C[,s] = (C0 :+ min((s,t)) * W') :* X[s,]'
            Si = invsym(S[|1,1 \ m,m|])
            b = C * Si * y[|1 \ m|]
            P = diag(C0 :+ t*W) - C * Si * C'
            for (j=1; j<=k; j++) {
                fput(fh, sprintf("tvp.b%g.%g[%g;%g], %24.16e", h, i, t, j, b[j]))
                fput(fh, sprintf("tvp.se%g.%g[%g;%g], %24.16e", h, i, t, j, sqrt(P[j,j])))
            }
        }
    }
}
fclose(fh)
end
file open t using tvp.tmp, read text
file read t line
while !r(eof) {
    file write $S4H "`line'" _n
    file read t line
}
file close t
erase tvp.tmp
file close $S4H
