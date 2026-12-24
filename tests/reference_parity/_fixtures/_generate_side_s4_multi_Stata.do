* Stata references for distributions, extreme values, portfolios, clustering,
* robust scatter, skew-t models and small panel tools (side_s4, family multi).
* Run from the repository root after _generate_side_s4_data.py.
* SSC: gammafit weibullfit betafit lognfit extreme lmoments efrontier gmvport
* ovport robmv moremata hillplot xtsur; Stata Journal st0207 (skew-t), put on
* the adopath with global ST0207.
version 18
clear all
set processors 1
set type double
set linesize 200
if "$ST0207" != "" adopath + "$ST0207"
quietly mata: mata mlib index
mata: mata set matastrict off
global FX "tests/reference_parity/_fixtures"
do "$FX/_side_s4_put.do"
global S4H s4h
file open $S4H using "$FX/side_s4_multi_Stata.csv", write replace text
file write $S4H "key,value" _n
global OPT "nolog tolerance(0) ltolerance(0) nrtolerance(1e-10)"

capture program drop putfit2
program define putfit2
    args key
    matrix s_b = e(b)
    matrix s_V = vecdiag(e(V))
    putm `key'.b s_b
    putm `key'.V s_V
end

* ---- random-effects SUR
* first in the file: xtsur.ado runs `mata: mata clear' while it loads
import delimited using $FX/panel_ec_data.csv, clear asdouble case(preserve)
generate one = 1
xtset id t
foreach o in onestep "tolerance(1e-10)" {
    local k = cond("`o'" == "onestep", "one", "multi")
    xtsur (y1 x1 x2 w one) (y2 x3 x4 one), `o'
    putfit2 xtsur.`k'
    matrix s_m = e(sigma_e)
    putm xtsur.`k'.se s_m
    matrix s_m = e(sigma_u)
    putm xtsur.`k'.su s_m
}
* unequal lengths. T7: the units with seven periods of the unbalanced panel;
* unb: that panel; rev: the same rows with the unit numbers reversed;
* less1, less2: the full panel without the last period of unit 1 or 2
foreach k in T7 unb rev less1 less2 {
    import delimited using $FX/panel_ec_data.csv, clear asdouble case(preserve)
    generate one = 1
    bysort id: egen T_i = total(keep)
    if "`k'" == "T7" keep if keep & T_i == 7
    if inlist("`k'", "unb", "rev") keep if keep
    if "`k'" == "rev" replace id = 41 - id
    if "`k'" == "less1" drop if id == 1 & t == 7
    if "`k'" == "less2" drop if id == 2 & t == 7
    xtset id t
    xtsur (y1 x1 x2 w one) (y2 x3 x4 one), tolerance(1e-10)
    putfit2 xtsur.`k'
    matrix s_m = e(sigma_e)
    putm xtsur.`k'.se s_m
    matrix s_m = e(sigma_u)
    putm xtsur.`k'.su s_m
}

* ---- distributions
import delimited using $FX/side_s4_multi.csv, clear asdouble case(preserve)
capture program drop putfit
program define putfit
    args key
    matrix s_b = e(b)
    matrix s_V = vecdiag(e(V))
    putm `key'.b s_b
    putm `key'.V s_V
    put `key'.ll e(ll)
end
gammafit gamma, alternative $OPT
putfit gamma
scalar s_a = e(alpha)
scalar s_r = e(beta)
ksmirnov gamma = gammap(s_a, s_r*gamma)
put gamma.ks r(D)
weibullfit weibull, $OPT
putfit weibull
betafit beta, $OPT
putfit beta
lognfit lognormal, $OPT
putfit lognormal
poisson poisson, irr $OPT
putfit poisson
nbreg negative_binomial, $OPT
putfit nb
mlexp (ln({r=0.3}) - {r}*exponential) if _n <= 200, $OPT
putfit exponential
mlexp (ln({p=0.3}) + geometric*ln(1-{p})) if _n <= 200, $OPT
putfit geometric
mlexp (ln(chi2den({df=4}, chi2))) if _n <= 200, $OPT
putfit chi2
mlexp (ln(logisticden({m=3}, {s=2}, logistic))) if _n <= 200, $OPT
putfit logistic
mlexp (ln(cauchyden({m=-1}, {s=2}, cauchy))) if _n <= 200, $OPT
putfit cauchy
mlexp (ln(normalden(logistic, {m=3}, {s=4}))) if _n <= 200, $OPT
putfit normal
mlexp (ln(tden({df=1}, (cauchy-{m=-1})/{s=2})/{s})) if _n <= 200, $OPT
putfit t

* ---- extreme values: annual maxima and the r largest values
forvalues r = 1/4 {
    if `r' == 3 continue
    unab v : top1-top`r'
    extreme gev `v', $OPT
    putfit gev`r'
}
lmoments top1
foreach s in l_1 l_2 l_3 l_4 t t_3 t_4 {
    put lmom.`s' r(`s')
}

* ---- robust location and scatter
robmv s rob1 rob2
matrix s_m = e(mu)
matrix s_C = e(Cov)
putm rob.s.mu s_m
putm rob.s.cov s_C
robmv mm rob1 rob2
matrix s_m = e(mu)
matrix s_C = e(Cov)
putm rob.mm.mu s_m
putm rob.mm.cov s_C
foreach o in "" "nosmall" "nosmall noreweight" {
    local k = cond("`o'"=="", "full", cond("`o'"=="nosmall", "nosmall", "raw"))
    robmv mcd rob1 rob2, nsub(.) `o'
    matrix s_m = e(mu)
    matrix s_C = e(Cov)
    putm rob.mcd_`k'.mu s_m
    putm rob.mcd_`k'.cov s_C
    put rob.mcd_`k'.logdet ln(e(MCD))
    if "`k'" != "raw" put rob.mcd_`k'.cdelta e(cdelta)
}

* ---- multivariate skew-t and skew-normal
mskewtreg sk1 sk2, postdp $OPT
putfit skt
mskewnreg sk1 sk2, postdp $OPT
putfit skn
* the density written out with Stata's own t and normal functions, the
* distribution function by adaptive quadrature
capture program drop dst
program define dst
    args key y1 y2 df
    matrix s_O = (1, .4 \ .4, 2)
    matrix s_z = (`y1' - .1, `y2' + .2)
    matrix s_Q = s_z*invsym(s_O)*s_z'
    scalar s_az = 1.5*(`y1' - .1) - .8*(`y2' + .2)/sqrt(2)
    scalar s_q = s_Q[1,1]
    if `df' == 0 {
        put `key' 2*exp(-s_q/2)/(2*_pi*sqrt(det(s_O)))*normal(s_az)
    }
    else {
        put `key' 2*exp(lngamma((`df'+2)/2)-lngamma(`df'/2))/(`df'*_pi*sqrt(det(s_O)))*(1+s_q/`df')^(-(`df'+2)/2)*t(`df'+2, s_az*sqrt((`df'+2)/(s_q+`df')))
    }
end
foreach df in 0 5 {
    dst skew.pdf`df'.1 0 0 `df'
    dst skew.pdf`df'.2 1 -2 `df'
    dst skew.pdf`df'.3 3 1 `df'
    dst skew.pdf`df'.4 -4 5 `df'
}
mata:
real scalar u_pdf(real scalar x)   // location .1, scale 1.3, slant 2, df 4
{
    real scalar z
    z = (x - .1)/1.3
    return(2/1.3*tden(4, z)*t(5, 2*z*sqrt(5/(4 + z^2))))
}
real scalar u_cdf(real scalar x)
{
    class Quadrature scalar q
    q = Quadrature()
    q.setEvaluator(&u_pdf())
    q.setLimits((., x))
    q.setAbstol(1e-15)
    q.setReltol(1e-13)
    return(q.integrate())
}
real scalar u_ppf(real scalar p)
{
    real scalar a, b, i
    a = -100 ; b = 100
    for (i = 1; i <= 80; i++) {
        if (u_cdf((a + b)/2) < p) a = (a + b)/2
        else b = (a + b)/2
    }
    return((a + b)/2)
}
real scalar b_in(real scalar y2, real scalar y1, real scalar df)
{
    real scalar q, az, z1, z2
    z1 = y1 - .1 ; z2 = y2 + .2
    q = (2*z1^2 - .8*z1*z2 + z2^2)/1.84
    az = 1.5*z1 - .8*z2/sqrt(2)
    if (df == 0) return(exp(-q/2)/(pi()*sqrt(1.84))*normal(az))
    return((1 + q/df)^(-(df + 2)/2)/(pi()*sqrt(1.84))*t(df + 2, az*sqrt((df + 2)/(q + df))))
}
real scalar b_out(real scalar y1, real scalar top, real scalar df)
{
    class Quadrature scalar q
    q = Quadrature()
    q.setEvaluator(&b_in())
    q.setLimits((., top))
    q.setArgument(1, y1)
    q.setArgument(2, df)
    q.setAbstol(1e-13)
    return(q.integrate())
}
real scalar b_cdf(real scalar y1, real scalar y2, real scalar df)
{
    class Quadrature scalar q
    q = Quadrature()
    q.setEvaluator(&b_out())
    q.setLimits((., y1))
    q.setArgument(1, y2)
    q.setArgument(2, df)
    q.setAbstol(1e-11)
    return(q.integrate())
}
for (i = 1; i <= 3; i++) {
    st_numscalar("s_p" + strofreal(i), u_pdf((-1, 0, 2)[i]))
    st_numscalar("s_c" + strofreal(i), u_cdf((-1, 0, 2)[i]))
    st_numscalar("s_q" + strofreal(i), u_ppf((.01, .5, .99)[i]))
}
Y = (0, 0 \ 1, -2 \ 3, 1 \ -4, 5)
for (i = 1; i <= 4; i++) {
    st_numscalar("s_b0" + strofreal(i), b_cdf(Y[i, 1], Y[i, 2], 0))
    st_numscalar("s_b5" + strofreal(i), b_cdf(Y[i, 1], Y[i, 2], 5))
}
end
forvalues i = 1/3 {
    put skew.u.pdf.`i' s_p`i'
    put skew.u.cdf.`i' s_c`i'
    put skew.u.ppf.`i' s_q`i'
}
forvalues i = 1/4 {
    put skew.cdf0.`i' s_b0`i'
    put skew.cdf5.`i' s_b5`i'
}

* ---- Hill estimator
import delimited using $FX/risk_tail_returns.csv, clear asdouble
generate double loss = -r
foreach k in 15 50 200 {
    hillplot loss if loss > 0, report(`k') nodraw
    put hill.lower.`k' r(alpha)
    hillplot r if r > 0, report(`k') nodraw
    put hill.upper.`k' r(alpha)
}

* ---- portfolios
import delimited using $FX/portfolio_returns.csv, clear asdouble case(preserve)
capture program drop putport
program define putport
    args key
    foreach m in weights mcr cr pcr {
        matrix s_m = r(`m')
        putm `key'.`m' s_m
    }
end
quietly gmvport A B C D E
matrix s_mean = r(exprets)
matrix s_cov = r(cov)
putm port.mean s_mean
putm port.cov s_cov
putport port.gmv_shorts
put port.gmv_shorts.sd r(sdport)
put port.gmv_shorts.ret r(retport)
quietly gmvport A B C D E, noshort
putport port.gmv
put port.gmv.sd r(sdport)
quietly gmvport A B C D E, minweight(.1) maxweight(.35)
putport port.gmv_box
quietly ovport A B C D E, rfrate(.0001)
putport port.tan_shorts
put port.tan_shorts.sharpe r(sharper)
quietly ovport A B C D E, rfrate(.0001) noshort nport(200)
putport port.tan
put port.tan.sharpe r(sharper)
quietly efrontier A B C D E, nport(11)
foreach m in sdefws sdefwos refws refwos wefws wefwos {
    matrix s_m = r(`m')
    putm port.`m' s_m
}

* ---- hierarchical clustering: heights and groups
import delimited using $FX/pc_regression_cluster.csv, clear asdouble case(preserve)
foreach c in "completelinkage L2" "singlelinkage L2" "averagelinkage L2" "waveragelinkage L2" "wardslinkage L2squared" "centroidlinkage L2squared" "medianlinkage L2squared" "averagelinkage L1" "completelinkage Linfinity" "singlelinkage L1" {
    gettoken m d : c
    local d = strtrim("`d'")
    capture drop c_* 
    cluster `m' a b c, measure(`d') name(c)
    mkmat c_hgt in 1/39, matrix(s_m)
    putm hc.`m'.`d'.h s_m
    foreach k in 4 7 {
        capture cluster generate c_g = groups(`k'), name(c)
        if _rc continue
        mkmat c_g, matrix(s_m)
        putm hc.`m'.`d'.cut`k' s_m
        drop c_g
    }
    cluster drop c
}

* ---- pseudo-observations
import delimited using $FX/pc_regression_pobs.csv, clear asdouble case(preserve)
foreach v in a b c {
    egen r_`v' = rank(`v')
    egen u_`v' = rank(`v'), unique
    egen t_`v' = rank(`v'), track
    egen f_`v' = rank(`v'), field
    foreach k in r t f {
        replace `k'_`v' = `k'_`v'/(_N + 1)
    }
    replace f_`v' = 1 - f_`v'
}
foreach k in r t f {
    mkmat `k'_a `k'_b `k'_c, matrix(s_m)
    putm pobs.`k' s_m
}

* ---- correlations within and between groups of units
import delimited using $FX/panel_het.csv, clear asdouble case(preserve)
encode region, generate(g)
forvalues i = 1/12 {
    quietly summarize g if id == `i'
    scalar s_g`i' = r(mean)
}
keep id t y
reshape wide y, i(t) j(id)
correlate y1-y12
matrix s_R = r(C)
matrix s_sum = J(3, 3, 0)
matrix s_n = J(3, 3, 0)
forvalues i = 1/12 {
    forvalues j = 1/12 {
        if `i' != `j' {
            matrix s_sum[s_g`i', s_g`j'] = s_sum[s_g`i', s_g`j'] + s_R[`i', `j']
            matrix s_n[s_g`i', s_g`j'] = s_n[s_g`i', s_g`j'] + 1
        }
    }
}
forvalues i = 1/3 {
    forvalues j = 1/3 {
        matrix s_sum[`i', `j'] = s_sum[`i', `j']/s_n[`i', `j']
    }
}
putm cortab s_sum

* ---- general FGLS: a T x T covariance is xtgls's cross-panel covariance
* with units and periods exchanged
import delimited using $FX/panel_ec_data.csv, clear asdouble case(preserve)
xtset id t
foreach v in y x1 x2 {
    generate d_`v' = D.`v'
}
generate one = 1
xtset t id
xtgls y x1 x2, panels(correlated)
putfit2 pggls.pooling
xtgls d_y d_x1 d_x2 if t > 1, panels(correlated)
putfit2 pggls.fd
* xtgls refuses panels(correlated) on unbalanced data and on the singular
* within covariance, so the same two steps are written out for those
foreach v in y x1 x2 {
    egen m_`v' = mean(`v'), by(id)
    generate w_`v' = `v' - m_`v'
}
sort id t
mata: mata set matastrict off
mata:
void gls2(string scalar yv, string scalar xv, string scalar touse)
{
    y = st_data(., yv, touse) ; X = st_data(., tokens(xv), touse)
    id = st_data(., "id", touse) ; t = st_data(., "t", touse)
    e = y - X*invsym(cross(X, X))*cross(X, y)
    E = J(40, 7, .)
    for (k = 1; k <= rows(y); k++) E[id[k], t[k]] = e[k]
    O = J(7, 7, .)   // each pair of periods over the units observed in both
    for (k = 1; k <= 7; k++) for (l = 1; l <= 7; l++) O[k, l] = mean(E[., k]:*E[., l])
    A = J(cols(X), cols(X), 0) ; c = J(cols(X), 1, 0)
    for (i = 1; i <= 40; i++) {
        r = selectindex(id :== i)
        if (rows(r) == 0) continue
        W = pinv(O[t[r], t[r]])
        A = A + X[r, .]'*W*X[r, .]
        c = c + X[r, .]'*W*y[r]
    }
    st_matrix("s_b", (invsym(A)*c)')
    st_matrix("s_V", diagonal(invsym(A))')
}
end
generate all = 1
mata: gls2("w_y", "w_x1 w_x2", "all")
putm pggls.within.b s_b
putm pggls.within.V s_V
mata: gls2("y", "x1 x2 one", "keep")
putm pggls.pooling_unb.b s_b
putm pggls.pooling_unb.V s_V

file close $S4H
