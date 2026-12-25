* Count models: the distributions, inflation links, variance estimators and
* weights that no comparison had used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_counts_Stata.do
* Stata has a command for few of these models, so each likelihood is written
* here from the published probability function and maximised by Stata's ml,
* followed by Newton steps with accurate derivatives. Where the option belongs
* to an official command, that command runs.
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_counts_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'

program put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
    file write $H "`key',ll," %24.16g (e(ll)) "," _n
end
program fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
end

mata:
// log probability of the count y at mean exp(xb); a and b are the ancillary
// parameters as estimated
real colvector lpmf(string scalar dist, real colvector y, real colvector xb,
                    real colvector a, real colvector b)
{
    real colvector m, r, t, p, rho, k, w, p0, p1, p2, out
    real scalar j
    m = exp(xb)
    if (dist == "poisson") return(y:*xb - m - lnfactorial(y))
    if (dist == "nb2" | dist == "nb1" | dist == "nbp") {
        if (dist == "nb2") r = exp(-a)
        if (dist == "nb1") r = m:*exp(-a)
        if (dist == "nbp") r = exp(-b - (a :- 2):*xb)
        return(lngamma(y + r) - lngamma(r) - lnfactorial(y)
            + r:*ln(r:/(r + m)) + y:*ln(m:/(r + m)))
    }
    if (dist == "gpoisson") {
        t = m:*(1 :- tanh(a))
        return(ln(t) + (y :- 1):*ln(t + tanh(a):*y) - t - tanh(a):*y - lnfactorial(y))
    }
    if (dist == "famoye") {
        p = 1 :+ exp(a)
        t = exp(b)
        r = t + p:*y
        return(ln(t) - ln(r) + lngamma(r :+ 1) - lnfactorial(y) - lngamma(r - y :+ 1)
            + y:*ln(m:/(t + p:*m)) + (r - y):*ln((t + (p :- 1):*m):/(t + p:*m)))
    }
    if (dist == "waring") {
        rho = 2 :+ exp(a)
        k = exp(b)
        t = m:*(rho :- 1):/k
        return(lngamma(t + rho) + lngamma(k + rho) - lngamma(rho) + lngamma(t + y) - lngamma(t)
            + lngamma(k + y) - lngamma(k) - lngamma(t + k + rho + y) - lnfactorial(y))
    }
    // Poisson-inverse Gaussian: the second-order recursion
    w = 1 :+ 2*exp(a):*m
    p0 = exp(-2*m:/(1 :+ sqrt(w)))
    p1 = m:/sqrt(w):*p0
    out = ln((y :== 0):*p0 + (y :!= 0):*p1)
    for (j = 2; j <= max(y); j++) {
        p2 = 2*exp(a):*m:/w*(1 - 1.5/j):*p1 + m:^2:/(w*j*(j - 1)):*p0
        out = (y :== j):*ln(p2) + (y :!= j):*out
        p0 = p1
        p1 = p2
    }
    return(out)
}
// probability of a count of at most y (0 for a negative y)
real colvector cdf(string scalar dist, real colvector y, real colvector xb,
                   real colvector a, real colvector b)
{
    real colvector out
    real scalar j
    out = J(rows(y), 1, 0)
    for (j = 0; j <= max(y); j++)
        out = out + (y :>= j):*exp(lpmf(dist, J(rows(y), 1, j), xb, a, b))
    return(out)
}
// column of the equation, or zeros when the model has none
real colvector eqn(real matrix e, real scalar j)
{
    if (j <= cols(e)) return(e[., j])
    return(J(rows(e), 1, 0))
}
real scalar nanc(string scalar d)
    return(d == "poisson" ? 0 : (d == "nbp" | d == "famoye" | d == "waring" ? 2 : 1))
// one count: $D distribution, $M how it is observed
real colvector ll_one(real matrix e)
{
    string scalar D, M, L
    real colvector y, xb, lp, p, z
    real scalar W, d, ul
    D = st_global("D")
    M = st_global("M")
    y = st_data(., tokens(st_global("LHS"))[1])
    xb = eqn(e, 1)
    if (M == "plain") lp = lpmf(D, y, xb, eqn(e, 2), eqn(e, 3))
    if (M == "censored") {
        // counts of $UL or more are known to be that and no more
        ul = strtoreal(st_global("UL"))
        lp = lpmf(D, y, xb, eqn(e, 2), eqn(e, 3))
        p = 1 :- cdf(D, J(rows(y), 1, ul - 1), xb, eqn(e, 2), eqn(e, 3))
        lp = (y :>= ul):*ln(p) + (y :< ul):*lp
    }
    if (M == "inflated") {
        L = st_global("L")
        z = eqn(e, 2)
        if (L == "logit") p = invlogit(z)
        if (L == "probit") p = normal(z)
        if (L == "cloglog") p = 1 :- exp(-exp(z))
        if (L == "loglog") p = exp(-exp(-z))
        lp = lpmf(D, y, xb, eqn(e, 3), eqn(e, 4))
        lp = (y :== 0):*ln(p + (1 :- p):*exp(lp)) + (y :!= 0):*(ln(1 :- p) + lp)
    }
    if (M == "heaped") {
        // a positive multiple of 5 stands for the counts within $W of it, with
        // weights (W + 1 - |d|)/(W + 1)^2 at distance d
        W = strtoreal(st_global("W"))
        z = (y :> 0):&(mod(y, 5) :== 0)
        p = J(rows(y), 1, 0)
        for (d = -W; d <= W; d++)
            p = p + (W + 1 - abs(d))/(W + 1)^2*exp(lpmf(D, z:*(y :+ d), xb, eqn(e, 2), eqn(e, 3)))
        lp = lpmf(D, y, xb, eqn(e, 2), eqn(e, 3))
        lp = z:*ln(p) + (1 :- z):*lp
    }
    return(lp)
}
real colvector score(real colvector F)
    return(editmissing(invnormal(rowmin((F, J(rows(F), 1, 1 - 1e-15)))), -38))
// two counts joined by a normal copula with margins $D1 and $D2
real colvector ll_two(real matrix e)
{
    string scalar D1, D2
    real colvector y1, y2, x1, x2, a1, b1, a2, b2, F1, F2, G1, G2, r
    real scalar n1, n2
    D1 = st_global("D1")
    D2 = st_global("D2")
    n1 = nanc(D1)
    n2 = nanc(D2)
    y1 = st_data(., tokens(st_global("LHS"))[1])
    y2 = st_data(., tokens(st_global("LHS"))[2])
    x1 = eqn(e, 1)
    x2 = eqn(e, 2)
    a1 = eqn(e, n1 >= 1 ? 3 : 99)
    b1 = eqn(e, n1 == 2 ? 4 : 99)
    a2 = eqn(e, n2 >= 1 ? 3 + n1 : 99)
    b2 = eqn(e, n2 == 2 ? 4 + n1 : 99)
    r = tanh(eqn(e, 3 + n1 + n2))
    F1 = cdf(D1, y1, x1, a1, b1)
    G1 = score(F1 - exp(lpmf(D1, y1, x1, a1, b1)))
    F1 = score(F1)
    F2 = cdf(D2, y2, x2, a2, b2)
    G2 = score(F2 - exp(lpmf(D2, y2, x2, a2, b2)))
    F2 = score(F2)
    G1 = (y1 :== 0)*(-38) + (y1 :> 0):*G1
    G2 = (y2 :== 0)*(-38) + (y2 :> 0):*G2
    return(ln(binormal(F1, F2, r) - binormal(G1, F2, r)
        - binormal(F1, G2, r) + binormal(G1, G2, r)))
}
// bivariate Poisson with a common shock of mean exp(x3)
real colvector ll_shock(real matrix e)
{
    real colvector y1, y2, x1, x2, x3, k, p, u
    real scalar v
    y1 = st_data(., tokens(st_global("LHS"))[1])
    y2 = st_data(., tokens(st_global("LHS"))[2])
    x1 = eqn(e, 1)
    x2 = eqn(e, 2)
    x3 = eqn(e, 3)
    k = rowmin((y1, y2))
    p = J(rows(k), 1, 0)
    for (v = 0; v <= max(k); v++) {
        u = v:*(k :>= v)
        p = p + (k :>= v):*exp((y1 - u):*x1 - lnfactorial(y1 - u) + (y2 - u):*x2
            - lnfactorial(y2 - u) + u:*x3 - lnfactorial(u))
    }
    return(ln(p) - exp(x1) - exp(x2) - exp(x3))
}
real colvector LL(real matrix e)
{
    if (st_global("KIND") == "one") return(ll_one(e))
    if (st_global("KIND") == "two") return(ll_two(e))
    return(ll_shock(e))
}
// ml's numerical derivatives leave errors near 1e-6 in the estimates and 1e-5
// in the standard errors. Newton steps with extrapolated central differences
// in the linear predictors finish the fit and give the variance.
void finish(string scalar vce, string scalar wtype)
{
    string matrix S
    string colvector eq
    real matrix E, X, A, g, h2, s, H, V, m
    real rowvector b, se
    real colvector w, f0, D, c, f
    real scalar K, k, l, i, j, it, h, n
    pointer(real matrix) rowvector P
    pointer(real rowvector) rowvector I
    b = st_matrix("e(b)")
    S = st_matrixcolstripe("e(b)")
    n = st_nobs()
    eq = S[1, 1]
    for (i = 2; i <= rows(S); i++) if (S[i, 1] != S[i-1, 1] | S[i, 1] == "/") eq = eq \ (S[i, 1] == "/" ? "/" + S[i, 2] : S[i, 1])
    if (S[1, 1] == "/") eq[1] = "/" + S[1, 2]
    K = rows(eq)
    P = J(1, K, NULL)
    I = J(1, K, NULL)
    for (k = 1; k <= K; k++) {
        X = J(n, 0, .)
        se = J(1, 0, .)
        for (i = 1; i <= rows(S); i++) if (eq[k] == (S[i, 1] == "/" ? "/" + S[i, 2] : S[i, 1])) {
            X = X, (S[i, 2] == "_cons" | S[i, 1] == "/" ? J(n, 1, 1) : st_data(., S[i, 2]))
            se = se, i
        }
        P[k] = &(X * 1)
        I[k] = &(se * 1)
    }
    w = (wtype == "" ? J(n, 1, 1) : st_data(., wtype))
    for (it = 1; it <= 4; it++) {
        E = J(n, K, 0)
        for (k = 1; k <= K; k++) {
            E[., k] = *P[k] * b[*I[k]]'
            if (strlen(st_global("OFF" + strofreal(k)))) E[., k] = E[., k] + st_data(., st_global("OFF" + strofreal(k)))
        }
        f0 = LL(E)
        g = J(n, K, 0)
        H = J(cols(b), cols(b), 0)
        for (k = 1; k <= K; k++) for (l = 1; l <= k; l++) {
            A = J(n, 3, .)
            m = J(n, 3, .)
            for (j = 1; j <= 3; j++) {
                h = 0.04 / 2^(j - 1)
                D = (1::K) :== k
                c = (1::K) :== l
                if (k == l) {
                    f = LL(E :+ h * D')
                    V = LL(E :- h * D')
                    m[., j] = (f - V) / (2*h)
                    A[., j] = (f - 2*f0 + V) / h^2
                }
                else A[., j] = (LL(E :+ h*(D + c)') - LL(E :+ h*(D - c)') - LL(E :- h*(D - c)') + LL(E :- h*(D + c)')) / (4*h^2)
            }
            A = (4*A[., 2..3] - A[., 1..2]) / 3
            h2 = (16*A[., 2] - A[., 1]) / 15
            if (k == l) {
                m = (4*m[., 2..3] - m[., 1..2]) / 3
                g[., k] = (16*m[., 2] - m[., 1]) / 15
            }
            H[*I[k], *I[l]] = cross(*P[k], w :* h2, *P[l])
            H[*I[l], *I[k]] = H[*I[k], *I[l]]'
        }
        s = J(n, cols(b), 0)
        for (k = 1; k <= K; k++) s[., *I[k]] = *P[k] :* g[., k]
        if (it < 4) b = b + (invsym(-H) * cross(s, w))'
    }
    if (max(abs(cross(s, w))) > 1e-7) _error(430)
    V = invsym(-H)
    if (vce == "opg") V = invsym(cross(s, w, s))
    if (vce == "robust") V = n/(n - 1) * V * cross(s, w:^2, s) * V
    if (vce == "cluster") {
        c = st_data(., "id")
        s = s :* w
        A = J(0, cols(s), .)
        X = uniqrows(c)
        for (i = 1; i <= rows(X); i++) A = A \ colsum(select(s, c :== X[i]))
        V = rows(X)/(rows(X) - 1) * V * cross(A, A) * V
    }
    st_matrix("b_fin", b)
    st_matrix("se_fin", sqrt(diagonal(V))')
    st_matrixcolstripe("b_fin", S)
    st_numscalar("ll_fin", cross(w, f0))
}
end
program ll_ml
    gettoken lnf 0 : 0
    mata: st_store(., "`lnf'", LL(st_data(., tokens("`0'"))))
end
* mlfit(key, weight, vce) equations, starting values, [offset(names)]
program mlfit
    syntax anything(name=eqs) , key(string) init(string) [w(string) v(string) *]
    local v = cond("`v'" == "", "oim", word("`v'", 1))
    if "`w'" != "" local ww [`w']
    capture noisily ml model lf ll_ml `eqs' `ww', init(`init', copy) search(off) maximize nooutput
    if !_rc capture noisily mata: finish("`v'", substr("`w'", 4, .))
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    local names : colfullnames b_fin
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (b_fin[1,`k']) "," %24.16g (se_fin[1,`k']) _n
    }
    file write $H "`key',ll," %24.16g (ll_fin) "," _n
end
program nanc, rclass
    args dist
    return scalar n = cond("`dist'" == "poisson", 0, cond(inlist("`dist'", "nbp", "famoye", "waring"), 2, 1))
end

* starting values of the ancillary parameters
program start, rclass
    args dist
    if "`dist'" == "poisson" return local s
    if inlist("`dist'", "nb2", "nb1", "pig") return local s -0.5
    if "`dist'" == "gpoisson" return local s 0.2
    if "`dist'" == "nbp" return local s 1.5 -0.5
    if "`dist'" == "famoye" return local s -1 0.5
    if "`dist'" == "waring" return local s 1 1
end

* fit1(key, y, extra equation, weight, vce): fit with $D, $M
program fit1
    args key y extra w v
    quietly poisson `y' x1 x2
    tempname b
    matrix `b' = e(b)
    if "`extra'" != "" matrix `b' = `b', (0, -1)
    start $D
    foreach s in `r(s)' {
        matrix `b' = `b', (`s')
    }
    nanc $D
    local anc
    forvalues j = 1/`r(n)' {
        local anc `anc' /a`j'
    }
    global KIND one
    global LHS `y'
    mlfit (mean: `y' = x1 x2) `extra' `anc', key(`key') init(`b') w(`w') v(`v')
end
program fit2
    args key y1 y2 w v
    quietly poisson `y1' x1 x2
    tempname b
    matrix `b' = e(b)
    quietly poisson `y2' x1 x2
    matrix `b' = `b', e(b)
    local anc
    local i 0
    foreach d in $D1 $D2 {
        local ++i
        start `d'
        local j 0
        foreach s in `r(s)' {
            matrix `b' = `b', (`s')
            local anc `anc' /m`i'a`++j'
        }
    }
    matrix `b' = `b', (0.05)
    global KIND two
    global LHS `y1' `y2'
    mlfit (mean1: `y1' = x1 x2) (mean2: `y2' = x1 x2) `anc' /dep, key(`key') init(`b') w(`w') v(`v')
end
program shock
    args key eq1 eq2 eq3 init w v
    global KIND shock
    global LHS b1 b2
    mlfit (mean1: `eq1') (mean2: `eq2') (shock: `eq3'), key(`key') init(`init') w(`w') v(`v')
end

import delimited using "`fx'/b7_count_data.csv", clear asdouble
gen fw = 1 + mod(_n, 3)
gen pw = 0.5 + mod(_n, 7)/4
gen lexpo = ln(expo)
local tight tolerance(1e-10) ltolerance(1e-15) nrtolerance(1e-14)

* ---- generalized Poisson
global M plain
global D gpoisson
foreach v in oim opg robust "cluster id" {
    fit1 gp_`=word("`v'", 1)' y "" "" "`v'"
}
fit1 gp_fw y "" "fw=fw"
fit1 gp_pw y "" "pw=pw" robust
* ---- generalized negative binomial and censored Poisson, official commands
foreach v in oim opg robust "cluster id" {
    local k = word("`v'", 1)
    fit gn_`k' gnbreg yg x1 x2, lnalpha(z1) vce(`v') nolog `tight'
    * cpoisson has no vce(opg)
    if "`k'" != "opg" fit cp_`k' cpoisson y x1 x2, ul(5) vce(`v') nolog `tight'
}
global M censored
global UL 5
global D poisson
fit1 cp_opg y "" "" opg
fit gn_fw gnbreg yg x1 x2 [fw=fw], lnalpha(z1) nolog `tight'
fit cp_fw cpoisson y x1 x2 [fw=fw], ul(5) nolog `tight'
fit cp_pw cpoisson y x1 x2 [pw=pw], ul(5) nolog `tight'

* ---- inflation links
global M inflated
foreach l in logit probit cloglog loglog {
    global L `l'
    global D gpoisson
    fit1 zg_`l' yz "(inflate: z1)"
    global D nb2
    fit1 zn_`l' yz "(inflate: z1)"
}
* ---- right-censored counts, every distribution
global M censored
global UL 6
foreach d in nb2 nb1 nbp gpoisson pig famoye waring {
    global D `d'
    local y = cond("`d'" == "famoye", "yf", cond("`d'" == "waring", "yw", "yg"))
    * nearer cut-offs leave the ancillary parameters of famoye at a limit
    if "`d'" == "famoye" global UL 15
    fit1 ce_`d' `y'
    fit1 ce_`d'_robust `y' "" "" robust
    fit1 ce_`d'_fw `y' "" "fw=fw"
    global UL 6
}
* ---- heaped reports, triangular weights
global M heaped
foreach w in 1 2 {
    global W `w'
    global D poisson
    fit1 he_poisson_`w' yh
    global D nb2
    fit1 he_nb2_`w' yh
}
* ---- normal copula, every margin
foreach d in poisson nb2 nb1 nbp gpoisson pig famoye waring {
    * a Poisson margin needs a count without a long tail: far out, the four
    * normal probabilities of the copula cancel to nothing
    local y = cond("`d'" == "famoye", "yf", cond("`d'" == "waring", "yw", cond("`d'" == "poisson", "b1", "yg")))
    global D1 `d'
    global D2 poisson
    fit2 c1_`d' `y' b2
    global D1 poisson
    global D2 `d'
    fit2 c2_`d' b2 `y'
}
global D1 nb1
global D2 poisson
foreach v in opg robust "cluster id" {
    fit2 co_`=word("`v'", 1)' yg b2 "" "`v'"
}
fit2 co_fw yg b2 "fw=fw"
fit2 co_pw yg b2 "pw=pw" robust
* ---- common shock
matrix i0 = (0.2, 0.2, 0.4, 0.2, 0.2, 0.4, -1)
foreach v in oim opg robust "cluster id" {
    shock sh_`=word("`v'", 1)' "b1 = x1 x2" "b2 = x1 x2" "" i0 "" "`v'"
}
shock sh_fw "b1 = x1 x2" "b2 = x1 x2" "" i0 "fw=fw"
shock sh_pw "b1 = x1 x2" "b2 = x1 x2" "" i0 "pw=pw" robust
matrix i1 = (0.2, 0.2, 0.4, 0.2, 0.2, 0.4, 0, -1)
shock sh_lnshock "b1 = x1 x2" "b2 = x1 x2" "x1" i1
global OFF1 z1
global OFF2 x2
shock sh_offset "b1 = x1 x2, offset(z1)" "b2 = x1 x2, offset(x2)" "" i0
global OFF1 lexpo
global OFF2 lexpo
matrix i2 = (0.2, 0.2, -1, 0.2, 0.2, -1, -1)
shock sh_exposure "b1 = x1 x2, offset(lexpo)" "b2 = x1 x2, offset(lexpo)" "" i2
file close `h'
