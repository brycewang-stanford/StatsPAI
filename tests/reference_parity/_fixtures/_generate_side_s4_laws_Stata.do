* Stata references for the return laws of sp.fit_distribution (side_s4,
* family laws): fGarch's std / sstd / ged / sged, the generalised hyperbolic
* family, the generalised lambda laws and the Pareto law.
* Run from the repository root after _generate_side_s4_data.py.
* SSC: paretofit. The other laws have no command: their densities are written
* out in Mata from the definitions, maximised by Mata's optimize()
* (Nelder-Mead) and polished by Newton steps on extrapolated differences.
version 18
clear all
set processors 1
set type double
set linesize 200
global FX "tests/reference_parity/_fixtures"
do "$FX/_side_s4_put.do"
global S4H s4h
file open $S4H using "$FX/side_s4_laws_Stata.csv", write replace text
file write $S4H "key,value" _n
import delimited using $FX/side_s4_laws.csv, clear asdouble case(preserve)

mata:
// ln{exp(z) K_v(z)}: trapezoidal rule on the integral of
// exp(-z cosh t) cosh(v t) over t > 0, which converges geometrically
real colvector lnbk(real colvector v, real colvector z)
{
    real scalar h, k
    real colvector s, top, t
    top = asinh(400 :/ z) :+ 1          // the integrand is below e^-300 there
    s = J(rows(z), 1, .5)
    for (k = 1; k <= 400; k++) {
        t = (k/400) :* top
        s = s + exp(-z :* 2 :* sinh(t/2):^2) :* cosh(v :* t)
    }
    return(ln(s :* top / 400))
}
// skewed law of Fernandez and Steel, standardised: m1 = E|z| of the base law
real colvector skewed(string scalar base, real colvector z, real colvector nu,
    real colvector xi)
{
    real colvector m1, mu, sg, g, y, w, lam
    if (base == "std") m1 = 2*sqrt(nu :- 2) :/ (nu :- 1) :* exp(
        lngamma((nu :+ 1)/2) - lngamma(nu/2)) / sqrt(pi())
    else {
        lam = sqrt(2:^(-2 :/ nu) :* exp(lngamma(1 :/ nu) - lngamma(3 :/ nu)))
        m1 = 2:^(1 :/ nu) :* lam :* exp(lngamma(2 :/ nu) - lngamma(1 :/ nu))
    }
    mu = m1 :* (xi - 1 :/ xi)
    sg = sqrt((1 :- m1:^2) :* (xi:^2 + 1 :/ xi:^2) + 2*m1:^2 :- 1)
    y = z :* sg + mu
    w = y :/ (xi:^sign(y))
    g = 2 :/ (xi + 1 :/ xi)
    if (base == "std") return(ln(g) + ln(sg) + lngamma((nu :+ 1)/2)
        - lngamma(nu/2) - .5*ln(pi()*(nu :- 2))
        - (nu :+ 1)/2 :* ln(1 :+ w:^2 :/ (nu :- 2)))
    return(ln(g) + ln(sg) + ln(nu) - ln(lam) - (1 :+ 1 :/ nu)*ln(2)
        - lngamma(1 :/ nu) - .5*(abs(w :/ lam)):^nu)
}
// (p^a - 1)/a for the fmkl law, p^a for the rs law
real colvector side(string scalar law, real colvector lp, real colvector a)
{
    if (law == "gld") return(expm1(a :* lp) :/ a)
    return(exp(a :* lp))
}
real colvector glq(string scalar law, real colvector v, real matrix T)
{
    real colvector a, b
    a = side(law, -ln1p(exp(-v)), T[,3]); b = side(law, -ln1p(exp(v)), T[,4])
    return(T[,1] + (a - b) :/ T[,2])
}
// log density of every observation; each row of T holds its own parameters
real colvector lnf(string scalar law, real colvector x, real matrix T)
{
    real colvector z, q, lam, d, g2, lo, hi, m, up, one, sl
    real scalar i
    one = J(rows(x), 1, 1)
    if (law == "std" | law == "ged") return(skewed(law, (x - T[,1]) :/ T[,2],
        T[,3], one) - ln(T[,2]))
    if (law == "sstd" | law == "sged") return(skewed(substr(law, 2, .),
        (x - T[,1]) :/ T[,2], T[,3], T[,4]) - ln(T[,2]))
    if (law == "gld" | law == "gld_rs") {
        lo = -60*one; hi = 60*one
        for (i = 1; i <= 70; i++) {
            m = (lo + hi)/2
            up = glq(law, m, T) :< x
            lo = up :* m + (1 :- up) :* lo; hi = up :* hi + (1 :- up) :* m
        }
        m = (lo + hi)/2
        sl = exp(-ln1p(exp(-m)) :* (T[,3] :- 1)) + exp(-ln1p(exp(m)) :* (T[,4] :- 1))
        if (law == "gld") return(ln(T[,2]) - ln(sl))
        sl = T[,3] :* exp(-ln1p(exp(-m)) :* (T[,3] :- 1)) +
             T[,4] :* exp(-ln1p(exp(m)) :* (T[,4] :- 1))
        return(-ln(sl :/ T[,2]))
    }
    // hyperbolic laws: columns mu, delta, alpha, beta, lambda
    d = x - T[,1]
    g2 = T[,3]:^2 - T[,4]:^2
    lam = T[,5]
    q = sqrt(T[,2]:^2 + d:^2)
    z = T[,3] :* q
    if (law == "vg") return(lam :* ln(g2) - one*(.5*ln(pi())) - lngamma(lam)
        - (lam :- .5) :* ln(2*T[,3]) + (lam :- .5) :* ln(q)
        + lnbk(lam :- .5, z) - z + T[,4] :* d)
    return(lam/2 :* ln(g2) - one*(.5*ln(2*pi())) - (lam :- .5) :* ln(T[,3])
        - lam :* ln(T[,2]) - lnbk(lam, T[,2] :* sqrt(g2)) + T[,2] :* sqrt(g2)
        + (lam :- .5) :* ln(q) + lnbk(lam :- .5, z) - z + T[,4] :* d)
}
// free parameters -> five columns of a hyperbolic law
real matrix full(string scalar law, real matrix P)
{
    real colvector o
    o = J(rows(P), 1, 1)
    if (law == "hyp") return((P, o))
    if (law == "nig") return((P, -.5*o))
    if (law == "vg") return((P[,1], 0*o, P[,2..4]))
    return(P)
}
void crit(real scalar todo, real rowvector p, string scalar law,
    real colvector x, real scalar v, real rowvector g, real matrix H)
{
    v = quadcolsum(lnf(law, x, full(law, J(rows(x), 1, p))), 1)
    if (hasmissing(lnf(law, x, full(law, J(rows(x), 1, p))))) v = .
}
real colvector at(string scalar law, real colvector x, real rowvector p,
    real matrix S)
    return(lnf(law, x, full(law, J(rows(x), 1, p) + S)))
// gradient and Hessian: central differences at the steps S, S/2, S/4 (one per
// observation and parameter), extrapolated twice
void derivs(string scalar law, real colvector x, real rowvector p,
    real matrix S, real rowvector g, real matrix H)
{
    real scalar i, j, l, k, n
    real colvector f0, f1, f2
    real matrix G, A, A1, B, C, Z
    k = cols(p); n = rows(x); Z = J(n, k, 0); f0 = at(law, x, p, Z)
    G = J(3, k, .); A = J(3, k*k, .)
    for (l = 1; l <= 3; l++) {
        A1 = S * 2^(1 - l)
        for (i = 1; i <= k; i++) {
            B = Z; B[,i] = A1[,i]
            f1 = at(law, x, p, B); f2 = at(law, x, p, -B)
            G[l,i] = quadsum((f1 - f2) :/ (2*A1[,i]))
            A[l,(i-1)*k+i] = quadsum((f1 - 2*f0 + f2) :/ A1[,i]:^2)
            for (j = 1; j < i; j++) {
                C = B; C[,j] = A1[,j]
                f1 = at(law, x, p, C) + at(law, x, p, -C)
                C[,j] = -A1[,j]
                f2 = at(law, x, p, C) + at(law, x, p, -C)
                A[l,(i-1)*k+j] = quadsum((f1 - f2) :/ (4*A1[,i]:*A1[,j]))
                A[l,(j-1)*k+i] = A[l,(i-1)*k+j]
            }
        }
    }
    for (l = 1; l <= 2; l++) {
        n = rows(G)
        G = (4^l*G[|2,1 \ n,.|] - G[|1,1 \ n-1,.|]) / (4^l - 1)
        A = (4^l*A[|2,1 \ n,.|] - A[|1,1 \ n-1,.|]) / (4^l - 1)
    }
    g = G; H = rowshape(A, k)
}
// where the density has its kink: the mode of the skewed laws, mu of vg
real scalar kink(string scalar law, real rowvector p)
{
    real scalar lam, m1, mu, sg, nu, xi
    if (law == "ged" | law == "vg") return(p[1])
    nu = p[3]; xi = p[4]
    if (law == "sstd") m1 = 2*sqrt(nu - 2)/(nu - 1) * exp(lngamma((nu + 1)/2)
        - lngamma(nu/2))/sqrt(pi())
    else {
        lam = sqrt(2^(-2/nu) * exp(lngamma(1/nu) - lngamma(3/nu)))
        m1 = 2^(1/nu) * lam * exp(lngamma(2/nu) - lngamma(1/nu))
    }
    mu = m1*(xi - 1/xi); sg = sqrt((1 - m1^2)*(xi^2 + 1/xi^2) + 2*m1^2 - 1)
    return(p[1] - p[2]*mu/sg)
}
// steps of .05 standard errors, less where they would move the kink by more
// than a twelfth of its distance from the observation
real matrix steps(string scalar law, real colvector x, real rowvector p,
    real rowvector s)
{
    real matrix S
    real scalar j, m
    real rowvector e
    S = J(rows(x), 1, s)
    if (!anyof(("ged", "vg", "sged", "sstd"), law)) return(S)
    for (j = 1; j <= cols(p); j++) {
        e = J(1, cols(p), 0); e[j] = 1e-5
        m = abs(kink(law, p + e) - kink(law, p - e)) / 2e-5
        if (m > 1e-8) S[,j] = rowmin((S[,j], abs(x :- kink(law, p)) / (12*m)))
    }
    return(S)
}
void fit(string scalar law, real rowvector p)
{
    transmorphic M
    real colvector x
    real rowvector s, g, st
    real matrix H, V
    real scalar i
    x = st_data(., "x"); x = select(x, x :< .)
    M = optimize_init()
    optimize_init_evaluator(M, &crit()); optimize_init_evaluatortype(M, "d0")
    optimize_init_argument(M, 1, law); optimize_init_argument(M, 2, x)
    optimize_init_params(M, p)
    optimize_init_technique(M, "nm"); optimize_init_nmsimplexdeltas(M, abs(p)/5 :+ .05)
    optimize_init_conv_maxiter(M, 3000); optimize_init_tracelevel(M, "none")
    optimize_init_conv_ptol(M, 1e-9); optimize_init_conv_vtol(M, 1e-13)
    p = optimize(M)
    s = J(1, cols(p), 1e-2)
    for (i = 1; i <= 12; i++) {
        derivs(law, x, p, steps(law, x, p, s), g = ., H = .)
        V = invsym(-H); st = (V * g')'
        s = .05 * sqrt(diagonal(V))'
        while (hasmissing(lnf(law, x, full(law, J(rows(x), 1, p + st))))) st = st/2
        if (max(abs(st :/ s)) > 20) st = st * 20/max(abs(st :/ s))
        p = p + st
        if (i > 4 & max(abs(st :/ s)) < 1e-8) break
    }
    printf("%s: %f Newton steps, last %g\n", law, i, max(abs(st :/ s)))
    st_matrix("s_b", p); st_matrix("s_se", sqrt(diagonal(V))')
    st_numscalar("s_ll", quadsum(lnf(law, x, full(law, J(rows(x), 1, p)))))
}
end

capture program drop law
program define law
    args name start
    mata: fit("`name'", `start')
    putm law.`name'.b s_b
    putm law.`name'.se s_se
    put law.`name'.ll s_ll
end
quietly summarize x
global m = r(mean)
global s = r(sd)
law std "($m, $s, 6)"
law sstd "($m, $s, 6, 1)"
law ged "($m, $s, 1.5)"
law sged "($m, $s, 1.5, 1)"
law ghyp "($m, 1, 1, 0, 0)"
law hyp "($m, 1, 1.5, 0)"
law nig "($m, 1, 1, 0)"
law vg "($m, 1.5, 0, 1.5)"
law gld "($m, 1.5, .1, .05)"
law gld_rs "($m, -.2, -.1, -.1)"

* Pareto: the scale is the smallest observation
quietly summarize pareto
scalar s_min = r(min)
paretofit pareto, x0(`=s_min') nolog tolerance(0) ltolerance(0) nrtolerance(1e-10)
putm law.pareto.b e(b)
putm law.pareto.V e(V)
put law.pareto.min s_min
put law.pareto.ll e(ll)
file close $S4H
