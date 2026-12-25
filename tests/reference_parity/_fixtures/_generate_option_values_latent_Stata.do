* Models with latent variables: families, weights and Halton start points
* that no comparison had used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_latent_Stata.do
* Reads mismeasured.csv, latent_models.csv and costs.csv, which earlier
* comparisons wrote. mtreatreg: SSC (P. Deb).
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_latent_Stata.csv", write replace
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
* gsem measures the covariate from zero, sp.cme from its mean: the constant
* and the cutpoints of the outcome equation there are combinations here
program combo
    args key name expr
    nlcom (v: `expr')
    matrix b = r(b)
    matrix V = r(V)
    file write $H `"`key',"`name'","' %24.16g (b[1,1]) "," %24.16g (sqrt(V[1,1])) _n
end

* ---- outcome families with a mismeasured covariate
import delimited using "`fx'/mismeasured.csv", clear case(preserve) asdouble
gen ord = (lin > 0) + (lin > 1.5)
gen over = count + 4*(mod(_n, 7) == 0)
gen fw = 1 + mod(_n, 3)
gen pw = 0.5 + mod(_n, 7)/4
local me "(w1 <- X@1 _cons@a) (w2 <- X@1 _cons@a) (w3 <- X@1 _cons@a) (X <- z)"
local opt "var(e.w1@v) var(e.w2@v) var(e.w3@v) intpoints(12) nrtolerance(1e-13) tolerance(1e-11) ltolerance(1e-14)"
foreach f in probit cloglog {
    fit cme_`f' gsem (bin <- z X, `f') `me', `opt'
    combo cme_`f' cons "_b[bin:_cons] - _b[bin:X]*_b[w1:_cons]"
}
fit cme_nbmean gsem (over <- z X, nbreg) `me', `opt'
combo cme_nbmean cons "_b[over:_cons] - _b[over:X]*_b[w1:_cons]"
fit cme_nbconstant gsem (over <- z X, family(nbinomial constant) link(log)) `me', `opt'
combo cme_nbconstant cons "_b[over:_cons] - _b[over:X]*_b[w1:_cons]"
foreach f in ologit oprobit {
    fit cme_`f' gsem (ord <- z X, `f') `me', `opt'
    combo cme_`f' cut1 "_b[/ord:cut1] + _b[ord:X]*_b[w1:_cons]"
    combo cme_`f' cut2 "_b[/ord:cut2] + _b[ord:X]*_b[w1:_cons]"
}
foreach w in fw pw {
    fit cme_`w' gsem (over <- z X, poisson) `me' [`w'=`w'], `opt'
    combo cme_`w' cons "_b[over:_cons] - _b[over:X]*_b[w1:_cons]"
}

* ---- multinomial treatment: weights, clusters
import delimited using "`fx'/latent_models.csv", clear case(preserve) asdouble
gen byte m1 = m == 1
gen byte m2 = m == 2
gen fw = 1 + mod(_n, 3)
gen pw = 0.5 + mod(_n, 7)/4
local opt "nrtolerance(1e-13) tolerance(1e-11) ltolerance(1e-14)"
local T "(1.m <- x z w L1@1, mlogit) (2.m <- x z w L2@1, mlogit)"
local O "var(L1@1) var(L2@1) cov(L1*L2@0) intpoints(10)"
fit mt_fw gsem (visits <- m1 m2 x L1 L2, nbreg) `T' [fw=fw], `O' `opt'
fit mt_pw gsem (visits <- m1 m2 x L1 L2, nbreg) `T' [pw=pw], `O' `opt'
fit mt_cluster gsem (visits <- m1 m2 x L1 L2, nbreg) `T', `O' `opt' vce(cluster g)
foreach s in 1 50 {
    fit mt_skip`s' mtreatreg visits x, mtreat(m = x z w) simulationdraws(50) ///
        startpoint(`s') density(negbin2) nrtolerance(1e-12) tolerance(1e-14) ltolerance(1e-16)
}
* ---- a multinomial response that shares a factor with a count
fit gs_mlogit gsem (visits <- x L@1, poisson) (m <- x z w L, mlogit), intpoints(12) `opt'
fit gs_mlogit_cluster gsem (visits <- x L@1, poisson) (m <- x z w L, mlogit), intpoints(12) `opt' vce(cluster g)

* ---- generalized gamma: frequency weights
import delimited using "`fx'/costs.csv", clear case(preserve) asdouble
gen fw = 1 + mod(_n, 3)
stset spend [fw=fw]
local tight "nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-13)"
fit gg_fw streg x1 x2, d(ggamma) time `tight'
file close `h'
