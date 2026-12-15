* Reference for sp.qvf, sp.rcal and sp.cme on mismeasured.csv (written by
* _generate_mismeasured_data.py), Stata 18.
*
* The Stata Journal programs qvf and rcal call a compiled plug-in of 2003 that
* does not load here (Stata 18 on macOS). The same estimating equations are therefore stacked in
* gmm (exactly identified, so the weight matrix is irrelevant): the projection
* or the calibration moments of Carroll et al. (2006, section 4.4.2) and the
* quasi-score of the glm. gmm's robust covariance is the stacked sandwich.
* sp.cme is compared with gsem on the same likelihood. The constants are
* identified as a sum only, see below.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_mismeasured_Stata.do
version 18
set type double
clear all
set more off
set processors 2

local DIR "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`DIR'/mismeasured_Stata.json", write replace text
file write `fh' "{" _n `""stata_version": "`c(stata_version)'""'

capture program drop _dump
program define _dump
    args fh key
    tempname B V
    matrix `B' = e(b)
    matrix `V' = vecdiag(e(V))
    local ll = e(ll)
    if missing(`ll') local ll 0
    file write `fh' "," _n `""`key'": {"N": "' (e(N)) `", "ll": "' %24.17e (`ll')
    file write `fh' `", "names": ["'
    local cn : colfullnames `B'
    local j 0
    foreach c of local cn {
        local ++j
        if `j' > 1 file write `fh' ", "
        file write `fh' `""`c'""'
    }
    foreach M in B V {
        file write `fh' `"], "`M'": ["'
        forvalues j = 1/`=colsof(``M'')' {
            if `j' > 1 file write `fh' ", "
            file write `fh' %22.15e (``M''[1, `j'])
        }
    }
    file write `fh' "]}"
end

import delimited using "`DIR'/mismeasured.csv", clear case(preserve)
local OPT "onestep winitial(identity) conv_ptol(1e-13) conv_vtol(1e-13)"

* ---------------------------------------------------------------- qvf
* starting values from the two steps run one after the other
quietly regress w1 z w2 v
matrix p0 = e(b)
predict double xhat, xb
local pi "({pz}*z + {pw}*w2 + {pv}*v + {p0})"
foreach f in count bin lin pos {
    local glm = cond("`f'" == "count", "family(poisson)", ///
        cond("`f'" == "bin", "family(binomial)", ///
        cond("`f'" == "lin", "family(gaussian)", "family(gamma) link(log)")))
    quietly glm `f' xhat z, `glm'
    matrix b0 = p0, e(b)
    local eta "({bx}*`pi' + {bz}*z + {b0})"
    local u = cond("`f'" == "count", "`f' - exp(`eta')", ///
        cond("`f'" == "bin", "`f' - invlogit(`eta')", ///
        cond("`f'" == "lin", "`f' - `eta'", "`f'*exp(-`eta') - 1")))
    foreach v in robust "cluster g" {
        local tag = cond("`v'" == "robust", "", "_cluster")
        gmm (w1 - `pi') ((`u')*`pi') ((`u')*z) (`u'), ///
            instruments(1: z w2 v) instruments(2 3 4: ) ///
            from(b0) vce(`v') `OPT'
        _dump `fh' qvf_`f'`tag'
    }
}

* ---------------------------------------------------------------- rcal
egen k = rownonmiss(w1 w2 w3)
egen wbar = rowmean(w1 w2 w3)
egen sdw = rowsd(w1 w2 w3)
gen S = (k - 1)*sdw^2
quietly summarize k
scalar K = r(sum)
scalar n = r(N)
gen k2 = k^2
quietly summarize k2
scalar nu = K - r(sum)/K
gen kw = k*wbar
quietly summarize kw
scalar mw = r(sum)/K
quietly summarize z
scalar mz = r(mean)
scalar szz = r(Var)
quietly summarize S
scalar suu = r(sum)/(K - n)
gen t1 = k*(wbar - mw)^2
gen t2 = k*(wbar - mw)*(z - mz)
quietly summarize t1
scalar sxx = (r(sum) - (n - 1)*suu)/nu
quietly summarize t2
scalar sxz = r(sum)/nu
local d "(({sxx} + {suu}/k)*{szz} - {sxz}^2)"
local xc "({mw} + (({sxx}*{szz} - {sxz}^2)*(wbar - {mw}) + {sxz}*{suu}/k*(z - {mz}))/`d')"
gen xc = mw + ((sxx*szz - sxz^2)*(wbar - mw) + sxz*suu/k*(z - mz)) ///
    /((sxx + suu/k)*szz - sxz^2)
foreach f in count bin lin {
    local glm = cond("`f'" == "count", "family(poisson)", ///
        cond("`f'" == "bin", "family(binomial)", "family(gaussian)"))
    quietly glm `f' xc z, `glm'
    matrix b0 = (mw, mz, suu, sxx, sxz, szz), e(b)
    local eta "({bx}*`xc' + {bz}*z + {b0})"
    local u = cond("`f'" == "count", "`f' - exp(`eta')", ///
        cond("`f'" == "bin", "`f' - invlogit(`eta')", "`f' - `eta'"))
    foreach v in robust "cluster g" {
        local tag = cond("`v'" == "robust", "", "_cluster")
        gmm (k*(wbar - {mw})) (z - {mz}) (S - (k - 1)*{suu}) ///
            (k*(wbar - {mw})^2 - (n - 1)/n*{suu} - nu/n*{sxx}) ///
            (k*(wbar - {mw})*(z - {mz}) - nu/n*{sxz}) ///
            ((z - {mz})^2 - (n - 1)/n*{szz}) ///
            ((`u')*`xc') ((`u')*z) (`u'), ///
            instruments(1/9: ) from(b0) vce(`v') `OPT'
        _dump `fh' rcal_`f'`tag'
    }
}

* ---------------------------------------------------------------- cme
* X is the true covariate; its equation has no constant in gsem, so the common
* constant of the measurements is the constant of X and the constant of the
* outcome equation is reported net of it
local ME "(w1 <- X@1 _cons@a) (w2 <- X@1 _cons@a) (w3 <- X@1 _cons@a)"
local CON "var(e.w1@v) var(e.w2@v) var(e.w3@v)"
local TIGHT "nrtolerance(1e-12) tolerance(1e-10) ltolerance(1e-13)"
gsem (count <- z X, poisson) `ME' (X <- z), `CON' intpoints(12) `TIGHT'
_dump `fh' cme_count
gsem (count <- z X, poisson) `ME' (X <- z), `CON' intpoints(12) vce(robust) `TIGHT'
_dump `fh' cme_count_robust
gsem (bin <- z X, logit) `ME' (X <- z), `CON' intpoints(12) vce(cluster g) `TIGHT'
_dump `fh' cme_bin_cluster
gsem (pos <- z X, gamma) `ME' (X <- z), `CON' intpoints(12) `TIGHT'
_dump `fh' cme_pos
gsem (lin <- z X) `ME' (X <- z), `CON' intpoints(12) `TIGHT'
_dump `fh' cme_lin
gsem (count <- z X, poisson) (w1 <- X@1 _cons@a) (X <- z), var(e.w1@.16) ///
    intpoints(12) `TIGHT'
_dump `fh' cme_known

file write `fh' _n "}" _n
file close `fh'
