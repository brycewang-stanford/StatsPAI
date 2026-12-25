* ---------------------------------------------------------------------------
* sp.qvf and sp.rcal: negative binomial quasi-likelihood with a known
* overdispersion, and an error variance known from outside the sample
* (test_option_values_calibration_parity.py)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_calibration_Stata.do
* The stacked estimating equations in official gmm, as in
* _generate_mismeasured_Stata.do (the Journal programs need a plug-in that does
* not load).  With a known error variance its equation drops out.
* ---------------------------------------------------------------------------
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_calibration_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'
program put
    args key
    foreach p in bx bz b0 {
        file write $H "`key',`p'," %24.16g (_b[/`p']) "," %24.16g (_se[/`p']) _n
    }
end
import delimited using "`fx'/mismeasured.csv", clear case(preserve)
local OPT "onestep winitial(identity) conv_ptol(1e-13) conv_vtol(1e-13)"

* ---- instruments
quietly regress w1 z w2 v
matrix p0 = e(b)
predict double xhat, xb
local pi "({pz}*z + {pw}*w2 + {pv}*v + {p0})"
foreach a in 1 0.4 {
    local t = cond("`a'" == "1", "1", "04")
    quietly glm count xhat z, family(nbinomial `a') link(log)
    matrix b0 = p0, e(b)
    local eta "({bx}*`pi' + {bz}*z + {b0})"
    local u "(count - exp(`eta'))/(1 + `a'*exp(`eta'))"
    foreach v in robust "cluster g" {
        local tag = cond("`v'" == "robust", "", "_cluster")
        quietly gmm (w1 - `pi') ((`u')*`pi') ((`u')*z) (`u'), ///
            instruments(1: z w2 v) instruments(2 3 4: ) from(b0) vce(`v') `OPT'
        put qvf_nbreg`t'`tag'
    }
}

* ---- replicates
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
scalar suu0 = r(sum)/(K - n)
gen t1 = k*(wbar - mw)^2
gen t2 = k*(wbar - mw)*(z - mz)
quietly summarize t2
scalar sxz = r(sum)/nu
quietly summarize t1
scalar st = r(sum)
foreach known in 0 1 {
    scalar suu = cond(`known', 0.2, suu0)
    scalar sxx = (st - (n - 1)*suu)/nu
    local s = cond(`known', "0.2", "{suu}")
    local d "(({sxx} + `s'/k)*{szz} - {sxz}^2)"
    local xc "({mw} + (({sxx}*{szz} - {sxz}^2)*(wbar - {mw}) + {sxz}*`s'/k*(z - {mz}))/`d')"
    capture drop xc
    gen xc = mw + ((sxx*szz - sxz^2)*(wbar - mw) + sxz*suu/k*(z - mz)) ///
        /((sxx + suu/k)*szz - sxz^2)
    foreach f in nbreg1 nbreg04 poisson gaussian {
        if !`known' & !strpos("`f'", "nbreg") continue
        local a = cond("`f'" == "nbreg04", "0.4", "1")
        local fam = cond(strpos("`f'", "nbreg"), "nbinomial `a'", "`f'")
        local y = cond("`f'" == "gaussian", "lin", "count")
        quietly glm `y' xc z, family(`fam') link(`=cond("`f'" == "gaussian", "identity", "log")')
        local eta "({bx}*`xc' + {bz}*z + {b0})"
        local u "(`y' - exp(`eta'))/(1 + `a'*exp(`eta'))"
        if "`f'" == "poisson" local u "`y' - exp(`eta')"
        if "`f'" == "gaussian" local u "`y' - `eta'"
        local first "(k*(wbar - {mw})) (z - {mz})"
        if !`known' {
            matrix b0 = (mw, mz, suu, sxx, sxz, szz), e(b)
            local first "`first' (S - (k - 1)*{suu})"
        }
        else matrix b0 = (mw, mz, sxx, sxz, szz), e(b)
        foreach v in robust "cluster g" {
            local tag = cond("`v'" == "robust", "", "_cluster")
            quietly gmm `first' ///
                (k*(wbar - {mw})^2 - (n - 1)/n*`s' - nu/n*{sxx}) ///
                (k*(wbar - {mw})*(z - {mz}) - nu/n*{sxz}) ///
                ((z - {mz})^2 - (n - 1)/n*{szz}) ///
                ((`u')*`xc') ((`u')*z) (`u'), ///
                instruments(1/`=8 + !`known'': ) from(b0) vce(`v') `OPT'
            put rcal`=cond(`known', "known", "")'_`f'`tag'
        }
    }
}
file close `h'
