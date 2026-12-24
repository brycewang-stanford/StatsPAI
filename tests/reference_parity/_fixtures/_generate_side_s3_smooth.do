* ---------------------------------------------------------------------------
* Stata side of sp.isotonic, sp.loess, sp.npdensity, sp.npcdensity,
* sp.smooth_coef, sp.custom_family and sp.custom_link (first compared with R
* stats, np and glm).
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_smooth.do
*
* from the repository root. Needs irax, kdens and moremata (SSC), kcdf (Stata
* Journal st0404) and vc_reg (Stata Journal st0613).
* ---------------------------------------------------------------------------
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen side_s3_smooth_Stata.csv

* ----- isotonic --------------------------------------------------------------
import delimited using "$SIDE_FIX/np_semi_data.csv", clear asdouble varnames(1)
generate double xr = round(a, 0.5)
foreach x in a xr {
    irax y `x', generate(up_`x') nograph
    putvar iso.up.`x' up_`x'
    irax y `x', generate(dn_`x') nograph reverse
    putvar iso.down.`x' dn_`x'
}

* ----- lowess without its robustness step ------------------------------------
import delimited using "$SIDE_FIX/smooth_basis_data.csv", clear asdouble varnames(1)
sort x
putvar lowess.x x
foreach bw in 0.3 0.6 {
    local s = cond(`bw' == 0.3, "a", "b")
    lowess y x, bwidth(`bw') generate(l1`s') nograph
    lowess y x, bwidth(`bw') generate(l0`s') nograph mean
    putvar lowess.`s'.1 l1`s'
    putvar lowess.`s'.0 l0`s'
}
* the nearest-neighbour local quadratic, one weighted regression per point:
* q = int(n*span) neighbours, tricube weights of the distance over the q-th
foreach deg in 1 2 {
    local j = 0
    foreach x0 in 0.7 2.2 5.1 {
        local ++j
        generate double u = abs(x - `x0')
        sort u
        generate double w0 = (1 - (u/u[60])^3)^3 if u < u[60]
        generate double c = x - `x0'
        local rhs = cond(`deg' == 1, "c", "c c.c#c.c")
        regress y `rhs' [aw = w0]
        put loess.`deg'.`j' _b[_cons]
        drop u w0 c
    }
}

* ----- densities -------------------------------------------------------------
import delimited using "$SIDE_FIX/np_kernel_data.csv", clear asdouble varnames(1)
generate double at = -2 + 0.4*(_n - 1) if _n <= 11
kdensity a, kernel(gaussian) bwidth(0.45) at(at) generate(f1) nograph
kdens a, kernel(gaussian) bw(0.45) exact at(at) generate(f2) variance(v2) nograph
* jackknife standard error of kdensity itself (that of kdens stops with a
* conformability error)
capture program drop kdat
program define kdat, rclass
    syntax [if]
    tempvar g f
    generate double `g' = -2 + 0.4*(_n - 1) if _n <= 11
    kdensity a `if', kernel(gaussian) bwidth(0.45) at(`g') generate(`f') nograph
    count `if'
    return scalar N = r(N)
    forvalues i = 1/11 {
        return scalar f`i' = `f'[`i']
    }
end
local out
forvalues i = 1/11 {
    local out `out' r(f`i')
}
jackknife `out', rclass nodots double: kdat
matrix J = e(V)
kcdf a, kernel(gaussian) method(None) bandwidth(0.45) at(at) generate(F1) noplot noprint
kdensity a, kernel(epanechnikov) bwidth(0.45) at(at) generate(f3) nograph
kdensity a, kernel(epan2) bwidth(0.45) at(at) generate(f5) nograph
forvalues i = 1/11 {
    put dens.f.`i' f1[`i']
    put dens.f2.`i' f2[`i']
    put dens.se.`i' sqrt(v2[`i'])
    put dens.se_jack.`i' sqrt(J[`i',`i'])
    put dens.F.`i' F1[`i']
    put dens.epan.`i' f3[`i']
    put dens.epan2.`i' f5[`i']
}
* joint density of a and b at (at, b0): the kernel of b as weight
foreach b0 in -0.5 1.2 {
    local s = cond(`b0' < 0, "lo", "hi")
    generate double wb = normalden((b - `b0')/0.7)/0.7
    summarize wb, meanonly
    local fb = r(mean)
    kdensity a [aw = wb], kernel(gaussian) bwidth(0.45) at(at) generate(fj) nograph
    kdensity y [aw = wb], kernel(gaussian) bwidth(0.6) at(at) generate(fc) nograph
    forvalues i = 1/11 {
        put joint.`s'.`i' `fb'*fj[`i']
        put cond.`s'.`i' fc[`i']
        generate double Phi = normal((at[`i'] - y)/0.6)
        generate double phi = normalden((at[`i'] - y)/0.6)/0.6
        mean Phi [pw = wb]
        putbse condcdf.`s'.`i'
        gmm (Phi - {m}) [pw = wb], onestep winitial(identity)
        putbse condcdf_gmm.`s'.`i'
        mean phi [pw = wb]
        putbse condmean.`s'.`i'
        gmm (phi - {m}) [pw = wb], onestep winitial(identity)
        putbse condmean_gmm.`s'.`i'
        drop Phi phi
    }
    drop wb fj fc
}

* ----- varying coefficients --------------------------------------------------
import delimited using "$SIDE_FIX/np_kernel_data.csv", clear asdouble varnames(1)
vc_predict y b, vcoeff(a) bw(0.6) kernel(gaussian) looe(lo)
vc_predict y b, vcoeff(a) bw(0.6) kernel(gaussian) lvrg(lv) yhat(yh)
* res() is stored as float and cannot be asked for together with looe()
generate double rs = lo*(1 - lv)
putvar vc.looe lo
putvar vc.fitted yh
local j = 0
foreach z0 in -0.8 0.1 1.3 {
    local ++j
    foreach v in "robust" "hc2" "hc3" {
        vc_reg y b, vcoeff(a) bw(0.6) kernel(gaussian) klist(`z0') `v'
        putbse vc.local.`v'.`j'
        vc_preg y b, vcoeff(a) bw(0.6) kernel(gaussian) klist(`z0') `v' ///
            err(rs) lev(lv)
        putbse vc.full.`v'.`j'
    }
}

* ----- glm with a family and a link of the user ------------------------------
* V(mu) = mu^1.5 on y > 0, and V(mu) = (mu*(1-mu))^2 (Wedderburn)
capture program drop s3_v15
program define s3_v15
    args todo eta mu return
    if `todo' == -1 {
        global SGLM_vt "mu to the 1.5"
        global SGLM_vf "u^1.5"
        global SGLM_mu "glim_mu 0 ."
        exit
    }
    if `todo' == 0 {
        generate double `eta' = ln(`mu')
        exit
    }
    if `todo' == 1 {
        generate double `return' = `mu'^1.5
        exit
    }
    if `todo' == 2 {
        generate double `return' = 1.5*sqrt(`mu')
        exit
    }
    if `todo' == 3 {
        local y "$SGLM_y"
        if "`y'" == "" {
            local y "`e(depvar)'"
        }
        generate double `return' = ///
            2*(`y'*2*(`mu'^-0.5 - `y'^-0.5) - 2*(`y'^0.5 - `mu'^0.5))
        exit
    }
    if `todo' == 5 {
        generate double `return' = 0
        exit
    }
    error 198
end
capture program drop s3_wed
program define s3_wed
    args todo eta mu return
    if `todo' == -1 {
        global SGLM_vt "Wedderburn"
        global SGLM_vf "u^2*(1-u)^2"
        global SGLM_mu "glim_mu 0 1"
        exit
    }
    if `todo' == 0 {
        generate double `eta' = logit(`mu')
        exit
    }
    if `todo' == 1 {
        generate double `return' = (`mu'*(1 - `mu'))^2
        exit
    }
    if `todo' == 2 {
        generate double `return' = 2*`mu'*(1 - `mu')*(1 - 2*`mu')
        exit
    }
    if `todo' == 3 {
        local y "$SGLM_y"
        if "`y'" == "" {
            local y "`e(depvar)'"
        }
        foreach t in y mu {
            tempvar A`t' B`t'
            generate double `A`t'' = 2*logit(``t'') + (2*``t'' - 1)/(``t''*(1 - ``t''))
            generate double `B`t'' = logit(``t'') + 1/(1 - ``t'')
        }
        generate double `return' = 2*(`y'*(`Ay' - `Amu') - (`By' - `Bmu'))
        exit
    }
    if `todo' == 5 {
        generate double `return' = 0
        exit
    }
    error 198
end
* eta = 3*sqrt(mu)
capture program drop s3_root
program define s3_root
    args todo eta mu return
    if `todo' == -1 {
        global SGLM_lt "3 root"
        global SGLM_lf "3*sqrt(u)"
        exit
    }
    if `todo' == 0 {
        generate double `eta' = 3*sqrt(`mu')
        exit
    }
    if `todo' == 1 {
        generate double `mu' = (`eta'/3)^2
        exit
    }
    if `todo' == 2 {
        generate double `return' = 2*`eta'/9
        exit
    }
    if `todo' == 3 {
        generate double `return' = 2/9
        exit
    }
    error 198
end
import delimited using "$SIDE_FIX/b7_glm_tweedie_data.csv", clear asdouble varnames(1)
generate double up = tw + 0.5
generate cl = mod(_n, 20)
capture program drop putglm
program define putglm
    args key
    putbse `key'
    put `key'.deviance e(deviance)
    put `key'.pearson e(deviance_p)
    put `key'.dispers e(dispers_p)
end
local tight irls ltolerance(1e-14) iterate(500)
glm up x1 x2, family(s3_v15) link(log) `tight' scale(x2)
putglm glm.v15
glm up x1 x2, family(s3_v15) link(log) `tight' scale(1)
putglm glm.v15_one
glm up x1 x2, family(s3_v15) link(log) `tight' vce(robust)
putglm glm.v15_rob
glm up x1 x2, family(s3_v15) link(log) `tight' vce(cluster cl)
putglm glm.v15_cl
glm prop x1 x2, family(s3_wed) link(logit) `tight' scale(x2)
putglm glm.wed
glm up x1 x2, family(s3_v15) link(s3_root) `tight' scale(x2)
putglm glm.both
glm wt x1 x2, family(poisson) link(s3_root) `tight' scale(1)
putglm glm.pois_root
local ml tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
glm wt x1 x2, family(poisson) link(s3_root) `ml'
putglm glm.pois_root_oim
put glm.pois_root_oim.ll e(ll)
glm wt x1 x2, family(poisson) link(s3_root) `ml' vce(robust)
putglm glm.pois_root_rob

file close fh
