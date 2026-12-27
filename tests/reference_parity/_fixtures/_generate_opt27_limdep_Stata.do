* Limited dependent variable models on awkward data (2026-12-27): weights with
* clusters, offsets, factors with a rare level, a collinear regressor, missing
* values. From the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_limdep_Stata.do
version 18
clear all
set processors 2
set type double
if "$fx" == "" global fx tests/reference_parity/_fixtures
tempname h
file open `h' using "$fx/opt27_limdep_Stata.csv", write replace
file write `h' "key,coef,b,se,p,ll,ul" _n
global H `h'

* every row of the coefficient table of the last fit, then N and e(ll)
program put
    args key
    tempname b V T
    matrix `b' = e(b)
    matrix `V' = e(V)
    capture ereturn display
    capture matrix `T' = r(table)
    local t = !_rc & colsof(`T') == colsof(`b')
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k']))
        if `t' file write $H "," %24.16g (`T'[4,`k']) "," %24.16g (`T'[5,`k']) "," %24.16g (`T'[6,`k']) _n
        else file write $H ",,," _n
    }
    file write $H "`key',N," %24.16g (e(N)) ",,,," _n
    file write $H "`key',loglik," %24.16g (e(ll)) ",,,," _n
end
program fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc',,,," _n
        exit
    }
    put `key'
end
import delimited using "$fx/opt27_limdep_data.csv", clear asdouble
sort row
gen lo = floor(yc)
gen hi = lo + 1
local X c.x1 i.x2 ib2.f
global T tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-12)

* ---------------------------------------------------------------- counts
* the Stata Journal's gpoisson is not installed: its likelihood, by mlexp
gen lnexpo = ln(expo)
foreach u in mu nu {
    local eta = cond("`u'" == "mu", "{xb: x1 x2 f5 f9 _cons}", "{xb:}")
    local `u' exp(`eta' + lnexpo)
}
local d tanh({atanhdelta})
local first (`mu'*(1 - `d'))
local th (`nu'*(1 - `d'))
local gp (ln(`first') + (yp - 1)*ln(`th' + `d'*yp) - `th' - `d'*yp - lnfactorial(yp))
local ok if !missing(yp, x1, expo)
fit gp_rob mlexp (`gp') `ok', from(xb:_cons=0.1 atanhdelta=0.2) vce(robust) $T
fit gp_cl mlexp (`gp') `ok', from(xb:_cons=0.1 atanhdelta=0.2) vce(cluster fir2) $T
fit gp_pw mlexp (`gp') `ok' [pw=pw], from(xb:_cons=0.1 atanhdelta=0.2) $T
fit gp_pwcl mlexp (`gp') `ok' [pw=pw], from(xb:_cons=0.1 atanhdelta=0.2) vce(cluster fir2) $T

fit gp_fw mlexp (`gp') `ok' [fw=fw], from(xb:_cons=0.1 atanhdelta=0.2) $T
fit gp_fwcl mlexp (`gp') `ok' [fw=fw], from(xb:_cons=0.1 atanhdelta=0.2) vce(cluster fir2) $T

local v_oim
local v_rob vce(robust)
local v_cl vce(cluster fir2)
foreach v in oim rob cl {
    local V `v_`v''
    fit gn_`v'_expo gnbreg yn `X', lnalpha(z) exposure(expo) `V' $T
    fit gn_`v'_off gnbreg yn `X', lnalpha(z) offset(off) `V' $T
    fit cp_`v'_expo cpoisson yp `X', ul(5) exposure(expo) `V' $T
    fit cp_`v'_off cpoisson yp `X', ll(1) offset(off) `V' $T
    fit zip_`v' zip yz `X', inflate(z) `V' $T
    fit zinb_`v' zinb yz c.x1 i.x2, inflate(z) `V' $T
    fit tp_`v' tpoisson yp `X' if yp > 0, `V' $T
}
foreach w in "fweight=fw" "pweight=pw" {
    local s = substr("`w'", 1, 2)
    foreach v in "" "vce(cluster fir2)" {
        local c = cond("`v'" == "", "", "cl")
        fit gn_`s'`c' gnbreg yn `X' [`w'], lnalpha(z) exposure(expo) `v' $T
        fit cp_`s'`c' cpoisson yp `X' [`w'], ul(5) offset(off) `v' $T
    }
}
fit gn_x3 gnbreg yn x1 x2 x3, lnalpha(z) $T
fit cp_x3 cpoisson yp x1 x2 x3, ul(5) $T
xtset pid
foreach m in fe re {
    fit xn_`m'_expo xtnbreg yn `X', `m' exposure(expo) $T
    fit xn_`m'_off xtnbreg yn `X', `m' offset(off) $T
    fit xn_`m'_x3 xtnbreg yn x1 x2 x3, `m' $T
}
xtset, clear
fit pp_cl1 ppmlhdfe yp x1 i.x2 [pw=pw], absorb(f) vce(cluster fir2) tolerance(1e-14) itolerance(1e-14)
fit pp_cl2 ppmlhdfe yp x1 i.x2 [pw=pw], absorb(f) vce(cluster fir2 pid) offset(off) tolerance(1e-14) itolerance(1e-14)
fit pp_pw ppmlhdfe yp x1 i.x2 [pw=pw], absorb(f) vce(robust) tolerance(1e-14) itolerance(1e-14)
fit pp_expo ppmlhdfe yp x1 i.x2 [pw=pw], absorb(pid) exposure(expo) vce(robust) tolerance(1e-14) itolerance(1e-14)

* ---------------------------------------------------- binary and ordinal
local v_opg vce(opg)
local R select(bin2 = c.x1 i.x2 c.z)
foreach v in oim rob cl {
    local V `v_`v''
    fit hk_`v' heckman ysel `X', `R' `V' $T
    fit hp_`v' heckprobit osel `X', `R' `V' $T
    fit et_`v' etregress yc c.x1 ib2.f, treat(bin2 = c.x1 c.z) `V' $T
    fit bp_`v' biprobit (bin = `X') (bin2 = c.x1 c.z), `V' $T
    fit hb_`v' hetprobit bin `X', het(c.z) `V' $T
    fit ol_`v' ologit ord `X', `V' $T
    fit op_`v' oprobit ord `X', `V' $T
    fit ml_`v' mlogit cat `X' c.z, baseoutcome(10) `V' $T
    fit sl_`v' slogit cat c.x1 i.x2 c.z, `V' $T
}
foreach w in "fweight=fw" "pweight=pw" {
    local s = substr("`w'", 1, 2)
    foreach v in "" "vce(cluster fir2)" {
        local c = cond("`v'" == "", "", "cl")
        fit hk_`s'`c' heckman ysel `X' [`w'], `R' `v' $T
        fit hp_`s'`c' heckprobit osel `X' [`w'], `R' `v' $T
        foreach m in logit probit cloglog {
            fit `m'_`s'`c' `m' bin `X' [`w'], `v' $T
        }
        fit er_`s'`c' eregress yc `X' [`w'], endogenous(w = c.x1 c.z) `v' $T
        fit ep_`s'`c' eprobit bin `X' [`w'], endogenous(w = c.x1 c.z) `v' $T
        fit eo_`s'`c' eoprobit ord `X' [`w'], endogenous(w = c.x1 c.z) `v' $T
    }
}

* ------------------------- weight zero: single rows, and two whole clusters
foreach v in robust "cluster firm" {
    local s = word("`v'", 1)
    fit nbreg_`s' nbreg yp x1 x2 [pw=pz], vce(`v') $T
    fit cloglog_`s' cloglog bin x1 x2 [pw=pz], vce(`v') $T
    fit ppmlhdfe_`s' ppmlhdfe yp x1 x2 [pw=pz], absorb(f) vce(`v') tolerance(1e-14) itolerance(1e-14)
    fit gnbreg_`s' gnbreg yn x1 x2 [pw=pz], lnalpha(z) vce(`v') $T
    fit cpoisson_`s' cpoisson yp x1 x2 [iw=pz], ul(5) vce(`v') $T
    fit gsem_`s' gsem (yp <- x1 x2 L@1, poisson) (bin <- z L, logit) [pw=pz], vce(`v') tolerance(1e-10) nrtolerance(1e-10)
    fit eregress_`s' eregress yc x1 x2 [pw=pz], endogenous(w = x1 z) vce(`v') $T
    fit eprobit_`s' eprobit bin x1 x2 [pw=pz], extreat(bin2) vce(`v') $T
    fit eoprobit_`s' eoprobit ord x1 x2 [pw=pz], extreat(bin2) vce(`v') $T
    fit eintreg_`s' eintreg lo hi x1 x2 [pw=pz], extreat(bin2) vce(`v') $T
}
* frequency weights: N, the denominator of the BIC, is the sum of the weights
fit gsem_fw gsem (yp <- x1 x2 L@1, poisson) (bin <- z L, logit) [fw=fw], tolerance(1e-10) nrtolerance(1e-10)
* cpoisson, [pweight] vce(cluster): with no censored row it is poisson
fit cp50_cl cpoisson yp x1 x2 [pw=pw], ul(50) vce(cluster fir2) $T
fit cp50_rob cpoisson yp x1 x2 [pw=pw] if !missing(fir2), ul(50) vce(robust) $T
fit po_cl poisson yp x1 x2 [pw=pw] if pw > 0, vce(cluster fir2) $T

* ------------------------------------------ a collinear regressor in the list
fit co_hp heckprobit osel x1 x2 x3, select(bin2 = x1 x2 x3 z) $T
fit co_et etregress yc x1 x2 x3, treat(bin2 = x1 x2 x3 z) $T
fit co_etts etregress yc x1 x2 x3, treat(bin2 = x1 x2 x3 z) twostep
fit co_hb hetprobit bin x1 x2 x3, het(z) $T
fit co_go gologit2 ord x1 x2 x3, $T
fit co_fr fracreg logit u01 x1 x2 x3, $T
fit co_3s reg3 (yc bin2 x1 x2 x3) (cost bin2 x1 x2 x3), exog(z off) endog(bin2)

* the score wild bootstrap: ppmlhdfe has no constrained fit for boottest, so
* poisson with the dummies. 10 clusters: Rademacher weights are enumerated,
* Webb's are drawn
poisson yp x1 z i.f, vce(cluster firm) $T
boottest z, reps(9999) nograph
file write `h' "boot,rademacher,,," %24.16g (r(p)) ",," _n
boottest z, reps(999999) weight(webb) seed(7) nograph
file write `h' "boot,webb,,," %24.16g (r(p)) ",," _n
file close `h'
