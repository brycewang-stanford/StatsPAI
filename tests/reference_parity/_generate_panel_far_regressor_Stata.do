* Frozen reference: panel estimators with a Unix timestamp regressor (Stata 18).
* Run from the repository root. Every model is fitted on the raw timestamp and
* on stamp - 1.7e9: only the constant depends on the origin. On the raw one
* Stata loses it too: xtreg, re / mle omit it as collinear, the clustered
* standard error of regress is 10 times too large and xtabond2 returns 2e-10.
version 18
import delimited "tests/reference_parity/_fixtures/fixed_effects_far_regressor_data.csv", clear asdouble
xtset unit wave
file open f using "tests/reference_parity/_fixtures/panel_far_regressor_Stata.csv", write replace
file write f "case,origin,term,coef,se" _n
capture program drop put
program define put
    args label origin s prefix
    foreach t in `s' x _cons {
        file write f "`label',`origin',`t'," %21.16g (`prefix'_b[`t']) "," %21.16g (`prefix'_se[`t']) _n
    }
end
foreach origin in raw centred {
    quietly generate double s_`origin' = stamp - cond("`origin'" == "raw", 0, 1.7e9)
    local s s_`origin'
    quietly regress y `s' x
    put "pooled" `origin' `s'
    quietly regress y `s' x, vce(cluster unit)
    put "pooled cluster" `origin' `s'
    quietly xtreg y `s' x, re
    put "re" `origin' `s'
    file write f "re,`origin',sigma_u," %21.16g (e(sigma_u)) ",." _n
    file write f "re,`origin',sigma_e," %21.16g (e(sigma_e)) ",." _n
    quietly xttest0
    file write f "xttest0,`origin',lm," %21.16g (r(lm)) ",." _n
    estimates store re_`origin'
    quietly xtreg y `s' x, re vce(cluster unit)
    put "re cluster" `origin' `s'
    quietly xtreg y `s' x, be
    put "be" `origin' `s'
    quietly xtreg y `s' x, mle
    put "mle" `origin' `s' ""
    file write f "mle,`origin',ll," %21.16g (e(ll)) ",." _n
    quietly xtreg y `s' x, fe
    file write f "fe,`origin',F_u," %21.16g (e(F_f)) ",." _n
    quietly hausman . re_`origin'
    file write f "hausman,`origin',chi2," %21.16g (r(chi2)) ",." _n
    quietly regress D.y D.`s' D.x, noconstant
    foreach t in `s' x {
        file write f "fd,`origin',`t'," %21.16g (_b[D.`t']) "," %21.16g (_se[D.`t']) _n
    }
    capture quietly xtabond2 y L.y `s' x, gmm(L.y, lag(1 3)) iv(`s' x) robust
    if _rc == 0 put "system" `origin' `s'
    else file write f "system,`origin',rc," (_rc) ",." _n
}
file close f
