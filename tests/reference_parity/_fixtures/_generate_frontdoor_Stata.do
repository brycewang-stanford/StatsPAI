* Stata 18 reference for the continuous-treatment branch of sp.frontdoor /
* sp.front_door: the front-door effect under linear models is the indirect
* effect of d on y through m, which sem reports (estat teffects) and which
* is the product of two regress coefficients.
*   cd tests/reference_parity/_fixtures
*   /Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do _generate_frontdoor_Stata.do
* Writes frontdoor_Stata.json (17 significant digits).
clear all
set type double
import delimited using "frontdoor_data.csv", clear case(preserve)

tempname fh ind
file open `fh' using "frontdoor_Stata.json", write replace text
file write `fh' "{" _n
file write `fh' `"  "meta": {"stata": "`c(stata_version)'", "n": `=_N'},"' _n

* no covariates
sem (m <- d) (y <- m d)
estat teffects
matrix `ind' = r(indirect)
local sem0 = `ind'[1, colnumb(`ind', "y:d")]
regress m d
local b = _b[d]
regress y m d
local t = _b[m]
file write `fh' `"  "plain": {"sem_indirect": "' %24.16e (`sem0') `", "b_m_on_d": "' %24.16e (`b') `", "t_y_on_m": "' %24.16e (`t') "}," _n

* with the covariate in both equations
sem (m <- d x1) (y <- m d x1)
estat teffects
matrix `ind' = r(indirect)
local sem1 = `ind'[1, colnumb(`ind', "y:d")]
regress m d x1
local b = _b[d]
regress y m d x1
local t = _b[m]
file write `fh' `"  "covariate": {"sem_indirect": "' %24.16e (`sem1') `", "b_m_on_d": "' %24.16e (`b') `", "t_y_on_m": "' %24.16e (`t') "}" _n
file write `fh' "}" _n
file close `fh'
