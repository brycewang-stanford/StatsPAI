* Stata 18 reference for sp.gformula_survival: Programs 17.2-17.4 of Hernan
* and Robins, What If, on NHEFS (gformula_survival_data.csv), with predict
* double (the book's chapter17.do stores float predictions) and nlcom for
* the cluster-robust delta-method standard errors at 24 months.
*   cd tests/reference_parity/_fixtures
*   /Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do _generate_gformula_survival_Stata.do
* Writes gformula_survival_Stata.json (17 significant digits).
clear all
set type double
set maxvar 10000
import delimited using "gformula_survival_data.csv", clear case(preserve)
global X "sex race c.age c.age#c.age ib1.education c.smokeintensity c.smokeintensity#c.smokeintensity c.smokeyrs c.smokeyrs#c.smokeyrs ib0.exercise ib0.active c.wt71 c.wt71#c.wt71"

* stabilised IP weights (Program 17.3)
logit qsmk $X
predict double pd, pr
summarize qsmk, meanonly
gen double sw = cond(qsmk == 1, r(mean) / pd, (1 - r(mean)) / (1 - pd))

gen double survtime = cond(death == 1, (yrdth - 83) * 12 + modth, 120)
tempfile person
save `person'

* person-time
gen time = 0
expand survtime if time == 0
bysort seqn: replace time = _n - 1
gen event = (time == survtime - 1 & death == 1)
gen double t2 = time * time
gen double qt = qsmk * time
gen double qt2 = qsmk * t2
count
local npt = r(N)
count if event == 1
local nev = r(N)
tempfile pt
save `pt'

* nlcom expressions for S0(24), S1(24): prod_{k=0}^{23} (1 - h_k)
local e0 "0"
local e1 "0"
forvalues k = 0/23 {
    local k2 = `k' * `k'
    local e0 "`e0' + ln(invlogit(-(_b[_cons] + _b[time]*`k' + _b[t2]*`k2')))"
    local e1 "`e1' + ln(invlogit(-(_b[_cons] + _b[qsmk] + (_b[time] + _b[qt])*`k' + (_b[t2] + _b[qt2])*`k2')))"
}

tempname fh
file open `fh' using "gformula_survival_Stata.json", write replace text
file write `fh' "{" _n
file write `fh' `"  "meta": {"stata": "`c(stata_version)'", "n_person_time": `npt', "n_events": `nev'},"' _n

program define curves
    * survival at 24 and 120 months by arm from the current logit, no covariates
    args fh
    forvalues a = 0/1 {
        preserve
        clear
        set obs 120
        gen time = _n - 1
        gen double t2 = time * time
        gen qsmk = `a'
        gen double qt = qsmk * time
        gen double qt2 = qsmk * t2
        predict double h, pr
        gen double s = exp(sum(ln(1 - h)))
        file write `fh' `"    "S`a'_24": "' %24.16e (s[24]) `", "S`a'_120": "' %24.16e (s[120]) "," _n
        restore
    }
end

* Program 17.2
logit event qsmk qt qt2 time t2, vce(cluster seqn)
file write `fh' `"  "p17_2": {"' _n
curves `fh'
nlcom (S0: exp(`e0')) (S1: exp(`e1')) (diff: exp(`e1') - exp(`e0'))
matrix b = r(b)
matrix V = r(V)
file write `fh' `"    "diff_24": "' %24.16e (b[1,3]) `", "se_S0_24": "' %24.16e (sqrt(V[1,1])) `", "se_S1_24": "' %24.16e (sqrt(V[2,2])) `", "se_diff_24": "' %24.16e (sqrt(V[3,3])) _n
file write `fh' "  }," _n

* Program 17.3: IP weighted
logit event qsmk qt qt2 time t2 [pw = sw], vce(cluster seqn)
file write `fh' `"  "p17_3": {"' _n
curves `fh'
nlcom (S0: exp(`e0')) (S1: exp(`e1')) (diff: exp(`e1') - exp(`e0'))
matrix b = r(b)
matrix V = r(V)
file write `fh' `"    "diff_24": "' %24.16e (b[1,3]) `", "se_diff_24": "' %24.16e (sqrt(V[3,3])) _n
file write `fh' "  }," _n

* Program 17.4: standardised to the covariates of all persons
logit event qsmk qt qt2 time t2 $X, vce(cluster seqn)
use `person', clear
expand 120
bysort seqn: gen time = _n - 1
gen double t2 = time * time
forvalues a = 0/1 {
    replace qsmk = `a'
    capture drop qt qt2 h s
    gen double qt = qsmk * time
    gen double qt2 = qsmk * t2
    predict double h, pr
    bysort seqn (time): gen double s = exp(sum(ln(1 - h)))
    summarize s if time == 119, meanonly
    local std`a' = r(mean)
}
file write `fh' `"  "p17_4": {"S0_120": "' %24.16e (`std0') `", "S1_120": "' %24.16e (`std1') `", "diff_120": "' %24.16e (`std1' - `std0') "}" _n
file write `fh' "}" _n
file close `fh'
