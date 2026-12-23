* Reference numbers for test_scope_survival_parity.py (Stata stcox / sts / streg).
* Run in a scratch folder that holds scope_surv_data.csv.
version 18
set processors 2
clear all
set type double
import delimited using scope_surv_data.csv, clear asdouble case(preserve)
tempfile base
save `base'
tempname h
file open `h' using scope_surv_Stata.csv, write replace
file write `h' "case,name,b,se,p,lo,hi" _n
program define wr
    args h case
    matrix T = r(table)
    local cn : colfullnames T
    local j = 0
    foreach c of local cn {
        local ++j
        file write `h' "`case',`c'"
        foreach r in 1 2 4 5 6 {
            file write `h' "," %24.16g (T[`r',`j'])
        }
        file write `h' _n
    }
    file write `h' "`case',_ll," %24.16g (e(ll)) ",,,," _n
end
local tight nolog ltolerance(1e-13) tolerance(1e-12) nrtolerance(1e-12)
foreach en in "" "enter(time entry)" {
    local e = cond("`en'" == "", "noentry", "entry")
    foreach w in none fw pw {
        use `base', clear
        local ww = cond("`w'" == "none", "", cond("`w'" == "fw", "[fw=fw]", "[pw=pw]"))
        stset time `ww', failure(event) `en'
        foreach ties in breslow efron exactp {
            foreach s in "" "strata(st)" {
                local sn = cond("`s'" == "", "nostrata", "strata")
                foreach v in oim robust "cluster cl" {
                    local vn : word 1 of `v'
                    if "`ties'" == "exactp" & ("`vn'" != "oim" | "`w'" != "none") continue
                    if "`w'" == "pw" & ("`vn'" == "oim" | "`ties'" == "efron") continue
                    if "`w'" == "fw" & "`vn'" != "oim" continue
                    capture noisily stcox x1 x2, nohr `ties' `s' vce(`v') `tight'
                    if _rc == 0 wr `h' cox.`ties'.`sn'.`e'.`w'.`vn'
                }
            }
        }
        foreach ds in weibull exponential lognormal loglogistic gompertz ggamma {
            foreach m in time nohr {
                if "`m'" == "nohr" & inlist("`ds'", "lognormal", "loglogistic", "ggamma") continue
                if "`m'" == "time" & "`ds'" == "gompertz" continue
                foreach v in oim robust "cluster cl" {
                    local vn : word 1 of `v'
                    if "`w'" != "none" continue
                    local mm = cond(inlist("`ds'", "lognormal", "loglogistic", "ggamma"), "", "`m'")
                    capture noisily streg x1 x2, d(`ds') `mm' vce(`v') `tight'
                    if _rc == 0 wr `h' streg.`ds'.`m'.`e'.`w'.`vn'
                }
            }
        }
    }
}
use `base', clear
stset time, failure(event)
stcox x1 x2, nohr efron level(90) `tight'
wr `h' cox90.efron.nostrata.noentry.none.oim
file close `h'

* sts: the survivor function with Stata's (log-log) limits
clear
tempfile all
save `all', emptyok
foreach c in plain group entry fw plain90 {
    use `base', clear
    local ww = cond("`c'" == "fw", "[fw=fw]", "")
    local en = cond("`c'" == "entry", "enter(time entry)", "")
    stset time `ww', failure(event) `en'
    local by = cond("`c'" == "group", "by(x2)", "")
    local lv = cond("`c'" == "plain90", "level(90)", "")
    sts generate surv = s se = se(s) lo = lb(s) hi = ub(s), `by' `lv'
    gen group = cond("`c'" == "group", x2, 0)
    gen str8 case = "`c'"
    gen double t = _t
    collapse (firstnm) surv se lo hi, by(case group t)
    append using `all'
    save `all', replace
}
sort case group t
format t surv se lo hi %24.16g
export delimited case group t surv se lo hi using scope_surv_sts_Stata.csv, datafmt replace
