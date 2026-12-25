* Option values of the post-estimation functions
* (test_option_values_post_Stata_parity.py). Stata 18 MP, spost13_ado.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_option_values_post_Stata.do
version 18
clear all
set processors 2
set type double
tempname h
file open `h' using option_values_post_Stata.csv, write replace
file write `h' "tag|term|est|se" _n
capture program drop put
program put                       // tag, matrices b and V of r()
    args h tag
    matrix b = r(b)
    matrix V = r(V)
    local names : colfullnames b
    forvalues j = 1/`=colsof(b)' {
        local t : word `j' of `names'
        file write `h' "`tag'|`t'|" %21.0g (b[1,`j']) "|" %21.0g (sqrt(V[`j',`j'])) _n
    }
end
local tight "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-13)"

* ---- margins(predict = "xbsel" | "xb" | "count") -----------------------------
import delimited using option_values_post_data.csv, asdouble clear
quietly heckman yh x1 x2 g2 g3, select(s = z x1) `tight'
quietly margins, dydx(*) predict(xbsel)
put `h' heckman_xbsel
quietly heckprobit ybh x1 x2 g2 g3, select(s = z x1) `tight'
foreach p in xbsel xb {
    quietly margins, dydx(*) predict(`p')
    put `h' heckprobit_`p'
}
* ---- contrasts of the margins of a logit, two factors -----------------------
quietly logit yb i.g##i.h x1, `tight'
foreach a in r a ar g gw p {
    quietly margins `a'.g
    put `h' `a'_g
}
foreach ab in "r r" "a r" "ar a" "g gw" "r p" {
    gettoken a b : ab
    local b = trim("`b'")
    quietly margins `a'.g#`b'.h
    put `h' `a'_`b'
}
quietly margins rb3.g#r.h
put `h' rb3_r
* ---- mlogtest, set() ----------------------------------------------------------
quietly mlogit ym x1 x2 g2 g3, base(0) `tight'
foreach t in lr wald {
    quietly mlogtest, `t' set(x1 x2 \ g2 g3)
    matrix T = r(`t')
    if "`t'" == "lr" matrix T = r(lrtest)
    local names : rownames T
    forvalues i = 1/`=rowsof(T)' {
        local n : word `i' of `names'
        file write `h' "mlog_`t'|`n'|" %21.0g (T[`i',1]) "|" %21.0g (T[`i',2]) _n
    }
}
* the same likelihood ratios with the smaller models run to convergence
scalar full = e(ll)
foreach drop in "x1 x2" "g2 g3" {
    local all "x1 x2 g2 g3"
    local keep : list all - drop
    quietly mlogit ym `keep', base(0) `tight'
    local n = subinstr("`drop'", " ", "_", .)
    file write `h' "mlog_lrtight|`n'|" %21.0g (2 * (full - e(ll))) "|4" _n
}
* ---- the count part of zero-inflated models -----------------------------------
import delimited using ldv_margins_counts.csv, asdouble clear
quietly zip y x i.f i.g, inflate(z) `tight'
quietly margins, expression(exp(predict(xb)))
put `h' zip_count
quietly margins, dydx(x) expression(exp(predict(xb)))
put `h' zip_count_dx
quietly zinb y x i.f i.g, inflate(z) `tight'
quietly margins, expression(exp(predict(xb)))
put `h' zinb_count
quietly margins, dydx(x) expression(exp(predict(xb)))
put `h' zinb_count_dx
* ---- mchange after a survival model ------------------------------------------
import delimited using ldv_margins_durations.csv, asdouble clear
quietly summarize x
scalar sdx = r(sd)
stset t, failure(died)
quietly streg x i.f, distribution(weibull) time `tight'
foreach p in "mean time" "median time" {
    local n = substr("`p'", 1, 4)
    quietly margins, predict(`p') at(x = generate(x)) at(x = generate(x + 1)) contrast(atcontrast(r))
    put `h' `n'_one
    quietly margins, predict(`p') at(x = generate(x)) at(x = generate(x + sdx)) contrast(atcontrast(r))
    put `h' `n'_sd
    quietly margins, predict(`p') at(x = 0) at(x = 1) contrast(atcontrast(r))
    put `h' `n'_binary
    quietly margins, predict(`p') dydx(x)
    put `h' `n'_marginal
}
file close `h'
