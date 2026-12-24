* Stata 18 reference for sp.anova with collinear covariates.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_c1_anova.do
version 18
set processors 1
set type double
local fix "tests/reference_parity/_fixtures"
import delimited "`fix'/parts_m1_anova.csv", clear asdouble
gen double x2 = 2*x
gen double xw = x + w
gen double g = c^2
gen byte ab = (c == 3)
capture file close fh
file open fh using "`fix'/parts_c1_anova_Stata.csv", write replace text
file write fh "key,seq,term,ss,df,F" _n
local n = 0
foreach m in "c c.x c.x2" "c c.x2 c.x" "c c.x c.x2 c.w" "c c.x c.w c.xw" "c c.xw c.x c.w" ///
    "c##c.x c.x2" "c##c.x c#c.x2" "c c.g c.x" "a##b c.x c.x2" "c ab c.x" {
    local ++n
    foreach s in "" "sequential" {
        anova y `m', `s'
        local seq = cond("`s'" == "", 3, 1)
        local k = 1
        while "`e(term_`k')'" != "" {
            local t "`e(term_`k')'"
            file write fh "`n',`seq',`t'," %23.16e (e(ss_`k')) "," (e(df_`k')) "," %23.16e (e(F_`k')) _n
            local ++k
        }
        file write fh "`n',`seq',Residual," %23.16e (e(rss)) "," (e(df_r)) ",." _n
    }
}
file close fh
