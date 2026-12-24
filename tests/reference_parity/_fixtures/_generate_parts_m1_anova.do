* Stata 18 reference for sp.anova with empty cells (partial sums of squares).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_m1_anova.do
version 18
set more off
set type double
local fix "tests/reference_parity/_fixtures"
capture file close fh
file open fh using "`fix'/parts_m1_anova_Stata.csv", write replace text
file write fh "key,value" _n
capture program drop table_of
program define table_of
    args key
    macro shift
    `*'
    local k = 1
    while "`e(term_`k')'" != "" {
        foreach s in ss df F {
            file write fh "`key'.`s'_`k'," %23.16e (e(`s'_`k')) _n
        }
        local ++k
    }
    file write fh "`key'.rss," %23.16e (e(rss)) _n
    file write fh "`key'.df_r," %23.16e (e(df_r)) _n
end
import delimited "`fix'/parts_m1_anova.csv", clear asdouble
table_of two anova y a##b
table_of three anova y a##b##c
table_of ancova anova y a##b##c c.x
table_of slopes anova y a##b c.x b#c.x
table_of weighted anova y a##b [aw=w]
table_of onemargin anova y a#b b
table_of other anova y a##c b
file close fh
