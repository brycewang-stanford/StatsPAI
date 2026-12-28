* 90% and 99% intervals of panel and IV fits, for sp.panel / sp.iv / sp.ivreg
* (alpha = 0.1 and 0.01). Stata 18. Run from this directory:
*   stata -b do _generate_level90_Stata.do
version 18
clear all
import delimited using level90_panel.csv, clear asdouble
xtset i t
file open refs using level90_Stata.csv, write replace text
file write refs "case,low90,high90,low99,high99" _n
program writelimits
    args handle name term cmd
    foreach l in 90 99 {
        local c = subinstr("`cmd'", "@", "level(`l')", 1)
        quietly `c'
        matrix T = r(table)
        local lo`l' = trim(string(T["ll", "`term'"], "%21.17g"))
        local hi`l' = trim(string(T["ul", "`term'"], "%21.17g"))
    }
    file write `handle' "`name',`lo90',`hi90',`lo99',`hi99'" _n
end
writelimits refs panel_fe x "xtreg y x, fe @"
writelimits refs panel_re x "xtreg y x, re @"
writelimits refs panel_be x "xtreg y x, be @"
writelimits refs panel_fe_cluster x "xtreg y x, fe vce(cluster i) @"
writelimits refs panel_pooled x "regress y x, @"
writelimits refs panel_fd D.x "regress d.y d.x, nocons @"
writelimits refs iv_2sls x "ivregress 2sls y w (x = z1 z2), small @"
writelimits refs iv_2sls_normal x "ivregress 2sls y w (x = z1 z2), @"
writelimits refs iv_2sls_hc1 x "ivregress 2sls y w (x = z1 z2), small vce(robust) @"
writelimits refs iv_liml x "ivregress liml y w (x = z1 z2), small @"
writelimits refs iv_gmm x "ivregress gmm y w (x = z1 z2), @"
file close refs
