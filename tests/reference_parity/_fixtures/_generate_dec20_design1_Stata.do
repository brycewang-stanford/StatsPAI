* Stata references of test_dec20_design1_parity.py (sp.nnest, sp.levpredict).
*
*   cd tests/reference_parity/_fixtures
*   /Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do _generate_dec20_design1_Stata.do
*
* Reads dec20_design1_postest.csv and writes dec20_design1_Stata.json.
* Stata 18 MP; nnest and levpredict from SSC, installed into a private ado
* directory (never the user's PLUS):
*   net set ado "~/.statspai-ado-pc-design1"
*   ssc install nnest
*   ssc install levpredict
clear all
set more off
set type double
adopath ++ "~/.statspai-ado-pc-design1"
import delimited "dec20_design1_postest.csv", clear asdouble

tempname fh
file open `fh' using "dec20_design1_Stata.json", write replace text
file write `fh' "{" _n
file write `fh' `"  "stata_version": "`c(stata_version)'","' _n
foreach p in nnest levpredict {
    quietly findfile `p'.ado
    file open src using "`r(fn)'", read text
    file read src line
    local found 0
    while r(eof) == 0 & `found' == 0 {
        if strpos(`"`line'"', "*!") == 1 {
            local v = subinstr(`"`line'"', `"""', "'", .)
            local found 1
        }
        file read src line
    }
    file close src
    file write `fh' `"  "`p'_ado": "`v'","' _n
}

* --- nnest: J test and Cox-Pesaran test, both directions ------------------
quietly regress ly x1 x2
nnest z1 z2
foreach s in nobsm1 tcm1 tcm2 tsigm1 tsigm2 qm1 qm2 qsigm1 qsigm2 {
    file write `fh' `"  "nnest_`s'": "' %24.17e (r(`s')) "," _n
}

* --- levpredict: normal-theory and Duan smearing --------------------------
quietly regress ly x1 x2
levpredict lev_normal
levpredict lev_duan, duan
quietly predict double xb, xb
foreach v in lev_normal lev_duan {
    quietly summarize `v'
    file write `fh' `"  "`v'_mean": "' %24.17e (r(mean)) "," _n
    file write `fh' `"  "`v'_first": "' %24.17e (`v'[1]) "," _n
    file write `fh' `"  "`v'_last": "' %24.17e (`v'[_N]) "," _n
    * the retransformation factor: level prediction over exp(xb), constant
    quietly generate double f_`v' = `v' / exp(xb)
    quietly summarize f_`v'
    file write `fh' `"  "`v'_factor_min": "' %24.17e (r(min)) "," _n
    file write `fh' `"  "`v'_factor_max": "' %24.17e (r(max)) "," _n
}
file write `fh' `"  "rmse": "' %24.17e (e(rmse)) "," _n
file write `fh' `"  "n": "' %9.0f (e(N)) _n
file write `fh' "}" _n
file close `fh'
