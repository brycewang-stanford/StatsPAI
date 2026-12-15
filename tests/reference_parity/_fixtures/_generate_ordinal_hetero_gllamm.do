* gllamm reference for sp.meologit / sp.meoprobit with scale_covariates= and
* threshold_covariates=. Reads glmm_multilevel_data.csv, writes
* ordinal_hetero_gllamm.json. gllamm (version 2.3.20) comes from SSC; it is installed into a
* scratch directory given as the first argument:
*   stata-mp -b do _generate_ordinal_hetero_gllamm.do /tmp/gllamm_ado
version 18
clear all
set more off
set processors 2
set type double
sysdir set PLUS "`1'"
capture which gllamm
if _rc ssc install gllamm
import delimited using "glmm_multilevel_data.csv", clear asdouble
tempname fh
file open `fh' using "ordinal_hetero_gllamm.json", write replace text
global FH `fh'
file write $FH "{"  _n `""_stata_version": "`c(stata_version)'""'

capture program drop gout
program define gout
    gettoken spec 0 : 0
    display _n(2) "=== `spec': `0'"
    gllamm `0' i(cl) family(binomial) adapt nip(25)
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = colsof(`b')
    file write $FH "," _n `""`spec'": {"ll": "' %23.16e (e(ll)) `", "cmd": "gllamm `0'""'
    foreach w in b se {
        file write $FH `", "`w'": {"'
        forvalues j = 1/`k' {
            local nm : word `j' of `names'
            local sep = cond(`j' < `k', ", ", "")
            if "`w'" == "b"  file write $FH `""`nm'": "' %23.16e (`b'[1,`j']) "`sep'"
            if "`w'" == "se" file write $FH `""`nm'": "' %23.16e (sqrt(`V'[`j',`j'])) "`sep'"
        }
        file write $FH "}"
    }
    file write $FH "}"
end
eq het: w
eq thr: grp
gout scale_probit yop x grp, link(soprobit) s(het)
gout scale_probit_robust yop x grp, link(soprobit) s(het) robust
gout scale_thresh_probit yop x, link(soprobit) s(het) thresh(thr)
gout scale_thresh_probit_robust yop x, link(soprobit) s(het) thresh(thr) robust
file write $FH _n "}" _n
file close $FH
