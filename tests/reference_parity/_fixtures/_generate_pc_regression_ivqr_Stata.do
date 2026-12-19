* ---------------------------------------------------------------------------
* Stata 18 reference for sp.ivqreg: -ivqregress iqr-, the inverse quantile
* regression of Chernozhukov and Hansen.
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_pc_regression_ivqr_Stata.do
*
* from the repository root (or pass the fixtures directory as the first
* argument). Reads rd_iv_ivqr.csv (1,500 rows, one endogenous regressor, one
* instrument, one control) and writes pc_regression_ivqr_Stata.csv, one
* "key,value" line per number as %23.16e.
*
* ivqregress iqr searches a grid of values of the endogenous coefficient
* (an initial grid, then an adaptive one inside the dual confidence
* interval) and reports the best grid point, so its estimate is only as
* precise as the grid. Two runs per quantile: the default ngrid(30), and
* ngrid(2001), which takes about two minutes per quantile.
* ---------------------------------------------------------------------------
version 18
set more off
set type double
args fix
if "`fix'" == "" local fix "tests/reference_parity/_fixtures"

capture file close fh
file open fh using "`fix'/pc_regression_ivqr_Stata.csv", write replace text
file write fh "key,value" _n
capture program drop put
program define put
    args key val
    file write fh "`key'," %23.16e (`val') _n
end
put meta.stata_version c(stata_version)

import delimited "`fix'/rd_iv_ivqr.csv", clear asdouble
foreach g in 30 2001 {
    foreach q in 25 50 75 {
        ivqregress iqr y x1 (d = z), quantile(`q') ngrid(`g')
        put ivqr.g`g'.q`q'.b_d _b[d]
        put ivqr.g`g'.q`q'.b_x1 _b[x1]
        put ivqr.g`g'.q`q'.b_cons _b[_cons]
        put ivqr.g`g'.q`q'.se_d _se[d]
        estat dualci
        matrix T = r(table)
        put ivqr.g`g'.q`q'.dual_lo T[5,1]
        put ivqr.g`g'.q`q'.dual_hi T[6,1]
    }
}
file close fh
