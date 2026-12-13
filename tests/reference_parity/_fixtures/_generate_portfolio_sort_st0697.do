* Output of the community command `portfolio` (Zhu and Yang, Stata Journal
* 22(4), 2022) for sp.portfolio_sort.
*   stata-mp -b do _generate_portfolio_sort_st0697.do <PLUS folder>
* The folder receives the command and its dependencies:
*   net install st0697, from(http://www.stata-journal.com/software/sj22-4)
*   ssc install astile / asgen / gtools
* Only the command's output is used; its source was not read.
version 18
args plus
clear all
set type double
sysdir set PLUS "`plus'"
mata: mata mlib index
import delimited using portfolio_sort_data.csv, clear asdouble
xtset id month
tempname out
file open `out' using portfolio_sort_st0697.csv, write replace
file write `out' "run,row,col,value" _n
program define dump
    args handle run
    matrix A = r(result)
    forvalues i = 1/`=rowsof(A)' {
        forvalues j = 1/`=colsof(A)' {
            file write `handle' "`run',`i',`j'," %24.17g (A[`i',`j']) _n
        }
    }
end
portfolio ret, groupby(month signal) nq(10) lag(6)
dump `out' uni_ew
portfolio ret mkt smb, groupby(month signal) nq(10) w(size) lag(6)
dump `out' uni_vw_alpha
portfolio ret, groupby(month signal) nq(5) cv(size) cvnq(5) lag(6)
dump `out' dep_ew
portfolio ret, groupby(month signal) nq(5) cv(size) cvnq(2) ind lag(6)
dump `out' ind_ew
file close `out'
