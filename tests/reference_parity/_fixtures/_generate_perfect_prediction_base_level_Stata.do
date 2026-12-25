* Margins after a logit that leaves out the BASE level of a factor (every
* outcome in level 1 is a success), Stata 18. Run from this folder:
*   stata-mp -b do _generate_perfect_prediction_base_level_Stata.do
* The data were drawn once in Python (500 rows, seed 11) and are kept as a file.
import delimited perfect_prediction_base_level.csv, clear asdouble
tempname f
file open `f' using perfect_prediction_base_level_Stata.csv, write replace
file write `f' "id,b,se" _n
capture program drop put
program put
    args f tag
    matrix T = r(table)
    local names : colnames T
    forvalues j = 1/`=colsof(T)' {
        local nm : word `j' of `names'
        file write `f' "`tag':`nm'," %21.0g (T[1,`j']) "," %21.0g (T[2,`j']) _n
    }
end
logit y i.g x
file write `f' "N," (e(N)) ",0" _n
margins g
put `f' margin
margins r.g
put `f' versus2
margins, at(x = (0 1))
put `f' atx
margins, dydx(x)
put `f' dydx
file close `f'
