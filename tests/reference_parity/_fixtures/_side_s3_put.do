* Shared by the _generate_side_s3_*.do scripts: open a "key,value" file and
* write one number per line as %23.16e (17 significant digits). Needs the
* fixtures directory in the global SIDE_FIX.
version 18
set more off
set type double
set processors 1

capture program drop putopen
program define putopen
    args file
    capture file close fh
    file open fh using "$SIDE_FIX/`file'", write replace text
    file write fh "key,value" _n
end

capture program drop put
program define put
    args key val
    file write fh "`key'," %23.16e (`val') _n
end

* coefficients and standard errors of the last estimation, by position
capture program drop putbse
program define putbse
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local k = colsof(`b')
    forvalues j = 1/`k' {
        put `key'.b.`j' `b'[1,`j']
        put `key'.se.`j' sqrt(`V'[`j',`j'])
    }
end

capture program drop putmat
program define putmat
    args key m
    local r = rowsof(`m')
    local c = colsof(`m')
    forvalues i = 1/`r' {
        forvalues j = 1/`c' {
            put `key'.`i'.`j' `m'[`i',`j']
        }
    }
end

* a variable, one line per observation
capture program drop putvar
program define putvar
    args key v
    forvalues i = 1/`=_N' {
        put `key'.`i' `v'[`i']
    }
end
