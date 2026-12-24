* Writer shared by the side_s4 do-files: put "key" expression appends a line
* with 17 significant digits to the csv opened by the caller as $S4H.
capture program drop put
program define put
    gettoken key exp : 0
    file write $S4H `"`key',"' %24.16e (`exp') _n
end
capture program drop putm
program define putm   // putm key matrix : every element, row by row
    args key M
    forvalues i = 1/`=rowsof(`M')' {
        forvalues j = 1/`=colsof(`M')' {
            file write $S4H `"`key'[`i';`j'],"' %24.16e (`M'[`i',`j']) _n
        }
    }
end
