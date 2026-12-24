* Writer shared by the side_s2 do-files. $S2H is an open csv handle.
*   put key expression      one line, 17 significant digits
*   putm key matrix         every element, key[i;j]
*   pute key names...       e(name) for each name; putr the same for r()
capture program drop put
program define put
    gettoken key exp : 0
    file write $S2H `"`key',"' %24.16e (`exp') _n
end
capture program drop putm
program define putm
    args key M
    tempname A
    matrix `A' = `M'
    forvalues i = 1/`=rowsof(`A')' {
        forvalues j = 1/`=colsof(`A')' {
            file write $S2H `"`key'[`i';`j'],"' %24.16e (`A'[`i',`j']) _n
        }
    }
end
capture program drop pute
program define pute
    gettoken key names : 0
    foreach n of local names {
        file write $S2H `"`key'.`n',"' %24.16e (e(`n')) _n
    }
end
capture program drop putr
program define putr
    gettoken key names : 0
    foreach n of local names {
        file write $S2H `"`key'.`n',"' %24.16e (r(`n')) _n
    }
end
* e(b), its delta-method table: b, se, stat, p, lower, upper by column
capture program drop putt
program define putt
    args key
    tempname T
    matrix `T' = r(table)
    matrix `T' = `T'[1..6, 1...]
    putm `key' `T'
end
