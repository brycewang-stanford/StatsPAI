* Reference numbers for tests/reference_parity/test_local_iv_parity.py.
* Stata 18 MP, mtefe 20190513 (Stata Journal 18-1).
* Run in this folder: stata-mp -b do _generate_local_iv_mte_Stata.do
version 18
set processors 2
which mtefe
import delimited using local_iv_mte.csv, clear asdouble
file open out using local_iv_mte_Stata.csv, write replace text
file write out "spec,stat,name,value,se" _n

capture program drop dump
program define dump
    args spec
    matrix b = e(b)
    local names : colfullnames b
    capture matrix V = e(V)
    local hasV = _rc == 0
    forvalues i = 1/`=colsof(b)' {
        local nm : word `i' of `names'
        file write out "`spec',b,`nm'," %21.15g (b[1, `i']) ","
        if `hasV' file write out %21.15g (sqrt(V[`i', `i']))
        file write out _n
    }
    foreach M in support weightsmprte2 {
        if "`M'" == "weightsmprte2" & "`spec'" != "semi" continue
        matrix T = e(`M')
        forvalues i = 1/`=rowsof(T)' {
            file write out "`spec',`M',`i'," %21.15g (T[`i', 1]) "," _n
        }
    }
    foreach s in p_X p_U {
        if "`e(`s')'" != "" file write out "`spec',`s',," %21.15g (`e(`s')') "," _n
    }
end

local eq y x w (d = z)
mtefe `eq', noplot prte(prnew)
dump normal
mtefe `eq', noplot prte(prnew) vce(robust)
dump normal_robust
mtefe y x (d = z w), noplot vce(cluster g)
dump normal_cluster
mtefe `eq', noplot prte(prnew) polynomial(2)
dump polynomial2
mtefe `eq', noplot prte(prnew) polynomial(1) vce(robust) link(logit)
dump logit
mtefe `eq', noplot prte(prnew) polynomial(1) link(lpm)
dump linear
mtefe `eq', noplot prte(prnew) semiparametric
dump semi
mtefe `eq', noplot prte(prnew) semiparametric norescale ybwidth(.3) xbwidth(.2)
dump semi_bw
mtefe `eq', noplot prte(prnew) semiparametric kernel(gaussian) degree(3)
dump semi_gauss
file close out
