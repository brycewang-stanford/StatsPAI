* Stata 18 reference values for sp.lasso_linear and for sp.rlasso with
* proportional columns. Run in this folder after _generate_stata_lasso.py:
*   stata-mp -b do _generate_stata_lasso.do
* Writes stata_lasso.csv: design, spec, quantity, name, value (%21x, exact).
version 18
set processors 2
capture program drop putmat
program putmat
    args d s q mat
    tempname M
    matrix `M' = `mat'
    local nm : colnames `M'
    forvalues j = 1/`=colsof(`M')' {
        local v : word `j' of `nm'
        file write f "`d',`s',`q',`v'," %21x (`M'[1,`j']) _n
    }
end
program putsel
    args d s
    file write f "`d',`s',lambda,," %21x (e(lambda_sel)) _n
    putmat `d' `s' std e(b_standardized)
    putmat `d' `s' b e(b)
    putmat `d' `s' post e(b_postselection)
end
file open f using stata_lasso.csv, write replace
file write f "design,spec,quantity,name,value" _n
file write f "meta,meta,stata,," %21x (c(stata_version)) _n
foreach d in a b c {
    import delimited using stata_lasso_`d'.csv, clear asdouble
    local z
    if "`d'" == "b" local z (z1 z2 z3)
    lasso linear y `z' x*, selection(plugin) tolerance(1e-13)
    putsel `d' plugin
    lasso linear y `z' x*, selection(plugin, homoskedastic) tolerance(1e-13)
    putsel `d' homoskedastic
    lasso linear y `z' x*, selection(bic) tolerance(1e-13)
    putsel `d' bic
    file write f "`d',bic,bic_min,," %21x (e(bic_min)) _n
    lasso linear y `z' x*, selection(none) tolerance(1e-13)
    lassoknots, alllambdas
    matrix K = r(table)
    forvalues i = 1/`=rowsof(K)' {
        local id = K[`i',1]
        file write f "`d',none,lambda,`id'," %21x (K[`i',2]) _n
        file write f "`d',none,nonzero,`id'," %21x (K[`i',3]) _n
        file write f "`d',none,r2,`id'," %21x (K[`i',4]) _n
    }
    foreach l in 3 12 25 {
        lassoselect id = `l'
        putsel `d' id`l'
    }
    lassoselect lambda = 0.2
    putsel `d' near02
}
* lassopack rlasso with proportional columns: the lasso solution is not unique
import delimited using stata_lasso_a.csv, clear asdouble
generate double x16 = 2*x1
generate double x17 = -x4
generate double x18 = x7/10
rlasso y x*, robust lassopsi
putmat a rlasso_lassopsi lasso e(beta)
file write f "a,rlasso_lassopsi,lambda0,," %21x (e(lambda0)) _n
rlasso y x*, robust
putmat a rlasso lasso e(beta)
file close f
