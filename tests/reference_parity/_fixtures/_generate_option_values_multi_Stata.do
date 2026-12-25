* Stata 18: k-nearest-neighbour classification with every ties() rule, the
* reference of sp.discrim(method="knn", ties=). Data written here on a coarse
* grid, so that tied posteriors and tied distances occur.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_option_values_multi_Stata.do
version 18
clear all
set seed 20261225
set obs 90
gen byte g = 1 + mod(_n, 3)
gen double u = round(rnormal(0.6 * g, 1.2), 0.25)
gen double v = round(rnormal(-0.5 * g, 1.2), 0.25)
foreach k in 2 4 {
    discrim knn u v, group(g) k(`k') priors(equal)
    foreach t in missing first nearest {
        predict byte c`k'_`t', classification ties(`t')
        predict byte l`k'_`t', looclass ties(`t')
    }
}
discrim knn u v, group(g) k(4) priors(0.5, 0.3, 0.2)
predict double pr*, pr
predict double loo*, loopr
format pr* loo* %21.17g
export delimited using option_values_multi_Stata.csv, replace datafmt
