* optimal_design(design = "cluster" | "individual", n_clusters = , n_arms = )
* (test_option_values_design_R_parity.py). Stata 18.
*   cd tests/reference_parity/_fixtures; stata-mp -b do _generate_option_values_design_Stata.do
version 18
clear all
tempname h
file open `h' using option_values_design_Stata.csv, write replace
file write `h' "tag|K1|K2|M|rho|sd|power|delta" _n
foreach c in "10 10 20 .05 1 .8" "12 24 15 .1 2 .9" "30 10 8 .02 1.5 .8" {
    tokenize `c'
    quietly power twomeans 0, k1(`1') k2(`2') m1(`3') m2(`3') rho(`4') sd(`5') power(`6')
    file write `h' "cluster|`1'|`2'|`3'|`4'|`5'|`6'|" %21.0g (r(diff)) _n
}
* two of three equal arms with 100 individuals each
quietly power twomeans 0, n1(100) n2(100) sd(1.5) power(.8) knownsds
file write `h' "arms|1|1|100|0|1.5|.8|" %21.0g (r(diff)) _n
file close `h'
