* Regenerates garch_variants_Stata.csv: arch run twice on each model of
* test_garch_variants_gap_parity.py, once at its default stopping rules
* (stage "default") and once more from there at tight ones ("tight").
* Data: garch_variants.csv (_generate_garch_variants_data.py) and
* mgarch_data.csv (_generate_mgarch_data.py).
* Run from this directory:  stata-mp -b do _generate_garch_variants_Stata.do
version 18
clear all
set more off
tempname H
file open `H' using "garch_variants_Stata.csv", write replace text
file write `H' "case,stage,kind,name,value" _n
capture program drop rec
program rec
    args H case stage
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local j = 0
    foreach n of local names {
        local ++j
        file write `H' "`case',`stage',b,`n'," %24.17g (`b'[1,`j']) _n
        file write `H' "`case',`stage',se,`n'," %24.17g (sqrt(`V'[`j',`j'])) _n
    }
    file write `H' "`case',`stage',ll,ll," %24.17g (e(ll)) _n
    file write `H' "`case',`stage',conv,conv," %24.17g (e(converged)) _n
end
capture program drop both
program both
    * both H case | arch command line up to the comma | options
    gettoken H 0 : 0
    gettoken case 0 : 0
    gettoken cmd 0 : 0, parse("|")
    gettoken bar opts : 0, parse("|")
    * matrix start, when it exists, holds starting values for the first run
    capture confirm matrix start
    if _rc == 0 local first "from(start, copy)"
    arch `cmd', `opts' `first' iterate(300)
    rec `H' `case' default
    tempname b0
    matrix `b0' = e(b)
    capture noisily arch `cmd', `opts' from(`b0', copy) iterate(60) ///
        technique(nr) tolerance(1e-15) ltolerance(1e-16) nrtolerance(1e-13)
    if _rc == 0 rec `H' `case' tight
    capture matrix drop start
end
import delimited "garch_variants.csv", clear asdouble
gen t = _n
tsset t
constraint 1 [ARCH]L.arch + [ARCH]L.garch = 1
constraint 2 [ARCH]L.arch + 0.5*[ARCH]L.tarch + [ARCH]L.garch = 1
constraint 3 [ARCH]_cons = 0.03
constraint 21 [ARCH]L.arch = 0.0870154
constraint 22 [ARCH]L2.arch = 0.055863
constraint 23 [ARCH]L.garch = -0.1646921
constraint 24 [ARCH]L2.garch = 0.852915

* a moving average in the mean
both `H' arma11 arma | ar(1) ma(1) arch(1) garch(1) vce(opg)
both `H' arma11_oim arma | ar(1) ma(1) arch(1) garch(1) vce(oim)
both `H' ma12 arma | ma(1 2) arch(1) vce(opg)
both `H' arma_eg arma | ar(1) ma(1) earch(1) egarch(1) vce(oim)
both `H' arma_gjr arma | ar(1) ma(1) arch(1) tarch(1) garch(1) vce(oim)
both `H' ma_x reg_y x1 x2 | ma(1) arch(1) garch(1) vce(oim)
both `H' nocons reg_y x1 x2 | noconstant arch(1/3) vce(oim)
both `H' x_opg reg_y x1 x2 | arch(1) garch(1) vce(opg)
* the boundary alpha + beta = 1, and a fixed constant
both `H' igarch power | arch(1) garch(1) constraints(1) vce(oim)
both `H' igarch_opg power | arch(1) garch(1) constraints(1) vce(opg)
both `H' fixed power | arch(1) garch(1) constraints(3) vce(oim)
both `H' bound igarch | ar(1) arch(1) garch(1) constraints(1) vce(oim)
both `H' bound_opg igarch | ar(1) arch(1) garch(1) constraints(1) vce(opg)
both `H' bound_gjr igarch | ar(1) arch(1) tarch(1) garch(1) constraints(2) vce(oim)
* a negative ARCH coefficient
both `H' neg_arch neg_arch | noconstant arch(1/2) garch(1) vce(oim)
both `H' neg_gjr neg_gjr | arch(1) tarch(1) garch(1) vce(oim)
* small omega; EGARCH
both `H' tiny_t tiny_t | ar(1) arch(1) garch(1) distribution(t) vce(oim)
both `H' tiny_n tiny_n | arch(1) garch(1) vce(oim)
both `H' eg eg | earch(1) egarch(1) vce(oim)
* arch finds no feasible start for these, or stops at a lower local maximum
matrix start = (0.0870154, 0.055863, -0.1646921, 0.852915, 0.0675)
both `H' cryer_fixed cryer | noconstant arch(1/2) garch(1/2) constraints(21/24) vce(oim)
matrix start = (0.0870154119, 0.0558642654, -0.1646921074, 0.8529149502, 0.0675191693)
both `H' cryer cryer | noconstant arch(1/2) garch(1/2) vce(oim)
matrix start = (4.525905924, 0.949918888, 1.040362381, 0.316206037, 0.026119262)
both `H' fed_ar fed | ar(1) arch(1/2) vce(oim)
matrix start = (0.9487065898, 0.251341245, 0.9515067233, 0.2945803085, 0.0274400916)
both `H' fed_x fed fed_lag | arch(1/2) vce(oim)
matrix start = (0.9487065898, 0.251341245, 0.9515067233, 0.2945803085, 0.0274400916)
both `H' fed_x_robust fed fed_lag | arch(1/2) vce(robust)
file close `H'
