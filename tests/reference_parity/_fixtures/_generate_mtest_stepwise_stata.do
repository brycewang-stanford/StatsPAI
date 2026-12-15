* Reference values for test_stata_mtest_stepwise_parity.py (Stata 18).
* Run in this folder: stata-mp -b do _generate_mtest_stepwise_stata.do
* The fixture mtest_stepwise_stata.txt holds the lines of the log that matter:
* "RUN", the steps printed by -stepwise- ("p = ...") and the numbers ("DATA").
clear all
set more off
set linesize 200
set processors 2
capture log close
import delimited using marginaleffects_data.csv, clear asdouble
gen double x2 = x^2
gen double z2 = z^2
gen double xz = x*z
gen double wx = w*x
gen double wb = w*b
gen byte g1 = g == 1
gen byte g2 = g == 2
* overdispersed counts for nbreg
gen nb = cond(mod(_n, 3) == 0, 3*cnt, cnt)
log using mtest_stepwise_stata.log, text replace
display "Stata " c(stata_version) " " c(born_date)

program define show
    args tag
    matrix b = e(b)
    local names : colnames b
    local n : word count `names'
    forvalues j = 1/`n' {
        local v : word `j' of `names'
        display "DATA `tag' `v' " %20.15g b[1,`j'] " " %20.15g sqrt(e(V)[`j',`j'])
    }
end
program define mshow
    args tag
    matrix m = r(mtest)
    display "DATA `tag' joint " %20.15g r(p)
    local rows = rowsof(m)
    local cols : colnames m
    display "DATA `tag' columns `cols'"
    forvalues i = 1/`rows' {
        display "DATA `tag' row `i' " %20.15g m[`i',1] " " %20.15g m[`i',2] " " %20.15g m[`i',3] " " %20.15g m[`i',4]
    }
end

* -- test, mtest() --------------------------------------------------------
quietly regress yc x z b wx
foreach m in bonferroni holm sidak noadjust {
    quietly test (x = 1) (z = 0) (b = 0.9) (wx = 0), mtest(`m')
    mshow regress_`m'
}
quietly test x z b, mtest(holm)
mshow regress_list_holm
quietly test (x = z) (b = 2*wx), mtest(sidak)
mshow regress_equal_sidak
quietly logit y x z b wx
foreach m in bonferroni holm sidak noadjust {
    quietly test (x = 1) (z = 0) (b = 0.9) (wx = 0), mtest(`m')
    mshow logit_`m'
}

* -- stepwise -------------------------------------------------------------
local cand x x2 z z2 b xz w wx wb
foreach cmd in logit probit cloglog poisson nbreg regress {
    local y = cond("`cmd'" == "poisson", "cnt", cond("`cmd'" == "nbreg", "nb", cond("`cmd'" == "regress", "yc", "y")))
    display "RUN `cmd'_pr"
    stepwise, pr(.2): `cmd' `y' `cand'
    show `cmd'_pr
    display "RUN `cmd'_pe"
    stepwise, pe(.1): `cmd' `y' `cand'
    show `cmd'_pe
    display "RUN `cmd'_prpe"
    stepwise, pr(.2) pe(.1): `cmd' `y' `cand'
    show `cmd'_prpe
    display "RUN `cmd'_forward"
    stepwise, pr(.2) pe(.1) forward: `cmd' `y' `cand'
    show `cmd'_forward
    if "`cmd'" != "regress" {
        display "RUN `cmd'_prpe_lr"
        stepwise, pr(.2) pe(.1) lr: `cmd' `y' `cand'
        show `cmd'_prpe_lr
        display "RUN `cmd'_forward_groups_lr"
        stepwise, pr(.2) pe(.1) forward lr: `cmd' `y' (x x2) (z z2) b (g1 g2) (wx wb) w
        show `cmd'_forward_groups_lr
    }
    display "RUN `cmd'_groups"
    stepwise, pr(.2): `cmd' `y' (x x2) (z z2) b (g1 g2) (wx wb) w
    show `cmd'_groups
}
display "RUN logit_robust"
stepwise, pr(.2): logit y `cand', vce(robust)
show logit_robust
display "RUN poisson_tight"
stepwise, pr(.6) pe(.5) forward: poisson cnt `cand'
show poisson_tight
* paths that add and drop in turn: many thresholds, three outcomes
foreach cmd in logit poisson probit {
    local y = cond("`cmd'" == "poisson", "cnt", "y")
    foreach pe in 5 20 34 49 {
        local pr = `pe' + 1
        foreach dir in "" forward {
            display "RUN path_`cmd'_`pe'_`dir'"
            capture noisily stepwise, pr(`=`pr'/100') pe(`=`pe'/100') `dir': `cmd' `y' `cand' g1 g2
            show path_`cmd'_`pe'_`dir'
        }
    }
}
* s is a noisy mixture of x and z: it enters first and leaves later
gen double s = 0.9*x - 0.5*z + 0.4*w
gen double r = x + 0.6*s - wx
foreach cmd in logit poisson probit cloglog {
    local y = cond("`cmd'" == "poisson", "cnt", "y")
    foreach pe in 2 10 25 45 {
        foreach gap in 1 20 {
            foreach dir in "" forward {
                local tag mix_`cmd'_`pe'_`gap'_`dir'
                display "RUN `tag'"
                capture noisily stepwise, pr(`=(`pe'+`gap')/100') pe(`=`pe'/100') `dir': `cmd' `y' s r x z wx b xz w
                show `tag'
            }
        }
    }
}
log close
!grep -E "^(Stata|RUN|DATA|p = )" mtest_stepwise_stata.log > mtest_stepwise_stata.txt
!rm mtest_stepwise_stata.log
