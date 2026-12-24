* Reference values for tests/reference_parity/test_choice_margins_at_parity.py
* margins after cmclogit / cmmprobit, estat mfx, and nlogit differentiated here.
* Stata 18. Run from this folder: do _generate_choice_margins_Stata.do
* Reads the ldv_margins_*.csv files of _generate_ldv_margins_data.py and
* writes choice_margins_Stata.csv ("|"-separated: tag|...|estimate|standard error).
version 18
clear all
set more off
file open out using "choice_margins_Stata.csv", write text replace
set linesize 250
set type double
import delimited using ldv_margins_choice.csv, asdouble clear
cmset id altn
local opt "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
capture program drop show
program define show
    args tag
    tempname b V
    matrix `b' = r(b)
    matrix `V' = r(V)
    local names : colfullnames `b'
    forvalues j = 1/`=colsof(`b')' {
        file write out "R|`tag'|`: word `j' of `names''|" %20.15g (`b'[1,`j']) "|" %20.15g (sqrt(`V'[`j',`j'])) _n
    }
end
quietly cmclogit ch cost time, casevars(inc) basealternative(1) `opt'
quietly margins, at(cost=2)
show at_each
quietly margins, at(cost=2) alternative(simultaneous)
show at_sim
quietly margins, at(cost=2) alternative(3)
show at_3
quietly margins, at(inc=3)
show at_inc
quietly margins, dydx(cost) at(cost=2)
show dcost_each
quietly margins, dydx(inc) at(cost=2)
show dinc_each
quietly margins, dydx(time inc) at(inc=3)
show d_inc3
quietly asclogit ch cost time, case(id) alternatives(altn) casevars(inc) basealternative(1) `opt'
quietly estat mfx
forvalues a = 1/4 {
    matrix M = r(_`a')
    forvalues j = 1/`=rowsof(M)' {
        file write out "M|mfx|`a'|`j'|" %20.15g (M[`j',1]) "|" %20.15g (M[`j',2]) _n
    }
}
quietly estat mfx, at(inc=4 2:cost=3)
forvalues a = 1/4 {
    matrix M = r(_`a')
    forvalues j = 1/`=rowsof(M)' {
        file write out "M|mfxat|`a'|`j'|" %20.15g (M[`j',1]) "|" %20.15g (M[`j',2]) _n
    }
}
* nested logit: Stata's predict, differentiated by this do-file
nlogitgen type = altn(airn: 1, gr: 2|4, carn: 3)
constraint 1 [/type]airn_tau = 1
constraint 2 [/type]carn_tau = 1
nlogit ch cost time || type:, base(airn) || altn: inc, base(1) case(id) nolog constraints(1 2) `opt'
matrix b0 = e(b)
matrix V0 = e(V)
matrix list b0, format(%20.15g)
file write out "L|ll|" %20.15g (e(ll)) _n
predict double p0, pr hlevel(2)
predict double c0, condp hlevel(2)
predict double iv0, iv
list altn p0 c0 iv0 in 1/4
outsheet id altn p0 c0 iv0 using nlogit_predict_Stata.csv, comma replace
* averages by outcome as functions of (b, data)
capture program drop avgs
program define avgs
    * avgs matname : 4 average probabilities, then d/d cost_k (4x4), d/d inc (4)
    args out
    tempname A
    matrix `A' = J(1,24,.)
    quietly {
        tempvar p q cc
        predict double `p', pr hlevel(2)
        forvalues j = 1/4 {
            summarize `p' if altn==`j', meanonly
            matrix `A'[1,`j'] = r(mean)
        }
        generate double `cc' = cost
        local h 1e-3
        forvalues k = 1/4 {
            forvalues s = 1/4 {
                local st : word `s' of -2 -1 1 2
                local w : word `s' of 1 -8 8 -1
                replace cost = `cc' + `st'*`h' if altn==`k'
                tempvar q`k'`s'
                predict double `q`k'`s'', pr hlevel(2)
                replace cost = `cc'
                forvalues j = 1/4 {
                    summarize `q`k'`s'' if altn==`j', meanonly
                    local acc = cond(`s'==1, 0, A_`k'_`j') + `w'*r(mean)
                    scalar A_`k'_`j' = `acc'
                }
                drop `q`k'`s''
            }
            forvalues j = 1/4 {
                matrix `A'[1,4*`k'+`j'] = A_`k'_`j'/(12*`h')
            }
        }
        tempvar ii
        generate double `ii' = inc
        forvalues s = 1/4 {
            local st : word `s' of -2 -1 1 2
            local w : word `s' of 1 -8 8 -1
            replace inc = `ii' + `st'*`h'
            tempvar r`s'
            predict double `r`s'', pr hlevel(2)
            replace inc = `ii'
            forvalues j = 1/4 {
                summarize `r`s'' if altn==`j', meanonly
                scalar I_`j' = cond(`s'==1, 0, I_`j') + `w'*r(mean)
            }
        }
        forvalues j = 1/4 {
            matrix `A'[1,20+`j'] = I_`j'/(12*`h')
        }
    }
    matrix `out' = `A'
end
capture program drop setb
program define setb, eclass
    args b
    ereturn repost b = `b'
end
forvalues j = 1/4 {
    scalar I_`j' = 0
    forvalues k = 1/4 {
        scalar A_`k'_`j' = 0
    }
}
avgs est
local K = colsof(b0)
matrix Jac = J(24,`K',0)
forvalues c = 1/`K' {
    if V0[`c',`c'] > 0 {
        local h 1e-3
        matrix D = J(1,24,0)
        forvalues s = 1/4 {
            local st : word `s' of -2 -1 1 2
            local w : word `s' of 1 -8 8 -1
            matrix b1 = b0
            matrix b1[1,`c'] = b0[1,`c'] + `st'*`h'
            setb b1
            avgs tmp
            matrix D = D + `w'*tmp
        }
        forvalues r = 1/24 {
            matrix Jac[`r',`c'] = D[1,`r']/(12*`h')
        }
    }
}
matrix VV = Jac*V0*Jac'
forvalues r = 1/24 {
    file write out "N|`r'|" %20.15g (est[1,`r']) "|" %20.15g (sqrt(VV[`r',`r'])) _n
}

* multinomial probit with three alternatives, independent unit-variance errors
import delimited using ldv_margins_choice.csv, asdouble clear
keep if altn < 4
bysort id: egen byte chosen = total(ch)
keep if chosen == 1
cmset id altn
local mo "casevars(inc) basealternative(1) scalealternative(2) correlation(independent) stddev(homoskedastic) intpoints(10000) intmethod(hammersley)"
quietly cmmprobit ch cost time, `mo'
file write out "L|mprobit_ll|" %20.15g (e(ll)) _n
quietly margins
show mp_pred
quietly margins, at(cost=2)
show mp_at_each
quietly margins, at(cost=2) alternative(simultaneous)
show mp_at_sim
quietly margins, dydx(cost) at(cost=2)
show mp_dcost
quietly margins, dydx(inc) at(inc=3)
show mp_dinc
quietly asmprobit ch cost time, case(id) alternatives(altn) `mo'
quietly estat mfx
forvalues a = 1/3 {
    matrix M = r(_`a')
    forvalues j = 1/`=rowsof(M)' {
        file write out "M|mp_mfx|`a'|`j'|" %20.15g (M[`j',1]) "|" %20.15g (M[`j',2]) _n
    }
}
file close out
