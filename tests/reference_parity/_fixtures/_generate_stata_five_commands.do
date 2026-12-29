* hausman, mprobit, oaxaca, sqreg and xtunitroot in Stata 18, for their
* translations in sp.stata. gap 1 is the same data with missing values; for
* xtunitroot, one panel that starts four periods late. Run
* from this directory (needs oaxaca from SSC, run as a black box):
*   stata -b do _generate_stata_five_commands.do
version 18
clear all
file open refs using stata_five_commands_Stata.csv, write replace text
file write refs "gap;command;term;b;se;n" _n
program load
    args g kind
    import delimited using stata_five_data.csv, clear asdouble case(preserve)
    quietly keep if gap == `g' & kind == "`kind'"
end
program ref
    forvalues g = 0/1 {
        load `g' cs
        capture noisily `0'
        if _rc {
            file write refs "`g';`0';FAILED;;;" (_rc) _n
            continue
        }
        matrix B = e(b)
        matrix V = e(V)
        local terms : colfullnames B
        local j = 0
        foreach c of local terms {
            local ++j
            local b = trim(string(B[1, `j'], "%21.17g"))
            local s = trim(string(sqrt(V[`j', `j']), "%21.17g"))
            file write refs "`g';`0';`c';`b';`s';" (e(N)) _n
        }
    }
end
program unit
    forvalues g = 0/1 {
        load 0 pan
        if `g' drop if cl == 3 & t < 1975
        quietly xtset cl t
        capture noisily `0'
        if _rc {
            file write refs "`g';`0';FAILED;;;" (_rc) _n
            continue
        }
        local all : r(scalars)
        foreach s of local all {
            local b = trim(string(r(`s'), "%21.17g"))
            file write refs "`g';`0';`s';`b';;" (r(N)) _n
        }
    }
end
program marg
    args what
    forvalues g = 0/1 {
        load `g' cs
        quietly mprobit m3 x1 x2, nrtolerance(1e-12) tolerance(1e-10) intpoints(80)
        quietly margins, `what'
        matrix B = r(b)
        matrix V = r(V)
        forvalues j = 1/`=colsof(B)' {
            local b = trim(string(B[1, `j'], "%21.17g"))
            local s = trim(string(sqrt(V[`j', `j']), "%21.17g"))
            file write refs "`g';margins, `what';`j';`b';`s';" (r(N)) _n
        }
    }
end
program haus
    forvalues g = 0/1 {
        load `g' cs
        quietly bysort cl: gen t2 = _n
        quietly xtset cl t2
        quietly xtreg y x1 x2, fe
        estimates store fe
        quietly xtreg y x1 x2, re
        estimates store re
        capture noisily `0'
        foreach s in chi2 df p {
            local b = trim(string(r(`s'), "%21.17g"))
            file write refs "`g';`0';`s';`b';;" (e(N)) _n
        }
    }
end
haus hausman fe re
haus hausman fe re, sigmamore
haus hausman fe re, sigmaless
haus hausman fe ., constant
local t "nrtolerance(1e-12) tolerance(1e-10) intpoints(80)"
ref mprobit m3 x1 x2, `t'
ref mprobit m3 x1 x2, baseoutcome(2) `t'
ref mprobit m3 x1, noconstant `t'
ref mprobit m4 x1 x2, `t'
ref mprobit m4 x1 x2, base(0) vce(robust) `t'
ref mprobit m4 x1 x2, vce(cluster cl) `t'
ref mprobit m3 x1 x2
marg "dydx(*)"
marg "dydx(x1) at(x2=1)"
marg ""
ref oaxaca y x1 x2, by(g)
ref oaxaca y x1 x2, by(sex)
ref oaxaca y x1 x2, by(g) detail
ref oaxaca y x1 x2, by(g) weight(1)
ref oaxaca y x1 x2, by(g) weight(0) detail
ref oaxaca y x1 x2, by(g) weight(0.5)
ref oaxaca y x1 x2, by(g) omega vce(robust)
ref oaxaca y x1 x2, by(g) omega
ref oaxaca y x1 x2, by(g) weight(1) vce(robust)
ref oaxaca y x1 x2, by(g) weight(1) vce(robust) fixed
ref oaxaca y x1 x2, by(g) weight(1) suest
ref oaxaca y x1 x2, by(g) weight(1) fixed
set seed 1
ref sqreg y x1 x2, quantiles(.25 .5 .75) reps(1000)
ref sqreg y x1 x2, q(10 90) reps(20)
ref sqreg y x1
unit xtunitroot llc y, lags(1)
unit xtunitroot llc y, trend lags(2)
unit xtunitroot llc y, noconstant lags(1)
unit xtunitroot llc y
unit xtunitroot ips y, lags(1)
unit xtunitroot ips y, trend lags(2)
unit xtunitroot ips y, lags(0)
unit xtunitroot ips y
unit xtunitroot fisher y, dfuller lags(1)
unit xtunitroot fisher y, dfuller trend lags(2)
unit xtunitroot fisher y, dfuller lags(0)
unit xtunitroot hadri y
unit xtunitroot hadri y, robust
unit xtunitroot hadri y, trend
unit xtunitroot hadri y, trend robust
file close refs
