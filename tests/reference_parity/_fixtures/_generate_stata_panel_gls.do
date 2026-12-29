* Frontiers, panel GLS / PCSE and panel IV in Stata 18, for their translations
* in sp.stata. The data hold two copies of one panel: gap 0 without missing
* values, gap 1 with some. Run from this directory:
*   stata -b do _generate_stata_panel_gls.do
version 18
clear all
set maxiter 300
file open refs using stata_panel_gls_Stata.csv, write replace text
file write refs "gap;command;term;b;se;n" _n
program ref
    gettoken line tight : 0, parse("@")
    local line = trim("`line'")
    local tight = trim(subinstr("`tight'", "@", "", 1))
    forvalues g = 0/1 {
        import delimited using stata_panel_gls_data.csv, clear asdouble case(preserve)
        quietly keep if gap == `g'
        quietly xtset id t
        capture noisily `line' `tight'
        if _rc {
            file write refs "`g';`line';FAILED;;;" (_rc) _n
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
            file write refs "`g';`line';`c';`b';`s';" (e(N)) _n
        }
    }
end
local t "nrtolerance(1e-12) tolerance(1e-10)"
ref frontier y k l @ , `t'
ref frontier y k l, distribution(exponential) @ `t'
ref frontier y k l, d(h) @ `t'
ref frontier c k l, cost @ `t'
ref frontier c k l, d(e) cost @ `t'
ref frontier yn k l, d(t) cm(z) @ `t'
ref frontier y k l, uhet(z) @ `t'
ref frontier y k l, v(z) @ `t'
ref frontier y k l, d(e) uhet(z) vhet(k) @ `t'
ref frontier y k l, vce(robust) @ `t'
ref frontier y k l, vce(cluster id) @ `t'
ref frontier y k l, vce(opg) @ `t'
ref xtfrontier yp k l, ti @ `t'
ref xtfrontier cp k l, ti cost @ `t'
ref xtfrontier yt k l, tvd @ `t'
ref xtgls yp k l
ref xtgls yp k l, panels(heteroskedastic)
ref xtgls yp k l if id <= 6, panels(correlated)
ref xtgls yp k l, p(h) corr(ar1)
ref xtgls yp k l, panels(iid) corr(psar1)
ref xtgls yp k l, panels(hetero) corr(ar1) force
ref xtgls yp k l, panels(hetero) igls iterate(5000) tolerance(1e-14)
ref xtgls yp k l, panels(hetero) igls iterate(20)
ref xtgls yp k l, panels(hetero) igls iterate(1)
ref xtgls yp k l if id <= 6, p(c) c(a)
ref xtpcse yp k l
ref xtpcse yp k l, correlation(ar1)
ref xtpcse yp k l, c(ar1) hetonly
ref xtpcse yp k l, c(psar1) rhotype(tscorr)
ref xtpcse yp k l, c(ar1) np1
ref xtpcse yp k l, pairwise
* panels 1 and 2 share no period: covariance 0
ref xtpcse yp k l if (id != 1 | t < 2005) & (id != 2 | t >= 2005), pairwise
ref xtpcse yp k l, het nmk
ref xtpcse yp k l, noconstant
ref xtivreg yv k (d = z1 z2)
ref xtivreg yv k (d = z1 z2), fe
ref xtivreg yv k (d = z1 z2), be
ref xtivreg yv k (d = z1 z2), fd
ref xtivreg yv k (d = z1 z2), re ec2sls
ref xtivreg yv k (d = z1 z2), re nosa
ref xtivreg yv k (d = z1 z2), fe vce(robust)
ref xtivreg yv k (d = z1 z2), fe vce(cluster id)
ref xtivreg yv k (d = z1 z2), re vce(robust)
ref xtivreg yv k (d = z1 z2), fe regress
ref xtivreg yv (d = z1 z2), fe small
ref xtivreg yv k l (d = z1), re
ref xtivreg yv k (d l = z1 z2 z), fe
ref logistic hi k l
ref logistic hi k l, vce(robust)
ref logistic hi k l, vce(cluster id)
* vce(jackknife) and vce(bootstrap) of an xt command resample whole panels;
* the prefix leaves out one row at a time
ref xtreg yv k d, fe vce(jackknife, nodots)
ref xtreg yv k d, re vce(jackknife, nodots)
ref xtreg yv k d, be vce(jackknife, nodots)
ref xtivreg yv k (d = z1 z2), fe vce(jackknife, nodots)
ref xtivreg yv k (d = z1 z2), re vce(jackknife, nodots)
ref xtpoisson cnt k l, fe vce(jackknife, nodots)
ref jackknife, nodots: xtreg yv k d, fe
ref jackknife, nodots cluster(id): xtreg yv k d, re
set seed 1
ref xtreg yp k l, re vce(bootstrap, reps(4000) nodots)
file close refs
